// The visibility raster of one tile, compiled once per CPU level like kernels_isa.cpp, whose table
// exports it.

#include "src/math/linalg.h"
#include "src/platform/compiler.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shading.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath> // IWYU pragma: keep (reconstruct.h uses it inside the level namespace)
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_ARM64)
#include <intrin.h>
#endif

#include "src/render/cpu/isa_begin.h"

namespace render::cpu::RASTERMINAL_ISA
{
#include "src/render/cpu/simd/simd.h"

// The opacity test in reconstruct.h reads it.
#include "src/render/cpu/shared_math.h" // IWYU pragma: keep

#include "src/render/cpu/texture_sample.h"

#include "src/render/cpu/reconstruct.h"

#include "src/render/cpu/raster_isa.h"

    namespace
    {
        alignas(32) constexpr int32_t lane_index[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };

        // The pixel center's offset from the triangle's depth origin along one axis, in pixels.
        // Pixel indices stay below 2^14 and snapped coordinates within 2^23, so the difference in
        // 1/256 pixel is an integer below 2^24 and converts to float exactly.
        float from_origin(int32_t pixel, int32_t origin) noexcept
        {
            return static_cast<float>((pixel * SUBPIXEL_ONE) + SUBPIXEL_HALF - origin) *
                   (1.0f / static_cast<float>(SUBPIXEL_ONE));
        }

        // The same three float operations as the 8-wide evaluation in raster_triangle.
        float plane_depth(const TriangleSetup &t, int32_t px, int32_t py) noexcept
        {
            return (t.depth + (t.depth_dx * from_origin(px, t.origin_x))) + (t.depth_dy * from_origin(py, t.origin_y));
        }

        // The lowest depth among the 64 pixels of block (bx, by). A block that reaches past the
        // frame keeps a floor of 0, since nothing writes its outside pixels after the clear, so
        // depth never rejects it; only frame sizes that are not a multiple of BLOCK_SIZE have one.
        float block_floor(const float *depth, uint32_t bx, uint32_t by) noexcept
        {
            const float *first = depth + (size_t{ by } * BLOCK_SIZE * TILE_SIZE) + (size_t{ bx } * BLOCK_SIZE);
            simd::f32x8 lowest = simd::loadu(first);
            for (uint32_t r = 1; r < BLOCK_SIZE; ++r)
            {
                lowest = simd::min(lowest, simd::loadu(first + (size_t{ r } * TILE_SIZE)));
            }
            alignas(32) std::array<float, 8> lanes{};
            simd::store(lanes.data(), lowest);
            float result = lanes[0];
            for (size_t i = 1; i < lanes.size(); ++i)
            {
                result = std::min(result, lanes[i]);
            }
            return result;
        }

        // A masked record's triangle as its opacity test reads it, set up from its id.
        struct Mask
        {
            const ShadeMaterial *material = nullptr;
            // The edge functions' coefficients (reconstruct::clip_edges), and per vertex the
            // coordinates of the material's opacity slot and the color's alpha, in every lane.
            simd::f32x8 cx[3];
            simd::f32x8 cy[3];
            simd::f32x8 c[3];
            simd::f32x8 u[3];
            simd::f32x8 v[3];
            simd::f32x8 alpha[3];
        };

        // Triangle `primitive` of draw-instance `instance`. A primitive without the opacity
        // slot's coordinates or without colors reads coordinates 0 and alpha 1, as shading does.
        void set_up_mask(const ShadeFrame &f, uint32_t instance, uint32_t primitive, Mask &m) noexcept
        {
            const ShadeInstance &in = f.instances[instance];
            const uint32_t *index = in.indices + (size_t{ primitive } * 3);
            float edge[3][3];
            reconstruct::clip_edges(in, index, edge);
            constexpr float unorm16 = 1.0f / 65535.0f;
            for (size_t k = 0; k < 3; ++k)
            {
                m.cx[k] = simd::f32x8(edge[k][0]);
                m.cy[k] = simd::f32x8(edge[k][1]);
                m.c[k] = simd::f32x8(edge[k][2]);
                const vec2 uv = in.opacity_uvs != nullptr ? in.opacity_uvs[index[k]] : vec2{};
                m.u[k] = simd::f32x8(uv.x);
                m.v[k] = simd::f32x8(uv.y);
                m.alpha[k] =
                    simd::f32x8(in.colors != nullptr ? static_cast<float>(in.colors[index[k]].a) * unorm16 : 1.0f);
            }
            m.material = in.material;
        }

        // The lanes of render pixels (x, y) whose resolved opacity reaches the cutoff. NaN opacity
        // does not.
        simd::m32x8 mask_keeps(const ShadeFrame &f, const Mask &m, const simd::i32x8 &x, uint32_t y) noexcept
        {
            const reconstruct::Barycentrics bc = reconstruct::barycentrics(
                m.cx, m.cy, m.c, reconstruct::center_x(x, f.ndc_x), simd::f32x8(reconstruct::center_y(y, f.ndc_y)),
                f.ndc_x, f.ndc_y
            );
            return reconstruct::opacity(*m.material, bc, m.u, m.v, m.alpha) >= simd::f32x8(m.material->alpha_cutoff);
        }

        struct NoMask
        {
        };

        simd::m32x8 keep(
            NoMask & /*mask*/,
            const TileJob & /*job*/,
            const TriangleSetup & /*t*/,
            const simd::m32x8 &pass,
            const simd::i32x8 & /*x*/,
            uint32_t /*y*/
        ) noexcept
        {
            return pass;
        }

        // The lanes of `pass` whose opacity reaches the cutoff. `mask` is set up at the first call,
        // while its material is still null.
        simd::m32x8 keep(
            Mask &mask,
            const TileJob &job,
            const TriangleSetup &t,
            const simd::m32x8 &pass,
            const simd::i32x8 &x,
            uint32_t y
        ) noexcept
        {
            if (mask.material == nullptr)
            {
                set_up_mask(*job.shade, t.instance, t.primitive, mask);
            }
            return pass & mask_keeps(*job.shade, mask, x, y);
        }

        // Appends the fragments of record (instance, primitive) at the lanes `lanes` of a row of
        // 8 pixels, from tile pixel `first` on, at depths `z`, when the row is one of the arena's.
        void append(
            FragmentArena &arena,
            uint32_t instance,
            uint32_t primitive,
            const simd::f32x8 &z,
            uint32_t lanes,
            size_t first
        ) noexcept
        {
            const size_t row = first / TILE_SIZE;
            if (row < arena.row_begin || row >= arena.row_end)
            {
                return;
            }
            alignas(32) std::array<float, 8> depth{};
            simd::store(depth.data(), z);
            for (; lanes != 0; lanes &= lanes - 1)
            {
                const auto l = static_cast<size_t>(std::countr_zero(lanes));
                if (arena.count < arena.capacity)
                {
                    Fragment &f = arena.fragments[arena.count];
                    f.depth = depth[l];
                    f.instance = instance;
                    f.primitive = primitive;
                    f.pixel = static_cast<uint32_t>(first + l);
                }
                ++arena.count;
            }
        }

        // Every pixel of a triangle in one tile: 8x8 blocks rejected by the edges and by depth,
        // then rows of 8 pixels. `floors` holds each block's lowest stored depth. A masked
        // triangle tests opacity only in rows where some pixel passes depth, and sets its Mask up
        // at the first. Without `Ids` only depth is written. A `Blend` triangle writes nothing and
        // appends the pixels that pass depth to `arena` instead.
        template <bool Masked, bool Ids, bool Blend>
        void raster_triangle(
            const TileJob &job, const TriangleSetup &t, std::array<float, TILE_BLOCKS> &floors, FragmentArena *arena
        ) noexcept
        {
            // The blend instantiation writes neither `mask` nor a block's `wrote`: it writes no depth.
            // NOLINTNEXTLINE(misc-const-correctness)
            std::conditional_t<Masked, Mask, NoMask> mask;
            const auto tile_x = static_cast<int32_t>(job.x);
            const auto tile_y = static_cast<int32_t>(job.y);
            constexpr auto last = static_cast<int32_t>(TILE_SIZE - 1);
            const int32_t x0 = std::max(static_cast<int32_t>(t.min_x) - tile_x, 0);
            const int32_t x1 = std::min(static_cast<int32_t>(t.max_x) - tile_x, last);
            const int32_t y0 = std::max(static_cast<int32_t>(t.min_y) - tile_y, 0);
            const int32_t y1 = std::min(static_cast<int32_t>(t.max_y) - tile_y, last);
            // The edge functions at the tile's first pixel. Steps within the tile add less than
            // 2 * 31 * 2^24 < 2^30 in magnitude, so a start clamped to +-2^30 keeps every sign
            // and every sum within int32.
            constexpr int64_t bound = 1'073'741'824; // 2^30
            std::array<int32_t, 3> start{};
            for (size_t k = 0; k < 3; ++k)
            {
                const int64_t at = t.edge_c[k] + (int64_t{ t.edge_a[k] } * tile_x) + (int64_t{ t.edge_b[k] } * tile_y);
                start[k] = static_cast<int32_t>(std::clamp(at, -bound, bound));
            }
            const simd::i32x8 lanes = simd::load(lane_index);
            constexpr auto block = static_cast<int32_t>(BLOCK_SIZE);
            for (int32_t by = y0 / block; by <= y1 / block; ++by)
            {
                for (int32_t bx = x0 / block; bx <= x1 / block; ++bx)
                {
                    const int32_t left = bx * block;
                    const int32_t right = left + block - 1;
                    const int32_t top = by * block;
                    const int32_t bottom = top + block - 1;
                    bool outside = false;
                    for (size_t k = 0; k < 3; ++k)
                    {
                        const int32_t a = t.edge_a[k];
                        const int32_t b = t.edge_b[k];
                        const int32_t most = start[k] + std::max(a * left, a * right) + std::max(b * top, b * bottom);
                        outside = outside || most < 0;
                    }
                    if (outside)
                    {
                        continue;
                    }
                    const size_t index = (static_cast<size_t>(by) * (TILE_SIZE / BLOCK_SIZE)) + static_cast<size_t>(bx);
                    const float corners = std::max({ plane_depth(t, tile_x + left, tile_y + top),
                                                     plane_depth(t, tile_x + right, tile_y + top),
                                                     plane_depth(t, tile_x + left, tile_y + bottom),
                                                     plane_depth(t, tile_x + right, tile_y + bottom) });
                    if (std::min(corners + t.depth_error, t.depth_max) <= floors[index])
                    {
                        continue;
                    }

                    const simd::i32x8 column = lanes + left;
                    const simd::m32x8 in_x = (column >= x0) & (column <= x1);
                    const simd::f32x8 dx =
                        simd::to_f32(
                            (column + tile_x) * SUBPIXEL_ONE + simd::i32x8(SUBPIXEL_HALF) - simd::i32x8(t.origin_x)
                        ) *
                        simd::f32x8(1.0f / static_cast<float>(SUBPIXEL_ONE));
                    const simd::f32x8 along_x = simd::f32x8(t.depth) + (simd::f32x8(t.depth_dx) * dx);
                    std::array<simd::i32x8, 3> edge_x{};
                    for (size_t k = 0; k < 3; ++k)
                    {
                        edge_x[k] = simd::i32x8(start[k]) + (column * t.edge_a[k]);
                    }
                    bool wrote = false; // NOLINT(misc-const-correctness): see `mask`
                    for (int32_t r = std::max(top, y0); r <= std::min(bottom, y1); ++r)
                    {
                        const simd::i32x8 e0 = edge_x[0] + simd::i32x8(t.edge_b[0] * r);
                        const simd::i32x8 e1 = edge_x[1] + simd::i32x8(t.edge_b[1] * r);
                        const simd::i32x8 e2 = edge_x[2] + simd::i32x8(t.edge_b[2] * r);
                        // All three edges are at least 0 when none has its sign bit set.
                        const simd::m32x8 covered = ((e0 | e1 | e2) >= 0) & in_x;
                        const float dy = from_origin(tile_y + r, t.origin_y);
                        const simd::f32x8 z = along_x + (simd::f32x8(t.depth_dy) * simd::f32x8(dy));
                        const size_t offset = (static_cast<size_t>(r) * TILE_SIZE) + static_cast<size_t>(left);
                        const simd::f32x8 stored = simd::loadu(job.depth + offset);
                        const simd::m32x8 nearer = covered & (z > stored);
                        if (!simd::any(nearer))
                        {
                            continue;
                        }
                        if constexpr (Blend)
                        {
                            append(*arena, t.instance, t.primitive, z, simd::bitmask(nearer), offset);
                        }
                        else
                        {
                            const simd::m32x8 pass =
                                keep(mask, job, t, nearer, column + tile_x, job.y + static_cast<uint32_t>(r));
                            if constexpr (Masked)
                            {
                                if (!simd::any(pass))
                                {
                                    continue;
                                }
                            }
                            simd::storeu(job.depth + offset, simd::select(pass, z, stored));
                            if constexpr (Ids)
                            {
                                simd::storeu(
                                    job.instance + offset,
                                    simd::select(pass, simd::u32x8(t.instance), simd::loadu(job.instance + offset))
                                );
                                simd::storeu(
                                    job.primitive + offset,
                                    simd::select(pass, simd::u32x8(t.primitive), simd::loadu(job.primitive + offset))
                                );
                            }
                            wrote = true;
                        }
                    }
                    if (wrote)
                    {
                        floors[index] = block_floor(job.depth, static_cast<uint32_t>(bx), static_cast<uint32_t>(by));
                    }
                }
            }
        }

        // A compact write only raises a pixel's depth, so the block floors stay at or below every
        // stored depth and need no update.
        template <bool Masked, bool Ids> void raster_compact(const TileJob &job, const CompactRecord &c) noexcept
        {
            const size_t offset = (size_t{ c.y - job.y } * TILE_SIZE) + (c.x - job.x);
            if (c.depth > job.depth[offset])
            {
                if constexpr (Masked)
                {
                    Mask mask;
                    set_up_mask(*job.shade, c.instance, c.primitive, mask);
                    if ((simd::bitmask(mask_keeps(*job.shade, mask, simd::i32x8(c.x), c.y)) & 1U) == 0)
                    {
                        return;
                    }
                }
                job.depth[offset] = c.depth;
                if constexpr (Ids)
                {
                    job.instance[offset] = c.instance;
                    job.primitive[offset] = c.primitive;
                }
            }
        }
        // Point or segment `element` of the pass (ElementDraw) in one tile, with id y the element's
        // index with ELEMENT_PRIMITIVE. Its writes only raise depths, so the block floors stay
        // below every stored depth, as for compact records. Out of line, so the triangle loop
        // compiles as it does without elements.
        template <bool Ids>
        RASTERMINAL_NOINLINE void raster_element(const TileJob &job, size_t element, size_t &cursor) noexcept
        {
            const ElementDraw &draw =
                reconstruct::element_draw(job.element_draws, job.element_draw_count, element, cursor);
            uint32_t index = 0;
            const uint32_t instance = reconstruct::element_instance(draw, element - draw.first, index);
            const ShadeFrame &f = *job.shade;
            uint32_t v[2];
            reconstruct::element_vertices(draw.kind, draw.indices, index, v);
            reconstruct::Element e;
            if (!reconstruct::element_of(
                    f, f.instances[instance].clip_rows, draw.kind, draw.half, draw.positions[v[0]],
                    draw.positions[v[1]], e
                ) ||
                !reconstruct::element_quad(f, e))
            {
                return;
            }
            const auto tile_x = static_cast<int32_t>(job.x);
            const auto tile_y = static_cast<int32_t>(job.y);
            constexpr auto last = static_cast<int32_t>(TILE_SIZE - 1);
            const int32_t x0 = std::max(e.quad.min_x - tile_x, 0);
            const int32_t x1 = std::min(e.quad.max_x - tile_x, last);
            const int32_t y0 = std::max(e.quad.min_y - tile_y, 0);
            const int32_t y1 = std::min(e.quad.max_y - tile_y, last);
            const simd::i32x8 lanes = simd::load(lane_index);
            const uint32_t id = index | ELEMENT_PRIMITIVE;
            const int32_t start = (x0 / 8) * 8;
            reconstruct::QuadRows rows(e.quad, tile_x + start, tile_y + y0);
            for (int32_t r = y0; r <= y1; ++r)
            {
                rows.next(lanes);
                const simd::f32x8 py(static_cast<float>(tile_y + r) + 0.5f);
                for (int32_t left = start; left <= x1; left += 8)
                {
                    const simd::i32x8 column = lanes + left;
                    const simd::f32x8 px = simd::to_f32(column + tile_x) + 0.5f;
                    const simd::m32x8 covered = reconstruct::element_covers(
                        e, rows.covers(left - start) & (column >= x0) & (column <= x1), px, py
                    );
                    if (!simd::any(covered))
                    {
                        continue;
                    }
                    const simd::f32x8 z = reconstruct::element_depth(f, e, px, py);
                    const size_t offset = (static_cast<size_t>(r) * TILE_SIZE) + static_cast<size_t>(left);
                    const simd::f32x8 stored = simd::loadu(job.depth + offset);
                    const simd::m32x8 nearer = covered & (z > stored);
                    simd::storeu(job.depth + offset, simd::select(nearer, z, stored));
                    if constexpr (Ids)
                    {
                        simd::storeu(
                            job.instance + offset,
                            simd::select(nearer, simd::u32x8(instance), simd::loadu(job.instance + offset))
                        );
                        simd::storeu(
                            job.primitive + offset,
                            simd::select(nearer, simd::u32x8(id), simd::loadu(job.primitive + offset))
                        );
                    }
                }
            }
        }

        // How many entries ahead of the raster an element entry's vertices start loading: a tile's
        // points and segments come from anywhere in their streams, so each would wait on memory.
        constexpr uint32_t PREFETCH_ENTRIES = 8;

        void prefetch(const void *p) noexcept
        {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(p);
#elif defined(_M_X64) || defined(_M_IX86)
            _mm_prefetch(static_cast<const char *>(p), _MM_HINT_T0);
#elif defined(_M_ARM64)
            __prefetch(p);
#else
            static_cast<void>(p);
#endif
        }

        // Starts loading the vertices of `entry` of `chunk` when it is an element entry, finding
        // its draw from `cursor` on as raster_element does.
        void prefetch_element(const TileJob &job, const BinChunk &chunk, uint32_t entry, size_t &cursor) noexcept
        {
            if ((entry & ~ENTRY_INDEX) != ELEMENT_ENTRY)
            {
                return;
            }
            const size_t element = chunk.first + (entry & ENTRY_INDEX);
            const ElementDraw &draw =
                reconstruct::element_draw(job.element_draws, job.element_draw_count, element, cursor);
            uint32_t index = 0;
            reconstruct::element_instance(draw, element - draw.first, index);
            uint32_t v[2];
            reconstruct::element_vertices(draw.kind, draw.indices, index, v);
            prefetch(draw.positions + v[0]);
            prefetch(draw.positions + v[1]);
        }

        // Inlined by force: GCC leaves a large instantiation out of line even with one caller,
        // which would reduce raster_tile, the symbol tools/check_vectorized.py inspects, to a jump.
#if defined(_MSC_VER) && !defined(__clang__)
#define RASTERMINAL_RASTER_INLINE __forceinline
#else
#define RASTERMINAL_RASTER_INLINE inline __attribute__((always_inline))
#endif
        template <bool Ids> RASTERMINAL_RASTER_INLINE void raster(const TileJob &job) noexcept
        {
            // Locals, since the stores could otherwise alias `job` and reload its pointers. A
            // pixel's primitive is read only where it has an instance, so that target keeps stale
            // values.
            float *depth = job.depth;
            const simd::f32x8 cleared(0.0f);
            for (size_t i = 0; i < TILE_PIXELS; i += 8)
            {
                simd::storeu(depth + i, cleared);
            }
            if constexpr (Ids)
            {
                uint32_t *instance = job.instance;
                const simd::u32x8 none(NO_GEOMETRY);
                for (size_t i = 0; i < TILE_PIXELS; i += 8)
                {
                    simd::storeu(instance + i, none);
                }
            }
            std::array<float, TILE_BLOCKS> floors{};
            size_t cursor = 0;
            size_t ahead = 0;
            for (size_t c = 0; c < job.chunk_count; ++c)
            {
                const BinChunk &chunk = job.chunks[c];
                const uint32_t end = chunk.tile_start[job.tile + 1];
                for (uint32_t e = chunk.tile_start[job.tile]; e < end; ++e)
                {
                    const uint32_t entry = chunk.entries[e];
                    if (job.element_draw_count != 0 && e + PREFETCH_ENTRIES < end)
                    {
                        prefetch_element(job, chunk, chunk.entries[e + PREFETCH_ENTRIES], ahead);
                    }
                    const uint32_t index = entry & ENTRY_INDEX;
                    switch (entry & ~ENTRY_INDEX)
                    {
                    case 0:
                        raster_triangle<false, Ids, false>(job, chunk.triangles[index], floors, nullptr);
                        break;
                    case MASKED_ENTRY:
                        raster_triangle<true, Ids, false>(job, chunk.triangles[index], floors, nullptr);
                        break;
                    case COMPACT_ENTRY:
                        raster_compact<false, Ids>(job, chunk.compact[index]);
                        break;
                    case ELEMENT_ENTRY:
                        raster_element<Ids>(job, chunk.first + index, cursor);
                        break;
                    default:
                        raster_compact<true, Ids>(job, chunk.compact[index]);
                        break;
                    }
                }
            }
        }
#undef RASTERMINAL_RASTER_INLINE
    } // namespace

    void RASTERMINAL_KERNEL_CALL raster_tile(const TileJob &job) noexcept
    {
        raster<true>(job);
    }

    void RASTERMINAL_KERNEL_CALL raster_depth_tile(const TileJob &job) noexcept
    {
        raster<false>(job);
    }

    // The opaque depth rejects blocks as it does in raster_tile, from floors of its final values.
    // Blend records are never masked (prep gives a material one alpha class).
    void RASTERMINAL_KERNEL_CALL raster_blend_tile(const TileJob &job, FragmentArena &arena) noexcept
    {
        arena.count = 0;
        std::array<float, TILE_BLOCKS> floors{};
        bool floored = false;
        for (size_t c = 0; c < job.blend_chunk_count; ++c)
        {
            const BinChunk &chunk = job.blend_chunks[c];
            for (uint32_t e = chunk.tile_start[job.tile]; e < chunk.tile_start[job.tile + 1]; ++e)
            {
                const uint32_t entry = chunk.entries[e];
                const uint32_t index = entry & ENTRY_INDEX;
                if ((entry & COMPACT_ENTRY) != 0)
                {
                    const CompactRecord &r = chunk.compact[index];
                    const size_t offset = (size_t{ r.y - job.y } * TILE_SIZE) + (r.x - job.x);
                    if (r.depth > job.depth[offset])
                    {
                        append(arena, r.instance, r.primitive, simd::f32x8(r.depth), 1U, offset);
                    }
                    continue;
                }
                if (!floored)
                {
                    for (uint32_t b = 0; b < TILE_BLOCKS; ++b)
                    {
                        floors[b] = block_floor(job.depth, b % (TILE_SIZE / BLOCK_SIZE), b / (TILE_SIZE / BLOCK_SIZE));
                    }
                    floored = true;
                }
                raster_triangle<false, false, true>(job, chunk.triangles[index], floors, &arena);
            }
        }
    }
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"
