// The visibility raster of one tile, compiled once per CPU level like kernels_isa.cpp, whose table
// exports it.

#include "src/math/linalg.h"
#include "src/platform/compiler.h"
#include "src/prep/material.h" // IWYU pragma: keep
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator> // IWYU pragma: keep
#include <type_traits>
#include <utility> // IWYU pragma: keep

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/raster/raster_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/geometry/reconstruct.h"
#include "src/render/cpu/raster/raster_isa.h"
#include "src/render/cpu/simd/simd.h"
#include "src/render/cpu/texture/sample.h"

    namespace
    {
        using simd::LANE_ALIGN;
        using simd::LANES;

        // The pixel center's offset from the triangle's depth origin along one axis, in pixels.
        // Pixel indices stay below 2^14 and snapped coordinates within 2^23, so the difference in
        // 1/256 pixel is an integer below 2^24 and converts to float exactly.
        float from_origin(int32_t pixel, int32_t origin) noexcept
        {
            return static_cast<float>((pixel * SUBPIXEL_ONE) + SUBPIXEL_HALF - origin) *
                   (1.0f / static_cast<float>(SUBPIXEL_ONE));
        }

        // The same three float operations as the wide evaluation in raster_triangle.
        float plane_depth(const PackedTriangle &t, int32_t px, int32_t py) noexcept
        {
            return (t.depth + (t.depth_dx * from_origin(px, t.x[0]))) + (t.depth_dy * from_origin(py, t.y[0]));
        }

        // The lowest depth among the 64 pixels of block (bx, by). A block that reaches past the
        // frame keeps a floor of 0, since nothing writes its outside pixels after the clear, so
        // depth never rejects it; only frame sizes that are not a multiple of BLOCK_SIZE have one.
        float block_floor(const float *depth, uint32_t bx, uint32_t by) noexcept
        {
            const float *first = depth + (size_t{ by } * BLOCK_SIZE * TILE_SIZE) + (size_t{ bx } * BLOCK_SIZE);
            simd::f32v lowest = simd::loadu(first);
            for (uint32_t r = 1; r < BLOCK_SIZE; ++r)
            {
                lowest = simd::min(lowest, simd::loadu(first + (size_t{ r } * TILE_SIZE)));
            }
            alignas(LANE_ALIGN) std::array<float, LANES> lanes{};
            simd::store(lanes.data(), lowest);
            float result = lanes[0];
            for (size_t i = 1; i < lanes.size(); ++i)
            {
                result = std::min(result, lanes[i]);
            }
            return result;
        }

        // Per block, a depth at or below all of its stored ones. Writes only raise depths, so a floor
        // no one updates stays right and only rejects less.
        struct Floors
        {
            std::array<float, TILE_BLOCKS> at{};
            uint32_t stale = 0; // the blocks written to since their floor was taken, a bit each
        };
        static_assert(TILE_BLOCKS <= 32);

        // The lanes' x distances from the triangle's depth origin, in pixels, at pixels `x`.
        simd::f32v from_origin(const simd::i32v &x, int32_t origin) noexcept
        {
            return simd::to_f32((x * SUBPIXEL_ONE) + SUBPIXEL_HALF - simd::i32v(origin)) *
                   (1.0f / static_cast<float>(SUBPIXEL_ONE));
        }

        // Writes the triangle at depths `z` to the lanes of `pass`, whose row starts at `offset` and
        // holds depths `stored`.
        template <bool Ids>
        void write(
            const TileJob &job,
            const PackedTriangle &t,
            size_t offset,
            const simd::m32v &pass,
            const simd::f32v &z,
            const simd::f32v &stored
        ) noexcept
        {
            simd::storeu(job.depth + offset, simd::select(pass, z, stored));
            if constexpr (Ids)
            {
                simd::storeu(
                    job.instance + offset,
                    simd::select(pass, simd::u32v(t.instance), simd::loadu(job.instance + offset))
                );
                simd::storeu(
                    job.primitive + offset,
                    simd::select(pass, simd::u32v(t.primitive), simd::loadu(job.primitive + offset))
                );
            }
        }

        // A masked record's triangle as its opacity test reads it, set up from its id.
        struct Mask
        {
            const ShadeMaterial *material = nullptr;
            // The edge functions' coefficients (reconstruct::clip_edges), and per vertex the
            // coordinates of the material's opacity slot and the color's alpha, in every lane.
            simd::f32v cx[3];
            simd::f32v cy[3];
            simd::f32v c[3];
            simd::f32v u[3];
            simd::f32v v[3];
            simd::f32v alpha[3];
        };

        // Triangle `primitive` of draw-instance `instance`. A primitive without the opacity
        // slot's coordinates or without colors reads coordinates 0 and alpha 1, as shading does.
        void set_up_mask(const FrameInputs &f, uint32_t instance, uint32_t primitive, Mask &m) noexcept
        {
            const ShadeInstance &in = f.scene.instances[instance];
            const uint32_t *index = in.indices + (size_t{ primitive } * 3);
            float edge[3][3];
            reconstruct::clip_edges(in, index, edge);
            constexpr float unorm16 = 1.0f / 65535.0f;
            for (size_t k = 0; k < 3; ++k)
            {
                m.cx[k] = simd::f32v(edge[k][0]);
                m.cy[k] = simd::f32v(edge[k][1]);
                m.c[k] = simd::f32v(edge[k][2]);
                const vec2 uv = in.opacity_uvs != nullptr ? in.opacity_uvs[index[k]] : vec2{};
                m.u[k] = simd::f32v(uv.x);
                m.v[k] = simd::f32v(uv.y);
                m.alpha[k] =
                    simd::f32v(in.colors != nullptr ? static_cast<float>(in.colors[index[k]].a) * unorm16 : 1.0f);
            }
            m.material = in.material;
        }

        // The lanes of render pixels (x, y) whose resolved opacity reaches the cutoff. NaN opacity
        // does not.
        simd::m32v mask_keeps(const FrameInputs &f, const Mask &m, const simd::i32v &x, uint32_t y) noexcept
        {
            const reconstruct::Barycentrics bc = reconstruct::barycentrics(
                m.cx, m.cy, m.c, reconstruct::center_x(x, f.view.ndc_x),
                simd::f32v(reconstruct::center_y(y, f.view.ndc_y)), f.view.ndc_x, f.view.ndc_y
            );
            return reconstruct::opacity(*m.material, bc, m.u, m.v, m.alpha) >= simd::f32v(m.material->alpha_cutoff);
        }

        struct NoMask
        {
        };

        simd::m32v keep(
            NoMask & /*mask*/,
            const TileJob & /*job*/,
            const PackedTriangle & /*t*/,
            const simd::m32v &pass,
            const simd::i32v & /*x*/,
            uint32_t /*y*/
        ) noexcept
        {
            return pass;
        }

        // The lanes of `pass` whose opacity reaches the cutoff. `mask` is set up at the first call,
        // while its material is still null.
        simd::m32v keep(
            Mask &mask,
            const TileJob &job,
            const PackedTriangle &t,
            const simd::m32v &pass,
            const simd::i32v &x,
            uint32_t y
        ) noexcept
        {
            if (mask.material == nullptr)
            {
                set_up_mask(*job.inputs, t.instance, t.primitive, mask);
            }
            return pass & mask_keeps(*job.inputs, mask, x, y);
        }

        // Counts the run of record (instance, primitive) at the pixels `mask` of the group of
        // RUN_PIXELS pixels from tile pixel `first` on, when the arena holds the row, and keeps it
        // while there is room. Returns where the depths of a kept run go, or else null.
        float *
        add_run(FragmentArena &arena, uint32_t instance, uint32_t primitive, uint32_t mask, size_t first) noexcept
        {
            const size_t row = first / TILE_SIZE;
            if (row < arena.row_begin || row >= arena.row_end)
            {
                return nullptr;
            }
            const auto count = static_cast<uint32_t>(std::popcount(mask));
            const bool keep = arena.kept_runs == arena.run_count && arena.kept_runs < arena.run_room &&
                              arena.kept + count <= arena.fragment_room;
            arena.fragments += count;
            ++arena.run_count;
            if (!keep)
            {
                return nullptr;
            }
            arena.runs[arena.kept_runs++] = { .instance = instance,
                                              .primitive = primitive,
                                              .first = arena.kept,
                                              .group = static_cast<uint16_t>(first / RUN_PIXELS),
                                              .mask = static_cast<uint16_t>(mask) };
            float *const depths = arena[FragmentPlane::Depth] + arena.kept;
            arena.kept += count;
            return depths;
        }
        static_assert(RUN_PIXELS == LANES);

        // Every pixel of a triangle in one tile: 8x8 blocks rejected by the edges and by depth, then
        // rows of 8 pixels. A masked triangle tests opacity only in rows where some pixel passes
        // depth, and sets its Mask up at the first. Without `Ids` only depth is written. A `Blend`
        // triangle writes nothing and adds the runs of pixels that pass depth to `arena` instead.
        template <bool Masked, bool Ids, bool Blend>
        void raster_triangle(const TileJob &job, const PackedTriangle &t, Floors &floors, FragmentArena *arena) noexcept
        {
            // The blend instantiation writes neither `mask` nor a block's `wrote`: it writes no depth.
            // NOLINTNEXTLINE(misc-const-correctness)
            std::conditional_t<Masked, Mask, NoMask> mask;
            const TriangleEdges edges = edges_of(t);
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
                const int64_t at = edges.c[k] + (int64_t{ edges.a[k] } * tile_x) + (int64_t{ edges.b[k] } * tile_y);
                start[k] = static_cast<int32_t>(std::clamp(at, -bound, bound));
            }
            const simd::i32v lanes = simd::lane_indices();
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
                        const int32_t a = edges.a[k];
                        const int32_t b = edges.b[k];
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
                    const uint32_t bit = 1U << index;
                    if ((floors.stale & bit) != 0)
                    {
                        floors.stale &= ~bit;
                        floors.at[index] = block_floor(job.depth, static_cast<uint32_t>(bx), static_cast<uint32_t>(by));
                    }
                    if (std::min(corners + t.depth_error, t.depth_max) <= floors.at[index])
                    {
                        continue;
                    }

                    const simd::i32v column = lanes + left;
                    const simd::m32v in_x = (column >= x0) & (column <= x1);
                    const simd::f32v along_x =
                        simd::f32v(t.depth) + (t.depth_dx * from_origin(column + tile_x, t.x[0]));
                    std::array<simd::i32v, 3> edge_x{};
                    for (size_t k = 0; k < 3; ++k)
                    {
                        edge_x[k] = simd::i32v(start[k]) + (column * edges.a[k]);
                    }
                    bool wrote = false; // NOLINT(misc-const-correctness): see `mask`
                    for (int32_t r = std::max(top, y0); r <= std::min(bottom, y1); ++r)
                    {
                        const simd::i32v e0 = edge_x[0] + simd::i32v(edges.b[0] * r);
                        const simd::i32v e1 = edge_x[1] + simd::i32v(edges.b[1] * r);
                        const simd::i32v e2 = edge_x[2] + simd::i32v(edges.b[2] * r);
                        // All three edges are at least 0 when none has its sign bit set.
                        const simd::m32v covered = ((e0 | e1 | e2) >= 0) & in_x;
                        const float dy = from_origin(tile_y + r, t.y[0]);
                        const simd::f32v z = along_x + (simd::f32v(t.depth_dy) * simd::f32v(dy));
                        const size_t offset = (static_cast<size_t>(r) * TILE_SIZE) + static_cast<size_t>(left);
                        const simd::f32v stored = simd::loadu(job.depth + offset);
                        const simd::m32v nearer = covered & (z > stored);
                        if (!simd::any(nearer))
                        {
                            continue;
                        }
                        if constexpr (Blend)
                        {
                            float *const depths =
                                add_run(*arena, t.instance, t.primitive, simd::bitmask(nearer), offset);
                            if (depths != nullptr)
                            {
                                simd::store_compressed(depths, z, nearer);
                            }
                        }
                        else
                        {
                            const simd::m32v pass =
                                keep(mask, job, t, nearer, column + tile_x, job.y + static_cast<uint32_t>(r));
                            if constexpr (Masked)
                            {
                                if (!simd::any(pass))
                                {
                                    continue;
                                }
                            }
                            write<Ids>(job, t, offset, pass, z, stored);
                            wrote = true;
                        }
                    }
                    if (wrote)
                    {
                        floors.at[index] = block_floor(job.depth, static_cast<uint32_t>(bx), static_cast<uint32_t>(by));
                    }
                }
            }
        }

        // Triangles whose bounds are at most this many pixels wide and tall take raster_small.
        constexpr int32_t SMALL_WIDTH = LANES;
        constexpr int32_t SMALL_HEIGHT = 16;

        // Judged by the corners too: the bounds end at the target's edges, where a far larger
        // triangle can show as little. Corners this close keep raster_small's edge functions
        // within int32.
        bool is_small(const PackedTriangle &t) noexcept
        {
            const auto near = [](int32_t a, int32_t b, int32_t pixels)
            { return std::abs(a - b) <= (pixels + 1) * SUBPIXEL_ONE; };
            return t.max_x - t.min_x < SMALL_WIDTH && t.max_y - t.min_y < SMALL_HEIGHT &&
                   near(t.x[1], t.x[0], SMALL_WIDTH) && near(t.x[2], t.x[0], SMALL_WIDTH) &&
                   near(t.y[1], t.y[0], SMALL_HEIGHT) && near(t.y[2], t.y[0], SMALL_HEIGHT);
        }

        // raster_triangle for an opaque triangle that is_small: a vector of pixels per row, without
        // rejecting blocks one by one.
        template <bool Ids> void raster_small(const TileJob &job, const PackedTriangle &t, Floors &floors) noexcept
        {
            const auto tile_x = static_cast<int32_t>(job.x);
            const auto tile_y = static_cast<int32_t>(job.y);
            constexpr auto last = static_cast<int32_t>(TILE_SIZE - 1);
            const int32_t x0 = std::max(t.min_x - tile_x, 0);
            const int32_t x1 = std::min(t.max_x - tile_x, last);
            const int32_t y0 = std::max(t.min_y - tile_y, 0);
            const int32_t y1 = std::min(t.max_y - tile_y, last);
            constexpr auto block = static_cast<int32_t>(BLOCK_SIZE);
            constexpr auto across = static_cast<int32_t>(TILE_SIZE / BLOCK_SIZE);
            // The width reaches two columns of blocks at most, the height three rows.
            static_assert(SMALL_WIDTH <= block + 1);
            float lowest = t.depth_max;
            uint32_t blocks = 0;
            for (int32_t by = y0 / block; by <= y1 / block; ++by)
            {
                for (const int32_t bx : { x0 / block, x1 / block })
                {
                    const auto index = static_cast<uint32_t>((by * across) + bx);
                    lowest = std::min(lowest, floors.at[index]);
                    blocks |= 1U << index;
                }
            }
            if (t.depth_max <= lowest)
            {
                return;
            }
            const int32_t left = std::min(x0, static_cast<int32_t>(TILE_SIZE) - LANES);
            const int32_t center_x = ((tile_x + left) * SUBPIXEL_ONE) + SUBPIXEL_HALF;
            const int32_t center_y = ((tile_y + y0) * SUBPIXEL_ONE) + SUBPIXEL_HALF;
            const simd::i32v lanes = simd::lane_indices();
            // edges_of's functions at the row's pixels. The factors are below 2^13 and 2^14.
            simd::i32v edge[3];
            simd::i32v down[3];
            for (size_t k = 0; k < 3; ++k)
            {
                const size_t to = k == 2 ? 0 : k + 1;
                const int32_t dx = t.x[to] - t.x[k];
                const int32_t dy = t.y[to] - t.y[k];
                const int32_t at =
                    (dx * (center_y - t.y[k])) - (dy * (center_x - t.x[k])) - (is_top_left(dx, dy) ? 0 : 1);
                static_assert(SUBPIXEL_ONE == 256);
                edge[k] = simd::i32v(at >> 8) - (lanes * dy); // NOLINT(hicpp-signed-bitwise)
                down[k] = simd::i32v(dx);
            }
            const simd::i32v column = lanes + left;
            const simd::m32v in_x = (column >= x0) & (column <= x1);
            const simd::f32v along_x = simd::f32v(t.depth) + (t.depth_dx * from_origin(column + tile_x, t.x[0]));
            for (int32_t r = y0; r <= y1; ++r)
            {
                const simd::m32v covered = ((edge[0] | edge[1] | edge[2]) >= 0) & in_x;
                for (size_t k = 0; k < 3; ++k)
                {
                    edge[k] = edge[k] + down[k];
                }
                const simd::f32v z = along_x + simd::f32v(t.depth_dy * from_origin(tile_y + r, t.y[0]));
                const size_t offset = (static_cast<size_t>(r) * TILE_SIZE) + static_cast<size_t>(left);
                const simd::f32v stored = simd::loadu(job.depth + offset);
                const simd::m32v pass = covered & (z > stored);
                if (simd::any(pass))
                {
                    write<Ids>(job, t, offset, pass, z, stored);
                }
            }
            floors.stale |= blocks;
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
                    set_up_mask(*job.inputs, c.instance, c.primitive, mask);
                    if ((simd::bitmask(mask_keeps(*job.inputs, mask, simd::i32v(c.x), c.y)) & 1U) == 0)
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
            const FrameInputs &f = *job.inputs;
            uint32_t v[2];
            reconstruct::element_vertices(draw.kind, draw.indices, index, v);
            reconstruct::Element e;
            if (!reconstruct::element_of(
                    f, f.scene.instances[instance].clip_rows, draw.kind, draw.half, draw.positions[v[0]],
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
            const simd::i32v lanes = simd::lane_indices();
            const uint32_t id = index | ELEMENT_PRIMITIVE;
            const int32_t start = (x0 / LANES) * LANES;
            reconstruct::QuadRows rows(e.quad, tile_x + start, tile_y + y0);
            for (int32_t r = y0; r <= y1; ++r)
            {
                rows.next(lanes);
                const simd::f32v py(static_cast<float>(tile_y + r) + 0.5f);
                for (int32_t left = start; left <= x1; left += LANES)
                {
                    const simd::i32v column = lanes + left;
                    const simd::f32v px = simd::to_f32(column + tile_x) + 0.5f;
                    const simd::m32v covered = reconstruct::element_covers(
                        e, rows.covers(left - start) & (column >= x0) & (column <= x1), px, py
                    );
                    if (!simd::any(covered))
                    {
                        continue;
                    }
                    const simd::f32v z = reconstruct::element_depth(f, e, px, py);
                    const size_t offset = (static_cast<size_t>(r) * TILE_SIZE) + static_cast<size_t>(left);
                    const simd::f32v stored = simd::loadu(job.depth + offset);
                    const simd::m32v nearer = covered & (z > stored);
                    simd::storeu(job.depth + offset, simd::select(nearer, z, stored));
                    if constexpr (Ids)
                    {
                        simd::storeu(
                            job.instance + offset,
                            simd::select(nearer, simd::u32v(instance), simd::loadu(job.instance + offset))
                        );
                        simd::storeu(
                            job.primitive + offset,
                            simd::select(nearer, simd::u32v(id), simd::loadu(job.primitive + offset))
                        );
                    }
                }
            }
        }

        // How many entries ahead of the raster an element entry's vertices start loading: a tile's
        // points and segments come from anywhere in their streams, so each would wait on memory.
        constexpr uint32_t PREFETCH_ENTRIES = 8;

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
            __builtin_prefetch(draw.positions + v[0]);
            __builtin_prefetch(draw.positions + v[1]);
        }

        // Inlined by force: GCC leaves a large instantiation out of line even with one caller,
        // which would reduce raster_tile, the symbol tools/check_vectorized.py inspects, to a jump.
        template <bool Ids> RASTERMINAL_ALWAYS_INLINE void raster(const TileJob &job) noexcept
        {
            // Locals, since the stores could otherwise alias `job` and reload its pointers. A
            // pixel's primitive is read only where it has an instance, so that target keeps stale
            // values.
            float *depth = job.depth;
            const simd::f32v cleared(0.0f);
            for (size_t i = 0; i < TILE_PIXELS; i += LANES)
            {
                simd::storeu(depth + i, cleared);
            }
            if constexpr (Ids)
            {
                uint32_t *instance = job.instance;
                const simd::u32v none(NO_GEOMETRY);
                for (size_t i = 0; i < TILE_PIXELS; i += LANES)
                {
                    simd::storeu(instance + i, none);
                }
            }
            Floors floors;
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
                        if (const PackedTriangle &t = chunk.triangles[index]; is_small(t))
                        {
                            raster_small<Ids>(job, t, floors);
                        }
                        else
                        {
                            raster_triangle<false, Ids, false>(job, t, floors, nullptr);
                        }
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
    } // namespace

    void raster_tile(const TileJob &job) noexcept
    {
        raster<true>(job);
    }

    void raster_depth_tile(const TileJob &job) noexcept
    {
        raster<false>(job);
    }

    // The opaque depth rejects blocks as it does in raster_tile, from floors of its final values.
    // Blend records are never masked (prep gives a material one alpha class).
    void raster_blend_tile(const TileJob &job, FragmentArena &arena) noexcept
    {
        arena.fragments = 0;
        arena.run_count = 0;
        arena.kept = 0;
        arena.kept_runs = 0;
        Floors floors;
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
                        float *const depth =
                            add_run(arena, r.instance, r.primitive, 1U << (offset % RUN_PIXELS), offset);
                        if (depth != nullptr)
                        {
                            *depth = r.depth;
                        }
                    }
                    continue;
                }
                if (!floored)
                {
                    for (uint32_t b = 0; b < TILE_BLOCKS; ++b)
                    {
                        floors.at[b] =
                            block_floor(job.depth, b % (TILE_SIZE / BLOCK_SIZE), b / (TILE_SIZE / BLOCK_SIZE));
                    }
                    floored = true;
                }
                raster_triangle<false, false, true>(job, chunk.triangles[index], floors, &arena);
            }
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
