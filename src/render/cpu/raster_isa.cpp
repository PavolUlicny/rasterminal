// The visibility raster of one tile (PLAN 5.3 and 5.10), compiled once per CPU level like
// kernels_isa.cpp, whose table exports it.

#include "src/render/cpu/isa.h"
#include "src/render/cpu/raster.h"

#include <algorithm>
#include <array>

#include "src/render/cpu/isa_begin.h"

namespace render::cpu::RASTERMINAL_ISA
{
#include "src/render/cpu/simd/simd.h"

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

        // Every pixel of a triangle in one tile: 8x8 blocks rejected by the edges and by depth,
        // then rows of 8 pixels. `floors` holds each block's lowest stored depth.
        void
        raster_triangle(const TileJob &job, const TriangleSetup &t, std::array<float, TILE_BLOCKS> &floors) noexcept
        {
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
                    bool wrote = false;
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
                        const simd::m32x8 pass = covered & (z > stored);
                        if (!simd::any(pass))
                        {
                            continue;
                        }
                        simd::storeu(job.depth + offset, simd::select(pass, z, stored));
                        simd::storeu(
                            job.instance + offset,
                            simd::select(pass, simd::u32x8(t.instance), simd::loadu(job.instance + offset))
                        );
                        simd::storeu(
                            job.primitive + offset,
                            simd::select(pass, simd::u32x8(t.primitive), simd::loadu(job.primitive + offset))
                        );
                        wrote = true;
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
        void raster_compact(const TileJob &job, const CompactRecord &c) noexcept
        {
            const size_t offset = (size_t{ c.y - job.y } * TILE_SIZE) + (c.x - job.x);
            if (c.depth > job.depth[offset])
            {
                job.depth[offset] = c.depth;
                job.instance[offset] = c.instance;
                job.primitive[offset] = c.primitive;
            }
        }
    } // namespace

    void RASTERMINAL_KERNEL_CALL raster_tile(const TileJob &job) noexcept
    {
        // Locals, since the stores could otherwise alias `job` and reload its pointers. A pixel's
        // primitive is read only where it has an instance, so that target keeps stale values.
        float *depth = job.depth;
        uint32_t *instance = job.instance;
        const simd::f32x8 cleared(0.0f);
        const simd::u32x8 none(NO_GEOMETRY);
        for (size_t i = 0; i < TILE_PIXELS; i += 8)
        {
            simd::storeu(depth + i, cleared);
            simd::storeu(instance + i, none);
        }
        std::array<float, TILE_BLOCKS> floors{};
        for (size_t c = 0; c < job.chunk_count; ++c)
        {
            const BinChunk &chunk = job.chunks[c];
            for (uint32_t e = chunk.tile_start[job.tile]; e < chunk.tile_start[job.tile + 1]; ++e)
            {
                const uint32_t entry = chunk.entries[e];
                if ((entry & COMPACT_ENTRY) != 0)
                {
                    raster_compact(job, chunk.compact[entry & ~COMPACT_ENTRY]);
                }
                else
                {
                    raster_triangle(job, chunk.triangles[entry], floors);
                }
            }
        }
    }
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"
