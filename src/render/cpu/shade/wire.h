#if defined(RT_SHADE_WIRE_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_WIRE_H
#undef RT_SHADE_WIRE_H
#else
#define RT_SHADE_WIRE_H
#endif

// Wireframe segments, set up LANES at a time and drawn into a tile's coverage.
// Needs: data/frame.h, data/tile.h, data/triangles.h, <algorithm>, <bit>

#include "src/render/cpu/geometry/reconstruct.h" // IWYU pragma: export
#include "src/render/cpu/geometry/subpixel.h"    // IWYU pragma: export
#include "src/render/cpu/shade/batch.h"          // IWYU pragma: export

namespace shading
{
    // LANES Wireframe segments of one draw-instance, set up across lanes as element_of and
    // element_quad set up each one, operation for operation, so every lane holds the bits the
    // scalar setup gives. The quad's edge functions are taken at the tile's top-left pixel.
    struct WireLanes
    {
        // Local ends: x, y and z of the first, then of the second.
        alignas(LANE_ALIGN) float ends[6][LANES];
        alignas(LANE_ALIGN) float x[LANES]; // the clipped first end, render pixels
        alignas(LANE_ALIGN) float y[LANES];
        alignas(LANE_ALIGN) float nx[LANES];
        alignas(LANE_ALIGN) float ny[LANES];
        // Quad's edge k at the tile's pixel (dx, dy): c[k] + a[k] dx + b[k] dy. Within
        // +-2^30, which keeps every sign over the tile and its sums within int32.
        alignas(LANE_ALIGN) int32_t a[4][LANES];
        alignas(LANE_ALIGN) int32_t b[4][LANES];
        alignas(LANE_ALIGN) int32_t c[4][LANES];
        // The pixels of the tile within the quad's bounds, inclusive.
        alignas(LANE_ALIGN) int32_t x0[LANES];
        alignas(LANE_ALIGN) int32_t x1[LANES];
        alignas(LANE_ALIGN) int32_t y0[LANES];
        alignas(LANE_ALIGN) int32_t y1[LANES];
    };

    // Snapped corners within this many 1/256 pixels of the tile's corner keep the edge
    // functions' products below 2^30 each, so they evaluate in int32.
    inline constexpr int32_t WIRE_NEAR = 16384;

    // Sets up `count` lanes from their ends through clip rows `rows`, with `half` the line's half
    // width, for the tile at render pixel (tile_x, tile_y). Returns a bit per lane whose segment
    // the scalar setup keeps and whose quad's bounds reach a pixel of the tile.
    inline uint32_t wire_lanes(
        const FrameInputs &f,
        const float (&rows)[4][4],
        float half,
        uint32_t count,
        int32_t tile_x,
        int32_t tile_y,
        WireLanes &l
    ) noexcept
    {
        const auto width = static_cast<float>(f.view.width);
        const auto height = static_cast<float>(f.view.height);
        f32v a[4];
        f32v b[4];
        {
            const f32v ax = simd::load(l.ends[0]);
            const f32v ay = simd::load(l.ends[1]);
            const f32v az = simd::load(l.ends[2]);
            const f32v bx = simd::load(l.ends[3]);
            const f32v by = simd::load(l.ends[4]);
            const f32v bz = simd::load(l.ends[5]);
            for (size_t r = 0; r < 4; ++r)
            {
                const float *row = rows[r];
                a[r] = (row[0] * ax) + (row[1] * ay) + (row[2] * az) + row[3];
                b[r] = (row[0] * bx) + (row[1] * by) + (row[2] * bz) + row[3];
            }
        }
        const float guard_x = 1.0f + ((2.0f * GUARD_PIXELS) / width);
        const float guard_y = 1.0f + ((2.0f * GUARD_PIXELS) / height);
        const auto distances = [guard_x, guard_y](const f32v(&v)[4], f32v(&d)[5]) SIMD_LAMBDA
        {
            d[0] = v[3] - v[2];
            d[1] = (guard_x * v[3]) - v[0];
            d[2] = (guard_x * v[3]) + v[0];
            d[3] = (guard_y * v[3]) - v[1];
            d[4] = (guard_y * v[3]) + v[1];
        };
        f32v da[5];
        f32v db[5];
        distances(a, da);
        distances(b, db);
        // std::max and std::min's choices, which keep the first argument on a tie or a NaN.
        f32v first(0.0f);
        f32v last(1.0f);
        m32v kept = simd::lane_indices() < i32v(count);
        for (size_t k = 0; k < 5; ++k)
        {
            const m32v in_a = da[k] >= 0.0f;
            const m32v in_b = db[k] >= 0.0f;
            kept = kept & (in_a | in_b);
            const f32v cut = da[k] / (da[k] - db[k]);
            first = simd::select(~in_a & (first < cut), cut, first);
            last = simd::select(in_a & ~in_b & (cut < last), cut, last);
        }
        kept = kept & (first <= last);
        f32v x[2];
        f32v y[2];
        for (size_t end = 0; end < 2; ++end)
        {
            const f32v t = end == 0 ? first : last;
            f32v v[4];
            for (size_t r = 0; r < 4; ++r)
            {
                v[r] = a[r] + ((b[r] - a[r]) * t);
            }
            const f32v inverse_w = 1.0f / v[3];
            x[end] = ((v[0] * inverse_w * 0.5f) + 0.5f) * width;
            y[end] = (0.5f - (v[1] * inverse_w * 0.5f)) * height;
        }
        const f32v dx = x[1] - x[0];
        const f32v dy = y[1] - y[0];
        const f32v squared = (dx * dx) + (dy * dy);
        kept = kept & (squared > 0.0f) & (squared < std::numeric_limits<float>::infinity());
        const f32v inverse_length = simd::sqrt(1.0f / squared);
        const f32v nx = -dy * inverse_length;
        const f32v ny = dx * inverse_length;
        simd::store(l.x, x[0]);
        simd::store(l.y, y[0]);
        simd::store(l.nx, nx);
        simd::store(l.ny, ny);

        const float reach = half + 0.5f;
        const f32v ox = nx * reach;
        const f32v oy = ny * reach;
        const i32v sx[4] = { subpixel::snap(x[0] + ox), subpixel::snap(x[0] - ox), subpixel::snap(x[1] - ox),
                             subpixel::snap(x[1] + ox) };
        const i32v sy[4] = { subpixel::snap(y[0] + oy), subpixel::snap(y[0] - oy), subpixel::snap(y[1] - oy),
                             subpixel::snap(y[1] + oy) };
        const i32v origin_x(tile_x * SUBPIXEL_ONE);
        const i32v origin_y(tile_y * SUBPIXEL_ONE);
        m32v near = kept;
        i32v rx[4];
        i32v ry[4];
        for (size_t k = 0; k < 4; ++k)
        {
            rx[k] = sx[k] - origin_x;
            ry[k] = sy[k] - origin_y;
            near = near & (simd::abs(rx[k]) < WIRE_NEAR) & (simd::abs(ry[k]) < WIRE_NEAR);
        }
        for (size_t k = 0; k < 4; ++k)
        {
            const size_t to = (k + 1) % 4;
            const i32v ex = sx[to] - sx[k];
            const i32v ey = sy[to] - sy[k];
            // quad_of's top-left rule.
            const i32v exclusive = simd::select((ey > 0) | ((ey == 0) & (ex <= 0)), i32v(1), i32v(0));
            simd::store(l.a[k], -ey);
            simd::store(l.b[k], ex);
            // Wrapping arithmetic: exact for near lanes, and far lanes are redone below.
            const simd::u32v sum = (simd::as_u32(ey) * simd::as_u32(rx[k])) - (simd::as_u32(ex) * simd::as_u32(ry[k])) +
                                   (simd::as_u32(ex - ey) * simd::u32v(SUBPIXEL_HALF)) - simd::as_u32(exclusive);
            simd::store(l.c[k], simd::as_i32(sum) >> 8);
        }
        const i32v left = simd::min(simd::min(sx[0], sx[1]), simd::min(sx[2], sx[3]));
        const i32v right = simd::max(simd::max(sx[0], sx[1]), simd::max(sx[2], sx[3]));
        const i32v top = simd::min(simd::min(sy[0], sy[1]), simd::min(sy[2], sy[3]));
        const i32v bottom = simd::max(simd::max(sy[0], sy[1]), simd::max(sy[2], sy[3]));
        constexpr auto last_pixel = static_cast<int32_t>(TILE_SIZE - 1);
        const auto frame_x = static_cast<int32_t>(f.view.width) - 1 - tile_x;
        const auto frame_y = static_cast<int32_t>(f.view.height) - 1 - tile_y;
        const i32v x0 = simd::max(subpixel::first_center(left) - tile_x, i32v(0));
        const i32v x1 = simd::min(subpixel::last_center(right) - tile_x, i32v(std::min(frame_x, last_pixel)));
        const i32v y0 = simd::max(subpixel::first_center(top) - tile_y, i32v(0));
        const i32v y1 = simd::min(subpixel::last_center(bottom) - tile_y, i32v(std::min(frame_y, last_pixel)));
        simd::store(l.x0, x0);
        simd::store(l.x1, x1);
        simd::store(l.y0, y0);
        simd::store(l.y1, y1);
        const uint32_t drawn = simd::bitmask(kept & (x0 <= x1) & (y0 <= y1));
        // Far corners take each edge's constant in int64, as quad_of does, then the clamp.
        const uint32_t far_lanes = drawn & ~simd::bitmask(near);
        if (far_lanes == 0)
        {
            return drawn;
        }
        alignas(LANE_ALIGN) int32_t corner_x[4][LANES];
        alignas(LANE_ALIGN) int32_t corner_y[4][LANES];
        for (size_t k = 0; k < 4; ++k)
        {
            simd::store(corner_x[k], rx[k]);
            simd::store(corner_y[k], ry[k]);
        }
        for (uint32_t far = far_lanes; far != 0; far &= far - 1)
        {
            const auto lane = static_cast<size_t>(std::countr_zero(far));
            for (size_t k = 0; k < 4; ++k)
            {
                const size_t to = (k + 1) % 4;
                const int64_t ex = int64_t{ corner_x[to][lane] } - corner_x[k][lane];
                const int64_t ey = int64_t{ corner_y[to][lane] } - corner_y[k][lane];
                const auto exclusive = static_cast<int64_t>(
                    static_cast<unsigned>(ey > 0) | (static_cast<unsigned>(ey == 0) & static_cast<unsigned>(ex <= 0))
                );
                const int64_t at_origin = (ey * corner_x[k][lane]) - (ex * corner_y[k][lane]);
                constexpr int64_t bound = 1'073'741'824;
                l.c[k][lane] = static_cast<int32_t>(
                    std::clamp(subpixel::floor_div(at_origin + ((ex - ey) * SUBPIXEL_HALF) - exclusive), -bound, bound)
                );
            }
        }
        return drawn;
    }

    // Composites the coverage of lane `lane` of `l` into the tile's coverage plane, LANES
    // columns of a row at a time.
    inline void wire_lane(
        const WireLanes &l, size_t lane, const f32v &half, int32_t tile_x, int32_t tile_y, float *coverage
    ) noexcept
    {
        const i32v lanes = simd::lane_indices();
        const int32_t x0 = l.x0[lane];
        const int32_t x1 = l.x1[lane];
        const int32_t y0 = l.y0[lane];
        const int32_t y1 = l.y1[lane];
        const float ex = l.x[lane];
        const float ey = l.y[lane];
        const float nx = l.nx[lane];
        const float ny = l.ny[lane];
        // A quad narrower than LANES columns takes one group, which stays within the row; a
        // wider one takes aligned groups.
        constexpr auto last_group = static_cast<int32_t>(TILE_SIZE - LANES);
        const bool narrow = x1 - x0 < LANES;
        const int32_t start = narrow ? std::min(x0, last_group) : (x0 / LANES) * LANES;
        int32_t step_x[4];
        int32_t step_y[4];
        i32v row[4];
        for (size_t k = 0; k < 4; ++k)
        {
            step_x[k] = l.a[k][lane];
            step_y[k] = l.b[k][lane];
            row[k] = i32v(l.c[k][lane] + (step_x[k] * start) + (step_y[k] * y0)) + (lanes * step_x[k]);
        }
        // The distance to the line is |across + down| with the two products of the scalar
        // setup's dot product.
        const auto put = [&](const m32v &covered, const f32v &across, int32_t r, int32_t left) SIMD_LAMBDA
        {
            const f32v down((static_cast<float>(tile_y + r) + 0.5f - ey) * ny);
            const f32v distance = simd::abs(across + down);
            const f32v a = simd::select(covered, wide::line_coverage(distance, half), f32v(0.0f));
            float *pixels = coverage + (static_cast<size_t>(r) * TILE_SIZE) + static_cast<size_t>(left);
            simd::storeu(pixels, a + (simd::loadu(pixels) * (1.0f - a)));
        };
        if (narrow)
        {
            const i32v column = lanes + start;
            const m32v inside = (column >= x0) & (column <= x1);
            const f32v across = (simd::to_f32(column + tile_x) + 0.5f - ex) * nx;
            for (int32_t r = y0; r <= y1; ++r)
            {
                const m32v covered = ((row[0] | row[1] | row[2] | row[3]) >= 0) & inside;
                if (simd::any(covered))
                {
                    put(covered, across, r, start);
                }
                for (size_t k = 0; k < 4; ++k)
                {
                    row[k] = row[k] + step_y[k];
                }
            }
            return;
        }
        for (int32_t r = y0; r <= y1; ++r)
        {
            for (int32_t left = start; left <= x1; left += LANES)
            {
                const i32v column = lanes + left;
                const int32_t offset = left - start;
                i32v sign_bits(0);
                for (size_t k = 0; k < 4; ++k)
                {
                    sign_bits = sign_bits | (row[k] + i32v(offset * step_x[k]));
                }
                const m32v covered = (sign_bits >= 0) & (column >= x0) & (column <= x1);
                if (simd::any(covered))
                {
                    put(covered, (simd::to_f32(column + tile_x) + 0.5f - ex) * nx, r, left);
                }
            }
            for (size_t k = 0; k < 4; ++k)
            {
                row[k] = row[k] + step_y[k];
            }
        }
    }
} // namespace shading

#endif
