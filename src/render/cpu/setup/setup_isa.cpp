// The front end's per-vertex and per-triangle passes, compiled once per CPU level like
// kernels_isa.cpp, whose table exports them.
//
// These objects compile without fast math and without contraction (CMakeLists.txt), so every level
// and the scalar paths here compute the same bits: the vertices snap to the same points on every
// level, and a compact record's depth equals what raster_isa.cpp computes for the triangle.

#include "src/math/linalg.h"
#include "src/platform/compiler.h"
#include "src/render/cpu/data/front.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/setup/setup_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/geometry/subpixel.h"
#include "src/render/cpu/setup/setup_isa.h"
#include "src/render/cpu/simd/simd.h"

    namespace
    {
        using simd::LANE_ALIGN;
        using simd::LANES;
        using subpixel::first_center;
        using subpixel::last_center;
        using subpixel::snap;

        // The x plane holds OUTSIDE | outcode for a vertex outside the near plane or the guard
        // band. Snapped coordinates are above -2^23, so any x below OUTSIDE_BELOW is the marker.
        constexpr int32_t OUTSIDE = std::numeric_limits<int32_t>::min();
        constexpr int32_t OUTSIDE_BELOW = -16777216; // -2^24
        // A triangle whose vertex coordinate differences are all below this has a doubled area
        // within int32: two products below 2^30 each.
        constexpr int32_t SMALL_EXTENT = 32768; // 2^15

        // Outcode bits of the clip planes.
        constexpr uint32_t CLIP_NEAR = 1U << 0U; // reverse-Z: z <= w
        constexpr uint32_t CLIP_RIGHT = 1U << 1U;
        constexpr uint32_t CLIP_LEFT = 1U << 2U;
        constexpr uint32_t CLIP_TOP = 1U << 3U;
        constexpr uint32_t CLIP_BOTTOM = 1U << 4U;
        constexpr uint32_t CLIP_ALL = (1U << 5U) - 1U;
        constexpr std::array<uint32_t, 5> PLANES = { CLIP_NEAR, CLIP_RIGHT, CLIP_LEFT, CLIP_TOP, CLIP_BOTTOM };
        // Sutherland-Hodgman against five planes adds at most one vertex per plane.
        constexpr size_t MAX_CLIPPED = 3 + 5;
        static_assert(MAX_CLIPPED - 2 == MAX_FAN);

        // Triangles per reject pass of setup_triangles, which queues the rest by their index in the
        // block with these flags.
        constexpr size_t SETUP_BLOCK = 512;
        constexpr uint32_t QUEUE_CLIP = 1U << 31U;
        constexpr uint32_t QUEUE_SINGLE = 1U << 30U; // covers the one pixel center in its bounds
        constexpr uint32_t QUEUE_INDEX = QUEUE_SINGLE - 1U;
        static_assert(SETUP_BLOCK <= QUEUE_INDEX);

        // Counts a triangle into every tile of its bounds that it reaches.
        RASTERMINAL_NOINLINE void
        count_reached_tiles(const PackedTriangle &s, uint32_t *counts, uint32_t tiles_x) noexcept
        {
            const TriangleEdges edges = edges_of(s);
            for (uint32_t ty = s.min_y / TILE_SIZE; ty <= s.max_y / TILE_SIZE; ++ty)
            {
                for (uint32_t tx = s.min_x / TILE_SIZE; tx <= s.max_x / TILE_SIZE; ++tx)
                {
                    if (reaches_tile(s, edges, tx, ty))
                    {
                        ++counts[(size_t{ ty } * tiles_x) + tx];
                    }
                }
            }
        }

        struct Clip
        {
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            float w = 0.0f;
        };

        // The scalar twin of the wide transform in transform().
        Clip to_clip(const std::array<float, 16> &m, const vec3 &p) noexcept
        {
            return { ((m[0] * p.x) + (m[4] * p.y)) + (m[8] * p.z) + m[12],
                     ((m[1] * p.x) + (m[5] * p.y)) + (m[9] * p.z) + m[13],
                     ((m[2] * p.x) + (m[6] * p.y)) + (m[10] * p.z) + m[14],
                     ((m[3] * p.x) + (m[7] * p.y)) + (m[11] * p.z) + m[15] };
        }

        // Positive inside the plane.
        float distance(uint32_t plane, const Clip &v, const FrontFrame &f) noexcept
        {
            switch (plane)
            {
            case CLIP_NEAR:
                return v.w - v.z;
            case CLIP_RIGHT:
                return (f.guard_x * v.w) - v.x;
            case CLIP_LEFT:
                return (f.guard_x * v.w) + v.x;
            case CLIP_TOP:
                return (f.guard_y * v.w) - v.y;
            default:
                return (f.guard_y * v.w) + v.y;
            }
        }

        uint32_t outcode(const Clip &v, const FrontFrame &f) noexcept
        {
            return std::accumulate(
                PLANES.begin(), PLANES.end(), 0U,
                [&v, &f](uint32_t code, uint32_t plane) { return code | (distance(plane, v, f) < 0.0f ? plane : 0U); }
            );
        }

        // From the inside vertex toward the outside one, so two triangles sharing the edge get
        // the same point.
        Clip crossing(const Clip &inside, float d_inside, const Clip &outside, float d_outside) noexcept
        {
            const float t = d_inside / (d_inside - d_outside);
            return { inside.x + ((outside.x - inside.x) * t), inside.y + ((outside.y - inside.y) * t),
                     inside.z + ((outside.z - inside.z) * t), inside.w + ((outside.w - inside.w) * t) };
        }

        // One vertex in render pixels (+y down) snapped to 1/256 pixel, and its reverse-Z depth.
        struct Snapped
        {
            int32_t x = 0;
            int32_t y = 0;
            float depth = 0.0f;
        };

        Snapped project(const Clip &v, const FrontFrame &f) noexcept
        {
            const float inv_w = 1.0f / v.w;
            const float half = inv_w * 0.5f;
            // NDC has +y up and row 0 at the top.
            return { snap(((v.x * half) + 0.5f) * static_cast<float>(f.width)),
                     snap((0.5f - (v.y * half)) * static_cast<float>(f.height)), v.z * inv_w };
        }

        // Up to LANES triangles inside the near plane and the guard band, one per lane.
        struct Batch
        {
            simd::i32v x[3]; // 1/256 pixel
            simd::i32v y[3];
            simd::f32v depth[3];
            simd::i32v primitive;
        };

        // Clips triangle `primitive` against the near plane and the guard band in clip space, then
        // puts the clipped polygon's fan into `t` and returns how many triangles it has.
        RASTERMINAL_NOINLINE size_t
        clip(const FrontFrame &frame, const SetupJob &job, size_t primitive, Batch &t) noexcept
        {
            const uint32_t *index = job.indices + (primitive * 3);
            std::array<Clip, MAX_CLIPPED> polygon = { to_clip(job.clip_from_local, job.positions[index[0]]),
                                                      to_clip(job.clip_from_local, job.positions[index[1]]),
                                                      to_clip(job.clip_from_local, job.positions[index[2]]) };
            const uint32_t crossed =
                outcode(polygon[0], frame) | outcode(polygon[1], frame) | outcode(polygon[2], frame);
            std::array<Clip, MAX_CLIPPED> clipped{};
            size_t count = 3;
            for (const uint32_t plane : PLANES)
            {
                if ((crossed & plane) == 0)
                {
                    continue;
                }
                size_t out = 0;
                for (size_t i = 0; i < count; ++i)
                {
                    const Clip &p = polygon[i];
                    const Clip &q = polygon[(i + 1) % count];
                    const float dp = distance(plane, p, frame);
                    const float dq = distance(plane, q, frame);
                    if (dp >= 0.0f)
                    {
                        clipped[out++] = p;
                    }
                    if ((dp >= 0.0f) != (dq >= 0.0f))
                    {
                        clipped[out++] = dp >= 0.0f ? crossing(p, dp, q, dq) : crossing(q, dq, p, dp);
                    }
                }
                std::swap(polygon, clipped);
                count = out;
                if (count < 3)
                {
                    return 0;
                }
            }
            static_assert(MAX_FAN <= LANES);
            alignas(LANE_ALIGN) std::array<std::array<int32_t, LANES>, 3> x{};
            alignas(LANE_ALIGN) std::array<std::array<int32_t, LANES>, 3> y{};
            alignas(LANE_ALIGN) std::array<std::array<float, LANES>, 3> depth{};
            const Snapped first = project(polygon[0], frame);
            Snapped previous = project(polygon[1], frame);
            const size_t fan = count - 2;
            for (size_t i = 0; i < fan; ++i)
            {
                const Snapped next = project(polygon[i + 2], frame);
                size_t k = 0;
                for (const Snapped &v : { first, previous, next })
                {
                    x[k][i] = v.x;
                    y[k][i] = v.y;
                    depth[k][i] = v.depth;
                    ++k;
                }
                previous = next;
            }
            for (size_t k = 0; k < 3; ++k)
            {
                t.x[k] = simd::load(x[k].data());
                t.y[k] = simd::load(y[k].data());
                t.depth[k] = simd::load(depth[k].data());
            }
            t.primitive = simd::i32v(static_cast<int32_t>(primitive));
            return fan;
        }

        simd::i32v min3(const simd::i32v (&v)[3]) noexcept
        {
            return simd::min(simd::min(v[0], v[1]), v[2]);
        }
        simd::i32v max3(const simd::i32v (&v)[3]) noexcept
        {
            return simd::max(simd::max(v[0], v[1]), v[2]);
        }

        // Swaps corners 1 and 2 in the lanes of `swap`, which orients a clockwise triangle. Corner 0
        // stays the depth's origin.
        template <class V> void orient(V (&corner)[3], const simd::m32v &swap) noexcept
        {
            const V one = corner[1];
            corner[1] = simd::select(swap, corner[2], one);
            corner[2] = simd::select(swap, one, corner[2]);
        }

        struct DepthPlane
        {
            simd::f32v dx;
            simd::f32v dy;
            simd::f32v max;
            simd::f32v error;
        };

        // PackedTriangle's depth coefficients and bounds for oriented triangles that span `wide` by
        // `tall` 1/256 pixels and have twice `area` as their area, solved in double.
        DepthPlane
        depth_plane(const Batch &t, const simd::i32v &wide, const simd::i32v &tall, const simd::f64v &area) noexcept
        {
            using simd::f64v;
            const f64v one(1.0 / SUBPIXEL_ONE);
            const f64v x1 = f64v(t.x[1] - t.x[0]) * one;
            const f64v y1 = f64v(t.y[1] - t.y[0]) * one;
            const f64v x2 = f64v(t.x[2] - t.x[0]) * one;
            const f64v y2 = f64v(t.y[2] - t.y[0]) * one;
            const f64v z(t.depth[0]);
            const f64v d1 = f64v(t.depth[1]) - z;
            const f64v d2 = f64v(t.depth[2]) - z;
            const f64v pixels = (area * one) * one;
            DepthPlane p;
            p.dx = simd::to_f32(((d1 * y2) - (d2 * y1)) / pixels);
            p.dy = simd::to_f32(((d2 * x1) - (d1 * x2)) / pixels);
            const f64v dx(p.dx);
            const f64v dy(p.dy);
            const f64v highest = simd::max(simd::max(z, (z + (dx * x1)) + (dy * y1)), (z + (dx * x2)) + (dy * y2));
            // The raster evaluates the plane at pixel centers in three float operations, and at
            // block corners up to a block past the corners: 2^-20 of the largest term bounds both
            // roundings with room to spare.
            const f64v block(static_cast<double>(BLOCK_SIZE));
            const f64v largest = (simd::abs(z) + (simd::abs(dx) * ((f64v(wide) * one) + block))) +
                                 (simd::abs(dy) * ((f64v(tall) * one) + block));
            const f64v error = largest * f64v(0x1p-20);
            p.error = simd::to_f32(error);
            p.max = simd::to_f32(highest + error);
            return p;
        }

        // Culls and sets up the triangles of `t` in the lanes of `used`, and appends their records
        // to `bins`, a compact one in the lanes of `single`. `bins` has room for LANES of each.
        RASTERMINAL_ALWAYS_INLINE void emit(
            const FrontFrame &frame, const SetupJob &job, Batch &t, uint32_t used, uint32_t single, SetupBins &bins
        ) noexcept
        {
            using simd::f32v;
            using simd::f64v;
            using simd::i32v;
            using simd::m32v;
            const i32v low_x = min3(t.x);
            const i32v low_y = min3(t.y);
            const i32v high_x = max3(t.x);
            const i32v high_y = max3(t.y);
            const i32v first_x = first_center(low_x);
            const i32v first_y = first_center(low_y);
            const i32v left = simd::max(first_x, 0);
            const i32v top = simd::max(first_y, 0);
            const i32v right = simd::min(last_center(high_x), static_cast<int32_t>(frame.width) - 1);
            const i32v bottom = simd::min(last_center(high_y), static_cast<int32_t>(frame.height) - 1);

            // Twice the signed area in y-down pixels, negative when counterclockwise in y-up NDC,
            // the front face. Products of two coordinate differences below 2^24 are exact in double.
            const f64v area =
                (f64v(t.x[1] - t.x[0]) * f64v(t.y[2] - t.y[0])) - (f64v(t.y[1] - t.y[0]) * f64v(t.x[2] - t.x[0]));
            const m32v negative = area < f64v(0.0);
            m32v dropped = (left > right) | (top > bottom) | (area == f64v(0.0));
            if (job.cull_back)
            {
                dropped = dropped | (job.flip_winding ? negative : ~negative);
            }
            const uint32_t kept = used & ~simd::bitmask(dropped);
            if (kept == 0)
            {
                return;
            }
            orient(t.x, negative);
            orient(t.y, negative);
            orient(t.depth, negative);
            const DepthPlane plane = depth_plane(t, high_x - low_x, high_y - low_y, simd::abs(area));
            const i32v primitive = t.primitive | static_cast<int32_t>(job.primitive_bits);

            static_assert(TILE_SIZE == 32);
            const i32v tile_x = left >> 5;
            const i32v tile_y = top >> 5;
            alignas(LANE_ALIGN) std::array<uint32_t, LANES> tile;
            alignas(LANE_ALIGN) std::array<uint32_t, LANES> wide;
            alignas(LANE_ALIGN) std::array<uint32_t, LANES> tall;
            simd::store(tile.data(), simd::as_u32((tile_y * static_cast<int32_t>(frame.tiles_x)) + tile_x));
            simd::store(wide.data(), simd::as_u32((right >> 5) - tile_x));
            simd::store(tall.data(), simd::as_u32((bottom >> 5) - tile_y));
            uint32_t *counts = bins.tile_counts + 1;

            const uint32_t whole = kept & ~single;
            if (whole != 0)
            {
                // The other lanes share the last entry, past every kept one.
                PackedTriangle *next = bins.triangles + bins.triangle_count;
                PackedTriangle *spare = next + LANES - 1;
                std::array<PackedTriangle *, LANES> to;
                for (uint32_t l = 0; l < LANES; ++l)
                {
                    const uint32_t keeps = (whole >> l) & 1U;
                    to[l] = keeps != 0 ? next : spare;
                    next += keeps;
                }
                // The members of PackedTriangle in order.
                using simd::as_u32;
                const simd::u32v head[8] = { as_u32(t.x[0]), as_u32(t.x[1]), as_u32(t.x[2]),     as_u32(t.y[0]),
                                             as_u32(t.y[1]), as_u32(t.y[2]), as_u32(t.depth[0]), as_u32(plane.dx) };
                const simd::u32v tail[8] = { as_u32(plane.dy),
                                             as_u32(plane.max),
                                             as_u32(plane.error),
                                             simd::u32v(job.instance),
                                             as_u32(primitive),
                                             as_u32(simd::pack16(left, top)),
                                             as_u32(simd::pack16(right, bottom)),
                                             simd::u32v(0U) };
                simd::store_rows8([&to](int l) SIMD_LAMBDA -> void * { return to[static_cast<size_t>(l)]; }, head);
                simd::store_rows8(
                    [&to](int l) SIMD_LAMBDA -> void * { return &to[static_cast<size_t>(l)]->depth_dy; }, tail
                );
                for (uint32_t rest = whole; rest != 0; rest &= rest - 1)
                {
                    const auto l = static_cast<size_t>(std::countr_zero(rest));
                    const uint32_t across = wide[l];
                    const uint32_t down = tall[l];
                    if (across <= 1 && down <= 1)
                    {
                        // Whether a small triangle crosses a tile edge is close to random, so up to
                        // four tiles are counted without branching: the ones it misses add zero.
                        uint32_t *top_left = counts + tile[l];
                        uint32_t *bottom_left = top_left + (size_t{ down } * frame.tiles_x);
                        ++top_left[0];
                        top_left[across] += across;
                        bottom_left[0] += down;
                        bottom_left[across] += across & down;
                    }
                    else
                    {
                        count_reached_tiles(*to[l], counts, frame.tiles_x);
                    }
                }
            }
            if (const uint32_t ones = kept & single; ones != 0)
            {
                // raster_isa.cpp's depth at the pixel center, in its order. The distances are
                // integers below 2^24, so their floats are exact.
                const auto from_origin = [](const i32v &pixel, const i32v &origin) SIMD_LAMBDA {
                    return simd::to_f32((pixel * SUBPIXEL_ONE) + SUBPIXEL_HALF - origin) *
                           (1.0f / static_cast<float>(SUBPIXEL_ONE));
                };
                const f32v z = (t.depth[0] + (plane.dx * from_origin(first_x, t.x[0]))) +
                               (plane.dy * from_origin(first_y, t.y[0]));
                alignas(LANE_ALIGN) std::array<int32_t, LANES> px;
                alignas(LANE_ALIGN) std::array<int32_t, LANES> py;
                alignas(LANE_ALIGN) std::array<float, LANES> pz;
                alignas(LANE_ALIGN) std::array<uint32_t, LANES> id;
                simd::store(px.data(), first_x);
                simd::store(py.data(), first_y);
                simd::store(pz.data(), z);
                simd::store(id.data(), simd::as_u32(primitive));
                size_t n = bins.compact_count;
                for (uint32_t rest = ones; rest != 0; rest &= rest - 1)
                {
                    const auto l = static_cast<size_t>(std::countr_zero(rest));
                    bins.compact[n++] = { .x = static_cast<uint16_t>(px[l]),
                                          .y = static_cast<uint16_t>(py[l]),
                                          .depth = pz[l],
                                          .instance = job.instance,
                                          .primitive = id[l] };
                    ++counts[tile[l]];
                }
            }
            const uint32_t flags = job.masked ? MASKED_ENTRY : 0U;
            for (uint32_t rest = kept; rest != 0; rest &= rest - 1)
            {
                const bool compact = ((single >> static_cast<uint32_t>(std::countr_zero(rest))) & 1U) != 0;
                size_t &records = compact ? bins.compact_count : bins.triangle_count;
                const size_t at = bins.triangle_count + bins.compact_count;
                bins.order[at] = static_cast<uint32_t>(records++) | (compact ? COMPACT_ENTRY : 0U) | flags;
            }
        }

        // Transforms `count` vertices to clip space, then projects and snaps those inside the near
        // plane and the guard band into the job's xy and depth from entry `to` on: positions from
        // index `from` on, or, with `gather`, positions[gather[i]] for i from `from` on.
        void transform(
            const FrontFrame &frame, const SetupJob &job, size_t from, const uint32_t *gather, size_t to, size_t count
        ) noexcept
        {
            using simd::f32v;
            using simd::i32v;
            f32v m[16];
            for (size_t i = 0; i < 16; ++i)
            {
                m[i] = f32v(job.clip_from_local[i]);
            }
            const f32v width(static_cast<float>(frame.width));
            const f32v height(static_cast<float>(frame.height));
            const f32v guard_x(frame.guard_x);
            const f32v guard_y(frame.guard_y);
            struct Lanes
            {
                i32v x; // OUTSIDE and the outcode for a vertex outside
                i32v y;
                f32v depth;
            };
            const auto place = [&](const f32v &x, const f32v &y, const f32v &z) SIMD_LAMBDA
            {
                // The order of to_clip, which the clipping path uses.
                const auto row = [&](size_t r) SIMD_LAMBDA
                { return ((m[r] * x) + (m[4 + r] * y)) + (m[8 + r] * z) + m[12 + r]; };
                const f32v cx = row(0);
                const f32v cy = row(1);
                const f32v cz = row(2);
                const f32v cw = row(3);
                // The projection of project() above.
                const f32v inv_w = f32v(1.0f) / cw;
                const f32v half = inv_w * 0.5f;
                Lanes out;
                out.x = snap(((cx * half) + 0.5f) * width);
                out.y = snap((0.5f - (cy * half)) * height);
                out.depth = cz * inv_w;
                // distance() to each of PLANES.
                const f32v edge_x = guard_x * cw;
                const f32v edge_y = guard_y * cw;
                const f32v inside[5] = { cw - cz, edge_x - cx, edge_x + cx, edge_y - cy, edge_y + cy };
                const simd::m32v outside = (inside[0] < 0.0f) | (inside[1] < 0.0f) | (inside[2] < 0.0f) |
                                           (inside[3] < 0.0f) | (inside[4] < 0.0f);
                if (simd::any(outside))
                {
                    i32v code(OUTSIDE);
                    for (size_t k = 0; k < PLANES.size(); ++k)
                    {
                        code = code | simd::select(inside[k] < 0.0f, i32v(PLANES[k]), i32v(0));
                    }
                    out.x = simd::select(outside, code, out.x);
                }
                return out;
            };

            size_t done = 0;
            if (gather == nullptr)
            {
                // load_rows4 reads one float past each position.
                for (; done + LANES <= count && from + done + LANES < job.vertex_count; done += LANES)
                {
                    const vec3 *p = job.positions + from + done;
                    f32v v[4];
                    simd::load_rows4([p](int l) SIMD_LAMBDA { return &p[l].x; }, v);
                    const Lanes out = place(v[0], v[1], v[2]);
                    const size_t at = to + done;
                    simd::store_interleaved2(job.xy + (2 * at), out.x, out.y);
                    simd::storeu(job.depth + at, out.depth);
                }
            }
            for (; done < count; done += LANES)
            {
                const size_t lanes = std::min<size_t>(LANES, count - done);
                alignas(LANE_ALIGN) std::array<float, LANES> px;
                alignas(LANE_ALIGN) std::array<float, LANES> py;
                alignas(LANE_ALIGN) std::array<float, LANES> pz;
                for (size_t l = 0; l < LANES; ++l)
                {
                    // Lanes past the end repeat the last vertex.
                    const size_t i = from + done + std::min(l, lanes - 1);
                    const vec3 &p = job.positions[gather != nullptr ? gather[i] : i];
                    px[l] = p.x;
                    py[l] = p.y;
                    pz[l] = p.z;
                }
                const Lanes out = place(simd::load(px.data()), simd::load(py.data()), simd::load(pz.data()));
                alignas(LANE_ALIGN) std::array<int32_t, size_t{ 2 } * LANES> xy;
                alignas(LANE_ALIGN) std::array<float, LANES> depth;
                simd::store_interleaved2(xy.data(), out.x, out.y);
                simd::store(depth.data(), out.depth);
                const size_t at = to + done;
                std::copy_n(xy.begin(), 2 * lanes, job.xy + (2 * at));
                std::copy_n(depth.begin(), lanes, job.depth + at);
            }
        }

        // Vertex counts up to which float lanes hold every index exactly.
        constexpr size_t EXACT_FLOAT_INDICES = size_t{ 1 } << 24U;

        // Folds the bounds of `count` indices into `lowest` and `highest`, 64 at a time. No 8-lane
        // value lives from one iteration to the next, since the SSE2 level keeps those in memory.
        // `load` reads LANES indices as lanes of `Element`.
        template <class Element, class Load>
        void
        fold_bounds(const uint32_t *corners, size_t count, size_t &lowest, size_t &highest, const Load &load) noexcept
        {
            size_t c = 0;
            for (; c + 64 <= count; c += 64)
            {
                auto low = load(corners + c);
                auto high = low;
                for (size_t k = LANES; k < 64; k += LANES)
                {
                    const auto index = load(corners + c + k);
                    low = simd::min(low, index);
                    high = simd::max(high, index);
                }
                alignas(LANE_ALIGN) std::array<Element, LANES> lows{};
                alignas(LANE_ALIGN) std::array<Element, LANES> highs{};
                simd::store(lows.data(), low);
                simd::store(highs.data(), high);
                lowest = std::min(lowest, static_cast<size_t>(*std::ranges::min_element(lows)));
                highest = std::max(highest, static_cast<size_t>(*std::ranges::max_element(highs)));
            }
            for (; c < count; ++c)
            {
                lowest = std::min<size_t>(lowest, corners[c]);
                highest = std::max<size_t>(highest, corners[c]);
            }
        }

        // The entries of the job's xy and depth that hold corners 0 to 2 of LANES triangles.
        using Corners = std::array<std::array<uint32_t, LANES>, 3>;

        // Lane l's triangle is triangle(l).
        template <class Triangle>
        SIMD_INLINE void find_corners(const SetupJob &job, const Triangle &triangle, Corners &at) noexcept
        {
            for (size_t l = 0; l < LANES; ++l)
            {
                const size_t t = triangle(l);
                if (job.per_corner)
                {
                    const auto first = static_cast<uint32_t>((t - job.corner_base) * 3);
                    at[0][l] = first;
                    at[1][l] = first + 1;
                    at[2][l] = first + 2;
                }
                else
                {
                    const uint32_t *index = job.indices + (t * 3);
                    constexpr uint32_t mask = RING_VERTICES - 1;
                    at[0][l] = index[0] & mask;
                    at[1][l] = index[1] & mask;
                    at[2][l] = index[2] & mask;
                }
            }
        }

        SIMD_INLINE void
        load_corners(const SetupJob &job, const Corners &at, simd::i32v (&x)[3], simd::i32v (&y)[3]) noexcept
        {
            for (size_t k = 0; k < 3; ++k)
            {
                const auto &corner = at[k];
                const simd::Pair<simd::i32v> xy =
                    simd::load_pairs([&job, &corner](int l) SIMD_LAMBDA
                                     { return job.xy + (size_t{ 2 } * corner[static_cast<size_t>(l)]); });
                x[k] = xy.first;
                y[k] = xy.second;
            }
        }
    } // namespace

    void transform_triangles(const FrontFrame &frame, SetupJob &job) noexcept
    {
        const uint32_t *corners = job.indices + (job.first * 3);
        const size_t count = (job.end - job.first) * 3;
        size_t lowest = std::numeric_limits<size_t>::max();
        size_t highest = 0;
        if (job.vertex_count <= EXACT_FLOAT_INDICES)
        {
            // Float lanes have a minimum and maximum on every level; SSE2 has no 32-bit integer one.
            fold_bounds<float>(
                corners, count, lowest, highest,
                [](const uint32_t *at) SIMD_LAMBDA { return simd::to_f32(simd::as_i32(simd::loadu(at))); }
            );
        }
        else
        {
            fold_bounds<uint32_t>(
                corners, count, lowest, highest, [](const uint32_t *at) SIMD_LAMBDA { return simd::loadu(at); }
            );
        }

        // Up to two runs of vertices into the ring, split where it wraps, or the corners.
        struct Run
        {
            size_t from = 0; // index into positions, or into corners with `gather`
            size_t to = 0;   // entry of xy and depth
            size_t count = 0;
        };
        std::array<Run, 2> runs{};
        size_t run_count = 1;
        job.corner_base = job.first;
        job.per_corner = highest - lowest >= RING_VERTICES;
        if (job.per_corner)
        {
            runs[0] = { .from = 0, .to = 0, .count = count };
            job.ring_first = 1;
            job.ring_last = 0;
        }
        else
        {
            // Fetch order (prep) numbers vertices by first use, so a block mostly reuses the
            // latest vertices of the one before it and adds the ones after them.
            size_t from = lowest;
            if (job.ring_first <= lowest && lowest <= job.ring_last + 1)
            {
                from = job.ring_last + 1;
                job.ring_last = std::max(job.ring_last, highest);
                if (job.ring_last >= RING_VERTICES)
                {
                    job.ring_first = std::max(job.ring_first, job.ring_last + 1 - RING_VERTICES);
                }
            }
            else
            {
                job.ring_first = lowest;
                job.ring_last = highest;
            }
            const size_t total = from <= highest ? highest + 1 - from : 0;
            const size_t slot = from & (RING_VERTICES - 1);
            const size_t before_wrap = std::min(total, RING_VERTICES - slot);
            runs[0] = { .from = from, .to = slot, .count = before_wrap };
            runs[1] = { .from = from + before_wrap, .to = 0, .count = total - before_wrap };
            run_count = 2;
        }
        const uint32_t *gather = job.per_corner ? corners : nullptr;
        for (size_t r = 0; r < run_count; ++r)
        {
            transform(frame, job, runs[r].from, gather, runs[r].to, runs[r].count);
        }
    }

    size_t setup_triangles(const FrontFrame &frame, const SetupJob &job, SetupBins &bins) noexcept
    {
        using simd::i32v;
        using simd::m32v;
        const i32v lanes = simd::lane_indices();
        const i32v last_x(static_cast<int32_t>(frame.width) - 1);
        const i32v last_y(static_cast<int32_t>(frame.height) - 1);
        const m32v flip = i32v(job.flip_winding ? 1 : 0) != 0;
        const m32v cull = i32v(job.cull_back ? 1 : 0) != 0;
        // Scenes of many small instances call this once per instance, and clearing the queue there
        // took a tenth of the time. Entries past the queued ones reach unused lanes only.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
        std::array<uint32_t, SETUP_BLOCK + LANES> queue;
        for (size_t block = job.first; block < job.end; block += SETUP_BLOCK)
        {
            const size_t block_count = std::min(job.end - block, SETUP_BLOCK);
            size_t queued = 0;
            for (size_t first = 0; first < block_count; first += LANES)
            {
                const size_t count = std::min<size_t>(LANES, block_count - first);
                // Lanes past the end repeat the last triangle and are dropped below.
                Corners at;
                find_corners(job, [&](size_t l) SIMD_LAMBDA { return block + first + std::min(l, count - 1); }, at);
                i32v vx[3];
                i32v vy[3];
                load_corners(job, at, vx, vy);

                const i32v low_x = min3(vx);
                const i32v high_x = max3(vx);
                const m32v any_out = low_x < OUTSIDE_BELOW;
                const i32v first_x = first_center(low_x);
                const i32v last_x_center = last_center(high_x);
                const i32v first_y = first_center(min3(vy));
                const i32v last_y_center = last_center(max3(vy));
                const m32v empty = (simd::max(first_x, 0) > simd::min(last_x_center, last_x)) |
                                   (simd::max(first_y, 0) > simd::min(last_y_center, last_y));

                const i32v x1 = vx[1] - vx[0];
                const i32v y1 = vy[1] - vy[0];
                const i32v x2 = vx[2] - vx[0];
                const i32v y2 = vy[2] - vy[0];
                const i32v extent =
                    simd::max(simd::max(simd::abs(x1), simd::abs(y1)), simd::max(simd::abs(x2), simd::abs(y2)));
                const m32v small = extent < SMALL_EXTENT;
                // Exact in small lanes only; emit() decides the others in double.
                const i32v area = (x1 * y2) - (y1 * x2);
                const m32v negative = area < 0;
                const m32v culled = cull & ~(negative ^ flip);
                const m32v rejected = ~any_out & (empty | (small & ((area == 0) | culled)));
                m32v live = (lanes < static_cast<int32_t>(count)) & ~rejected;
                // Most dense-mesh batches keep no lane.
                if (!simd::any(live))
                {
                    continue;
                }
                if (simd::any(any_out))
                {
                    // All three outside one plane.
                    const m32v beyond = (high_x < OUTSIDE_BELOW) & ((vx[0] & vx[1] & vx[2] & CLIP_ALL) != 0);
                    live = live & ~beyond;
                }

                // One pixel center in the unclamped bounds.
                const m32v single = ~any_out & small & (first_x == last_x_center) & (first_y == last_y_center);
                if (simd::any(single))
                {
                    // Whether the triangle covers it: the edge functions of edges_of at that center.
                    const i32v cx = (first_x << 8) + SUBPIXEL_HALF;
                    const i32v cy = (first_y << 8) + SUBPIXEL_HALF;
                    orient(vx, negative);
                    orient(vy, negative);
                    m32v covered = single;
                    for (size_t k = 0; k < 3; ++k)
                    {
                        const size_t to = (k + 1) % 3;
                        const i32v dx = vx[to] - vx[k];
                        const i32v dy = vy[to] - vy[k];
                        const m32v top_left = (dy < 0) | ((dy == 0) & (dx > 0));
                        // Within int32 in single lanes: every difference is below 2 pixels.
                        const i32v edge =
                            (dx * (cy - vy[k])) - (dy * (cx - vx[k])) - simd::select(top_left, i32v(0), i32v(1));
                        covered = covered & (edge >= 0);
                    }
                    live = live & ~(single & ~covered);
                }
                const i32v entry = (lanes + static_cast<int32_t>(first)) |
                                   simd::select(any_out, i32v(QUEUE_CLIP), i32v(0)) |
                                   simd::select(single, i32v(QUEUE_SINGLE), i32v(0));
                simd::store_compressed(queue.data() + queued, simd::as_u32(entry), live);
                queued += static_cast<size_t>(std::popcount(simd::bitmask(live)));
            }

            for (size_t q = 0; q < queued;)
            {
                const uint32_t *entries = queue.data() + q;
                const size_t primitive = block + (entries[0] & QUEUE_INDEX);
                if (bins.triangle_capacity - bins.triangle_count < LANES ||
                    bins.compact_capacity - bins.compact_count < LANES)
                {
                    return primitive;
                }
                Batch t;
                size_t count = 0;
                uint32_t single = 0;
                if ((entries[0] & QUEUE_CLIP) != 0)
                {
                    count = clip(frame, job, primitive, t);
                    ++q;
                }
                else
                {
                    // Up to the next triangle to clip.
                    const size_t most = std::min<size_t>(LANES, queued - q);
                    count = 1;
                    while (count < most && (entries[count] & QUEUE_CLIP) == 0)
                    {
                        ++count;
                    }
                    Corners at;
                    find_corners(
                        job, [&](size_t l) SIMD_LAMBDA
                        { return block + (entries[std::min(l, count - 1)] & QUEUE_INDEX); }, at
                    );
                    load_corners(job, at, t.x, t.y);
                    alignas(LANE_ALIGN) std::array<std::array<float, LANES>, 3> depth;
                    for (size_t k = 0; k < 3; ++k)
                    {
                        for (size_t l = 0; l < LANES; ++l)
                        {
                            depth[k][l] = job.depth[at[k][l]];
                        }
                        t.depth[k] = simd::load(depth[k].data());
                    }
                    const i32v entry = simd::as_i32(simd::loadu(entries));
                    single = simd::bitmask((entry & i32v(QUEUE_SINGLE)) != 0);
                    t.primitive = (entry & i32v(QUEUE_INDEX)) + static_cast<int32_t>(block);
                    q += count;
                }
                emit(frame, job, t, (1U << count) - 1U, single, bins);
            }
        }
        return job.end;
    }

    namespace
    {
        // The vertices element `e` of a job of `Kind` draws between, and 1 when it is drawn.
        struct LaneVertices
        {
            size_t from = 0;
            size_t to = 0;
            size_t drawn = 0;
        };

        template <ElementKind Kind> LaneVertices lane_vertices(const ElementJob &job, size_t e) noexcept
        {
            if constexpr (Kind == ElementKind::Lines)
            {
                return { .from = job.indices[2 * e], .to = job.indices[(2 * e) + 1], .drawn = 1 };
            }
            else if constexpr (Kind == ElementKind::Wire)
            {
                const size_t triangle = e / 3;
                const size_t corner = e % 3;
                const size_t next = corner == 2 ? 0 : corner + 1;
                return { .from = job.indices[e],
                         .to = job.indices[(3 * triangle) + next],
                         .drawn = (uint32_t{ job.edge_masks[triangle] } >> (corner + 3)) & 1U };
            }
            else
            {
                return { .from = e, .to = e, .drawn = 1 };
            }
        }

        // bin_elements for elements of `Kind`, CirclePoints standing for both point shapes. Kept
        // out of line for tools/check_vectorized.py.
        template <ElementKind Kind>
        RASTERMINAL_NOINLINE void bin_kind(const FrontFrame &frame, const ElementJob &job) noexcept
        {
            using simd::f32v;
            using simd::i32v;
            using simd::m32v;
            const std::array<float, 16> &m = job.clip_from_local;
            const f32v width(static_cast<float>(frame.width));
            const f32v height(static_cast<float>(frame.height));
            const f32v guard_x(frame.guard_x);
            const f32v guard_y(frame.guard_y);
            const uint32_t tiles_y = (frame.height + TILE_SIZE - 1) / TILE_SIZE;
            const auto columns = static_cast<float>(frame.tiles_x);
            const auto rows = static_cast<float>(tiles_y);
            const f32v infinity(std::numeric_limits<float>::infinity());
            const f32v tile(static_cast<float>(TILE_SIZE));
            uint32_t *counts = job.tile_counts + 1;
            for (size_t e = job.first; e < job.end;)
            {
                // Drawn elements only take lanes; every Wireframe corner first reaches nothing.
                alignas(LANE_ALIGN) std::array<std::array<float, LANES>, 6> ends{};
                std::array<size_t, LANES> at{};
                size_t lanes = 0;
                for (; lanes < LANES && e < job.end; ++e)
                {
                    const auto [from, to, drawn] = lane_vertices<Kind>(job, e);
                    if constexpr (Kind == ElementKind::Wire)
                    {
                        job.reached[e - job.first] = REACH_NONE;
                    }
                    const vec3 &a = job.positions[from];
                    ends[0][lanes] = a.x;
                    ends[1][lanes] = a.y;
                    ends[2][lanes] = a.z;
                    if constexpr (Kind != ElementKind::CirclePoints)
                    {
                        const vec3 &b = job.positions[to];
                        ends[3][lanes] = b.x;
                        ends[4][lanes] = b.y;
                        ends[5][lanes] = b.z;
                    }
                    at[lanes] = e - job.first;
                    lanes += drawn;
                }
                // to_clip's order.
                const auto clip = [&m](const f32v &x, const f32v &y, const f32v &z, size_t row) SIMD_LAMBDA
                { return ((f32v(m[row]) * x) + (f32v(m[4 + row]) * y)) + (f32v(m[8 + row]) * z) + m[12 + row]; };
                const auto inside = [&guard_x, &guard_y](const f32v &x, const f32v &y, const f32v &z, const f32v &w)
                                        SIMD_LAMBDA
                {
                    return (w - z >= 0.0f) & ((guard_x * w) - x >= 0.0f) & ((guard_x * w) + x >= 0.0f) &
                           ((guard_y * w) - y >= 0.0f) & ((guard_y * w) + y >= 0.0f);
                };
                const f32v ax = simd::load(ends[0].data());
                const f32v ay = simd::load(ends[1].data());
                const f32v az = simd::load(ends[2].data());
                const f32v cx = clip(ax, ay, az, 0);
                const f32v cy = clip(ax, ay, az, 1);
                const f32v cz = clip(ax, ay, az, 2);
                const f32v cw = clip(ax, ay, az, 3);
                const f32v inv_w = f32v(1.0f) / cw;
                const f32v x = ((cx * inv_w * 0.5f) + 0.5f) * width;
                const f32v y = (0.5f - (cy * inv_w * 0.5f)) * height;
                m32v sure = (simd::abs(x) < infinity) & (simd::abs(y) < infinity);
                f32v low_x = x;
                f32v high_x = x;
                f32v low_y = y;
                f32v high_y = y;
                if constexpr (Kind == ElementKind::CirclePoints)
                {
                    // Points at the depth range's ends are left to the caller, which allows for the
                    // tile passes' rounding.
                    const f32v depth = cz / cw;
                    sure = sure & (cw > 0.0f) & (depth >= 0.0f) & (depth <= 1.0f);
                }
                else
                {
                    const f32v bx = simd::load(ends[3].data());
                    const f32v by = simd::load(ends[4].data());
                    const f32v bz = simd::load(ends[5].data());
                    const f32v dx = clip(bx, by, bz, 0);
                    const f32v dy = clip(bx, by, bz, 1);
                    const f32v dz = clip(bx, by, bz, 2);
                    const f32v dw = clip(bx, by, bz, 3);
                    const f32v inv_dw = f32v(1.0f) / dw;
                    const f32v x2 = ((dx * inv_dw * 0.5f) + 0.5f) * width;
                    const f32v y2 = (0.5f - (dy * inv_dw * 0.5f)) * height;
                    // Ends inside every plane the caller clips to project unclipped.
                    sure = sure & inside(cx, cy, cz, cw) & inside(dx, dy, dz, dw) & (simd::abs(x2) < infinity) &
                           (simd::abs(y2) < infinity);
                    low_x = simd::min(x, x2);
                    high_x = simd::max(x, x2);
                    low_y = simd::min(y, y2);
                    high_y = simd::max(y, y2);
                }
                // tile_range in front_end.cpp: the tiles holding a pixel center in [low, high].
                const f32v from_x = simd::floor((low_x - job.reach - 0.5f) / tile);
                const f32v to_x = simd::floor((high_x + job.reach - 0.5f) / tile);
                const f32v from_y = simd::floor((low_y - job.reach - 0.5f) / tile);
                const f32v to_y = simd::floor((high_y + job.reach - 0.5f) / tile);
                const m32v hits = (to_x >= 0.0f) & (from_x < columns) & (from_x <= to_x) & (to_y >= 0.0f) &
                                  (from_y < rows) & (from_y <= to_y);
                const f32v first_x = simd::max(from_x, f32v(0.0f));
                const f32v first_y = simd::max(from_y, f32v(0.0f));
                const f32v wide = simd::min(to_x, f32v(columns - 1.0f)) - first_x;
                const f32v tall = simd::min(to_y, f32v(rows - 1.0f)) - first_y;
                // Without `hits` the clamped span can be negative, and first_x or first_y off the grid.
                const m32v square = hits & (wide <= 1.0f) & (tall <= 1.0f);
                // The other lanes may hold a tile outside the grid, an infinity or a NaN.
                const i32v tile_x = simd::trunc_to_i32(simd::select(square, first_x, f32v(0.0f)));
                const i32v tile_y = simd::trunc_to_i32(simd::select(square, first_y, f32v(0.0f)));
                const i32v code = ((tile_y * i32v(frame.tiles_x)) + tile_x) |
                                  simd::select(wide == 1.0f, i32v(REACH_WIDE), i32v(0)) |
                                  simd::select(tall == 1.0f, i32v(REACH_TALL), i32v(0));
                alignas(LANE_ALIGN) std::array<uint32_t, LANES> reached{};
                simd::store(
                    reached.data(),
                    simd::as_u32(simd::select(
                        sure & square, code, simd::select(sure & ~hits, i32v(REACH_NONE), i32v(REACH_OTHER))
                    ))
                );
                for (size_t l = 0; l < lanes; ++l)
                {
                    const uint32_t r = reached[l];
                    job.reached[at[l]] = r;
                    if (r >= REACH_OTHER)
                    {
                        continue;
                    }
                    const uint32_t right = (r / REACH_WIDE) & 1U;
                    const uint32_t below = r / REACH_TALL;
                    uint32_t *top = counts + (r & REACH_TILE);
                    uint32_t *under = top + (size_t{ below } * frame.tiles_x);
                    ++top[0];
                    top[right] += right;
                    under[0] += below;
                    under[right] += right & below;
                }
            }
        }
    } // namespace

    void bin_elements(const FrontFrame &frame, const ElementJob &job) noexcept
    {
        switch (job.kind)
        {
        case ElementKind::CirclePoints:
        case ElementKind::SpherePoints:
            bin_kind<ElementKind::CirclePoints>(frame, job);
            return;
        case ElementKind::Lines:
            bin_kind<ElementKind::Lines>(frame, job);
            return;
        case ElementKind::Wire:
            bin_kind<ElementKind::Wire>(frame, job);
            return;
        case ElementKind::Triangles:
            break;
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
