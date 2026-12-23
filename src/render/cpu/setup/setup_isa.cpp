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
#include "src/render/cpu/setup/setup_isa.h"
#include "src/render/cpu/simd/simd.h"

    namespace
    {
        using simd::LANE_ALIGN;
        using simd::LANES;

        // A clamp that holds snapped coordinates below 2^23 whatever the clip arithmetic rounds
        // to. Inside the guard band (front_end.cpp) they stay within (16384 + 8192) * 256 anyway.
        constexpr float SNAP_LIMIT_PIXELS = 32767.0f;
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

        // Triangles per wide reject pass of setup_triangles.
        constexpr size_t SETUP_BLOCK = 512;
        // How setup_triangles emits a kept triangle: bit 0 a compact record, bit 1 clipping.
        constexpr uint8_t KIND_COMPACT = 1;
        constexpr uint8_t KIND_CLIP = 2;

        // Whether a pixel of tile (tx, ty) within the triangle's bounds can pass all three edges.
        // front_end.cpp's scatter has the same test, since the count and the scatter must agree
        // on every tile.
        bool reaches_tile(const TriangleSetup &s, uint32_t tx, uint32_t ty) noexcept
        {
            const int64_t left = std::max(tx * TILE_SIZE, s.min_x);
            const int64_t right = std::min((tx * TILE_SIZE) + TILE_SIZE - 1, s.max_x);
            const int64_t top = std::max(ty * TILE_SIZE, s.min_y);
            const int64_t bottom = std::min((ty * TILE_SIZE) + TILE_SIZE - 1, s.max_y);
            for (size_t k = 0; k < 3; ++k)
            {
                const int64_t a = s.edge_a[k];
                const int64_t b = s.edge_b[k];
                if (s.edge_c[k] + std::max(a * left, a * right) + std::max(b * top, b * bottom) < 0)
                {
                    return false;
                }
            }
            return true;
        }

        // Counts a triangle into every tile of its bounds that it reaches.
        RASTERMINAL_NOINLINE void
        count_reached_tiles(const TriangleSetup &s, uint32_t *counts, uint32_t tiles_x) noexcept
        {
            for (uint32_t ty = s.min_y / TILE_SIZE; ty <= s.max_y / TILE_SIZE; ++ty)
            {
                for (uint32_t tx = s.min_x / TILE_SIZE; tx <= s.max_x / TILE_SIZE; ++tx)
                {
                    if (reaches_tile(s, tx, ty))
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

        // The scalar twin of the wide transform in transform_vertices.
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

        // Pixels to 1/256 pixel, rounding half away from zero. A NaN clamps to the upper limit, as
        // in the wide snap.
        int32_t snap(float pixels) noexcept
        {
            float v = pixels < SNAP_LIMIT_PIXELS ? pixels : SNAP_LIMIT_PIXELS;
            v = v > -SNAP_LIMIT_PIXELS ? v : -SNAP_LIMIT_PIXELS;
            v *= static_cast<float>(SUBPIXEL_ONE);
            const auto whole = static_cast<int32_t>(v);
            // Exact: |v| < 2^23, so v and its integer part share an exponent range.
            const float rest = v - static_cast<float>(whole);
            return whole + (rest >= 0.5f ? 1 : 0) - (rest <= -0.5f ? 1 : 0);
        }

        simd::i32v snap(const simd::f32v &pixels) noexcept
        {
            const simd::f32v v =
                simd::max(simd::min(pixels, SNAP_LIMIT_PIXELS), -SNAP_LIMIT_PIXELS) * static_cast<float>(SUBPIXEL_ONE);
            const simd::i32v whole = simd::trunc_to_i32(v);
            const simd::f32v rest = v - simd::to_f32(whole);
            return whole + simd::select(rest >= 0.5f, simd::i32v(1), simd::i32v(0)) -
                   simd::select(rest <= -0.5f, simd::i32v(1), simd::i32v(0));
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
            // NDC has +y up and row 0 at the top.
            return { snap(((v.x * inv_w * 0.5f) + 0.5f) * static_cast<float>(f.width)),
                     snap((0.5f - (v.y * inv_w * 0.5f)) * static_cast<float>(f.height)), v.z * inv_w };
        }

        // Division by SUBPIXEL_ONE rounding toward negative infinity: C++20 shifts signed values
        // arithmetically.
        static_assert(SUBPIXEL_ONE == 256);
        template <class T> T floor_div(T value) noexcept
        {
            return value >> 8; // NOLINT(hicpp-signed-bitwise)
        }

        // The first pixel whose center is at or right of `snapped`, and the last at or left of it.
        int32_t first_center(int32_t snapped) noexcept
        {
            return floor_div(snapped - SUBPIXEL_HALF + SUBPIXEL_ONE - 1);
        }
        int32_t last_center(int32_t snapped) noexcept
        {
            return floor_div(snapped - SUBPIXEL_HALF);
        }
        // The same on vectors: arithmetic shifts are floor divisions by 256.
        simd::i32v first_center(const simd::i32v &snapped) noexcept
        {
            return (snapped + simd::i32v(SUBPIXEL_ONE - 1 - SUBPIXEL_HALF)) >> 8;
        }
        simd::i32v last_center(const simd::i32v &snapped) noexcept
        {
            return (snapped - simd::i32v(SUBPIXEL_HALF)) >> 8;
        }

        // One triangle in render pixels, oriented so that its edge functions are positive inside.
        struct Oriented
        {
            std::array<int32_t, 3> x{};
            std::array<int32_t, 3> y{};
            std::array<float, 3> depth{};
            int64_t area = 0; // twice the area in (1/256 pixel)^2, positive
        };

        // Twice the signed area in y-down pixels: negative when counterclockwise in y-up NDC, the
        // front face. Products of two coordinate differences below 2^24 need 64 bits.
        int64_t signed_area(const std::array<int32_t, 3> &x, const std::array<int32_t, 3> &y) noexcept
        {
            return (int64_t{ x[1] - x[0] } * (y[2] - y[0])) - (int64_t{ y[1] - y[0] } * (x[2] - x[0]));
        }

        // Swaps vertices 1 and 2 of a clockwise triangle; vertex 0 stays the depth origin.
        Oriented orient(Oriented t) noexcept
        {
            if (t.area < 0)
            {
                std::swap(t.x[1], t.x[2]);
                std::swap(t.y[1], t.y[2]);
                std::swap(t.depth[1], t.depth[2]);
                t.area = -t.area;
            }
            return t;
        }

        // The depth plane through the snapped vertices, solved in double, and the vertices
        // relative to vertex 0 in pixels.
        struct Plane
        {
            float depth = 0.0f;
            float dx = 0.0f;
            float dy = 0.0f;
            double x1 = 0.0;
            double y1 = 0.0;
            double x2 = 0.0;
            double y2 = 0.0;
        };

        Plane plane_of(const Oriented &t) noexcept
        {
            const double one = 1.0 / SUBPIXEL_ONE;
            Plane p;
            p.x1 = (t.x[1] - t.x[0]) * one;
            p.y1 = (t.y[1] - t.y[0]) * one;
            p.x2 = (t.x[2] - t.x[0]) * one;
            p.y2 = (t.y[2] - t.y[0]) * one;
            const double d1 = static_cast<double>(t.depth[1]) - static_cast<double>(t.depth[0]);
            const double d2 = static_cast<double>(t.depth[2]) - static_cast<double>(t.depth[0]);
            const double area_pixels = static_cast<double>(t.area) * one * one;
            p.depth = t.depth[0];
            p.dx = static_cast<float>(((d1 * p.y2) - (d2 * p.y1)) / area_pixels);
            p.dy = static_cast<float>(((d2 * p.x1) - (d1 * p.x2)) / area_pixels);
            return p;
        }

        // The pixel center's offset from the depth origin along one axis, in pixels, as
        // raster_isa.cpp computes it. Both terms stay below 2^24, so the float is exact.
        float from_origin(int32_t pixel, int32_t origin) noexcept
        {
            return static_cast<float>((pixel * SUBPIXEL_ONE) + SUBPIXEL_HALF - origin) *
                   (1.0f / static_cast<float>(SUBPIXEL_ONE));
        }

        class Emitter
        {
          public:
            Emitter(const FrontFrame &frame, const SetupJob &job, SetupBins &bins) noexcept
                : m_frame(&frame), m_job(&job), m_bins(&bins)
            {
            }

            // Culls, bounds and sets up one triangle inside the near plane and the guard band.
            void place(uint32_t primitive, const std::array<Snapped, 3> &v) const noexcept
            {
                Oriented t;
                for (size_t i = 0; i < 3; ++i)
                {
                    t.x[i] = v[i].x;
                    t.y[i] = v[i].y;
                    t.depth[i] = v[i].depth;
                }
                t.area = signed_area(t.x, t.y);
                if (t.area == 0)
                {
                    return;
                }
                const bool front = (t.area < 0) != m_job->flip_winding;
                if (m_job->cull_back && !front)
                {
                    return;
                }
                t = orient(t);

                const auto [min_x, max_x] = std::minmax({ t.x[0], t.x[1], t.x[2] });
                const auto [min_y, max_y] = std::minmax({ t.y[0], t.y[1], t.y[2] });
                const int32_t left = std::max(first_center(min_x), 0);
                const int32_t right = std::min(last_center(max_x), static_cast<int32_t>(m_frame->width) - 1);
                const int32_t top = std::max(first_center(min_y), 0);
                const int32_t bottom = std::min(last_center(max_y), static_cast<int32_t>(m_frame->height) - 1);
                if (left > right || top > bottom)
                {
                    return;
                }

                TriangleSetup s;
                for (size_t k = 0; k < 3; ++k)
                {
                    const size_t from = k;
                    const size_t to = (k + 1) % 3;
                    const int32_t dx = t.x[to] - t.x[from];
                    const int32_t dy = t.y[to] - t.y[from];
                    // E(p) = dx * (p.y - from.y) - dy * (p.x - from.x), positive inside. Top edges
                    // run right along a row and left edges run up; pixel centers exactly on any
                    // other edge are outside, which the -1 makes so.
                    const bool top_left = dy < 0 || (dy == 0 && dx > 0);
                    const int64_t edge_a = -int64_t{ dy };
                    const int64_t edge_b = dx;
                    const int64_t at_origin = -(edge_a * t.x[from]) - (edge_b * t.y[from]);
                    const int64_t at_first_center =
                        at_origin + ((edge_a + edge_b) * SUBPIXEL_HALF) - (top_left ? 0 : 1);
                    s.edge_a[k] = static_cast<int32_t>(edge_a);
                    s.edge_b[k] = static_cast<int32_t>(edge_b);
                    // Pixel steps are multiples of 256 in the edge function, so floor division
                    // keeps its sign at every pixel center.
                    s.edge_c[k] = floor_div(at_first_center);
                }

                const Plane p = plane_of(t);
                s.depth = p.depth;
                s.depth_dx = p.dx;
                s.depth_dy = p.dy;
                const auto plane = [&s](double px, double py)
                {
                    return static_cast<double>(s.depth) + (static_cast<double>(s.depth_dx) * px) +
                           (static_cast<double>(s.depth_dy) * py);
                };
                const double highest = std::max({ plane(0.0, 0.0), plane(p.x1, p.y1), plane(p.x2, p.y2) });
                // The raster evaluates the plane at pixel centers in three float operations, and
                // at block corners up to a block past the vertices: 2^-20 of the largest term
                // bounds both roundings with room to spare.
                const double one = 1.0 / SUBPIXEL_ONE;
                const double span_x = ((max_x - min_x) * one) + BLOCK_SIZE;
                const double span_y = ((max_y - min_y) * one) + BLOCK_SIZE;
                const double largest = std::abs(static_cast<double>(s.depth)) +
                                       (std::abs(static_cast<double>(s.depth_dx)) * span_x) +
                                       (std::abs(static_cast<double>(s.depth_dy)) * span_y);
                // Exact scaling, as std::ldexp(largest, -20) without a library call.
                const double error = largest * 0x1p-20;
                s.depth_error = static_cast<float>(error);
                s.depth_max = static_cast<float>(highest + error);
                s.origin_x = t.x[0];
                s.origin_y = t.y[0];
                s.instance = m_job->instance;
                s.primitive = primitive | m_job->primitive_bits;
                s.min_x = static_cast<uint32_t>(left);
                s.max_x = static_cast<uint32_t>(right);
                s.min_y = static_cast<uint32_t>(top);
                s.max_y = static_cast<uint32_t>(bottom);

                const uint32_t first_tx = s.min_x / TILE_SIZE;
                const uint32_t first_ty = s.min_y / TILE_SIZE;
                const uint32_t last_tx = s.max_x / TILE_SIZE;
                const uint32_t last_ty = s.max_y / TILE_SIZE;
                uint32_t *counts = m_bins->tile_counts + 1;
                if (last_tx - first_tx <= 1 && last_ty - first_ty <= 1)
                {
                    // Whether a small triangle crosses a tile edge is close to random, so up to
                    // four tiles are counted without branching: the ones it misses add zero.
                    const uint32_t wide = last_tx - first_tx;
                    const uint32_t tall = last_ty - first_ty;
                    uint32_t *top_row = counts + (size_t{ first_ty } * m_frame->tiles_x);
                    uint32_t *bottom_row = counts + (size_t{ last_ty } * m_frame->tiles_x);
                    ++top_row[first_tx];
                    top_row[last_tx] += wide;
                    bottom_row[first_tx] += tall;
                    bottom_row[last_tx] += wide & tall;
                }
                else
                {
                    count_reached_tiles(s, counts, m_frame->tiles_x);
                }
                const size_t index = m_bins->triangle_count++;
                m_bins->triangles[index] = s;
                m_bins->order[index + m_bins->compact_count] = static_cast<uint32_t>(index) | flags();
            }

            // A front-facing or unculled triangle of nonzero area whose bounds hold the one pixel
            // center (px, py), which it covers.
            void compact(uint32_t primitive, const std::array<Snapped, 3> &v, int32_t px, int32_t py) const noexcept
            {
                Oriented t;
                for (size_t i = 0; i < 3; ++i)
                {
                    t.x[i] = v[i].x;
                    t.y[i] = v[i].y;
                    t.depth[i] = v[i].depth;
                }
                t.area = signed_area(t.x, t.y);
                const Plane p = orient_plane(t);
                CompactRecord c;
                c.x = static_cast<uint16_t>(px);
                c.y = static_cast<uint16_t>(py);
                // The three float operations of raster_isa.cpp's wide depth, in its order.
                c.depth = (p.depth + (p.dx * from_origin(px, v[0].x))) + (p.dy * from_origin(py, v[0].y));
                c.instance = m_job->instance;
                c.primitive = primitive | m_job->primitive_bits;
                const size_t tile = (size_t{ static_cast<uint32_t>(py) / TILE_SIZE } * m_frame->tiles_x) +
                                    (static_cast<uint32_t>(px) / TILE_SIZE);
                ++m_bins->tile_counts[tile + 1];
                const size_t index = m_bins->compact_count++;
                m_bins->compact[index] = c;
                m_bins->order[index + m_bins->triangle_count] = static_cast<uint32_t>(index) | COMPACT_ENTRY | flags();
            }

            // Clips against the near plane and the guard band in clip space, then places each
            // triangle of the clipped polygon's fan.
            void clip(uint32_t primitive) const noexcept
            {
                const uint32_t *index = m_job->indices + (size_t{ primitive } * 3);
                std::array<Clip, MAX_CLIPPED> polygon = { to_clip(m_job->clip_from_local, m_job->positions[index[0]]),
                                                          to_clip(m_job->clip_from_local, m_job->positions[index[1]]),
                                                          to_clip(m_job->clip_from_local, m_job->positions[index[2]]) };
                const uint32_t crossed =
                    outcode(polygon[0], *m_frame) | outcode(polygon[1], *m_frame) | outcode(polygon[2], *m_frame);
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
                        const float dp = distance(plane, p, *m_frame);
                        const float dq = distance(plane, q, *m_frame);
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
                        return;
                    }
                }
                const Snapped first = project(polygon[0], *m_frame);
                for (size_t i = 1; i + 1 < count; ++i)
                {
                    place(primitive, { first, project(polygon[i], *m_frame), project(polygon[i + 1], *m_frame) });
                }
            }

          private:
            static Plane orient_plane(const Oriented &t) noexcept { return plane_of(orient(t)); }

            // The flag bits of the job's bin entries.
            [[nodiscard]] uint32_t flags() const noexcept { return m_job->masked ? MASKED_ENTRY : 0U; }

            const FrontFrame *m_frame;
            const SetupJob *m_job;
            SetupBins *m_bins;
        };

        // Transforms `count` vertices to clip space, then projects and snaps those inside the near
        // plane and the guard band into the job's x, y and depth from entry `to` on: positions
        // from index `from` on, or, with `gather`, positions[gather[i]] for i from `from` on.
        void transform(
            const FrontFrame &frame, const SetupJob &job, size_t from, const uint32_t *gather, size_t to, size_t count
        ) noexcept
        {
            const std::array<float, 16> &m = job.clip_from_local;
            const simd::f32v width(static_cast<float>(frame.width));
            const simd::f32v height(static_cast<float>(frame.height));
            const simd::f32v guard_x(frame.guard_x);
            const simd::f32v guard_y(frame.guard_y);
            for (size_t first = 0; first < count; first += LANES)
            {
                const size_t lanes = std::min<size_t>(LANES, count - first);
                alignas(LANE_ALIGN) std::array<float, LANES> px{};
                alignas(LANE_ALIGN) std::array<float, LANES> py{};
                alignas(LANE_ALIGN) std::array<float, LANES> pz{};
                for (size_t l = 0; l < LANES; ++l)
                {
                    // Lanes past the end repeat the last vertex.
                    const size_t i = from + first + std::min(l, lanes - 1);
                    const vec3 &p = job.positions[gather != nullptr ? gather[i] : i];
                    px[l] = p.x;
                    py[l] = p.y;
                    pz[l] = p.z;
                }
                const simd::f32v x = simd::load(px.data());
                const simd::f32v y = simd::load(py.data());
                const simd::f32v z = simd::load(pz.data());
                // The order of to_clip, which the clipping path uses.
                const simd::f32v cx =
                    ((simd::f32v(m[0]) * x) + (simd::f32v(m[4]) * y)) + (simd::f32v(m[8]) * z) + m[12];
                const simd::f32v cy =
                    ((simd::f32v(m[1]) * x) + (simd::f32v(m[5]) * y)) + (simd::f32v(m[9]) * z) + m[13];
                const simd::f32v cz =
                    ((simd::f32v(m[2]) * x) + (simd::f32v(m[6]) * y)) + (simd::f32v(m[10]) * z) + m[14];
                const simd::f32v cw =
                    ((simd::f32v(m[3]) * x) + (simd::f32v(m[7]) * y)) + (simd::f32v(m[11]) * z) + m[15];

                // The outcode of outcode() above.
                const simd::i32v code =
                    simd::select(cw - cz < 0.0f, simd::i32v(CLIP_NEAR), simd::i32v(0)) |
                    simd::select((guard_x * cw) - cx < 0.0f, simd::i32v(CLIP_RIGHT), simd::i32v(0)) |
                    simd::select((guard_x * cw) + cx < 0.0f, simd::i32v(CLIP_LEFT), simd::i32v(0)) |
                    simd::select((guard_y * cw) - cy < 0.0f, simd::i32v(CLIP_TOP), simd::i32v(0)) |
                    simd::select((guard_y * cw) + cy < 0.0f, simd::i32v(CLIP_BOTTOM), simd::i32v(0));
                // The projection of project() above.
                const simd::f32v inv_w = simd::f32v(1.0f) / cw;
                const simd::i32v sx = snap(((cx * inv_w * 0.5f) + 0.5f) * width);
                const simd::i32v sy = snap((0.5f - (cy * inv_w * 0.5f)) * height);
                const simd::f32v depth = cz * inv_w;
                const simd::i32v marked = simd::select(code != 0, code | OUTSIDE, sx);

                const size_t at = to + first;
                if (lanes == LANES)
                {
                    simd::storeu(job.x + at, marked);
                    simd::storeu(job.y + at, sy);
                    simd::storeu(job.depth + at, depth);
                    continue;
                }
                alignas(LANE_ALIGN) std::array<int32_t, LANES> ox{};
                alignas(LANE_ALIGN) std::array<int32_t, LANES> oy{};
                alignas(LANE_ALIGN) std::array<float, LANES> od{};
                simd::store(ox.data(), marked);
                simd::store(oy.data(), sy);
                simd::store(od.data(), depth);
                std::copy_n(ox.begin(), lanes, job.x + at);
                std::copy_n(oy.begin(), lanes, job.y + at);
                std::copy_n(od.begin(), lanes, job.depth + at);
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

        // Where setup_triangles finds corner k of triangle t in the job's x, y and depth.
        size_t vertex_of(const SetupJob &job, size_t t, size_t k) noexcept
        {
            return job.per_corner ? ((t - job.corner_base) * 3) + k : job.indices[(t * 3) + k] & (RING_VERTICES - 1);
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
            size_t to = 0;   // entry of x, y and depth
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
        const Emitter emit(frame, job, bins);
        const simd::i32v lanes = simd::lane_indices();
        const simd::i32v last_x(static_cast<int32_t>(frame.width) - 1);
        const simd::i32v last_y(static_cast<int32_t>(frame.height) - 1);
        const simd::m32v flip = simd::i32v(job.flip_winding ? 1 : 0) != 0;
        const simd::m32v cull = simd::i32v(job.cull_back ? 1 : 0) != 0;
        // The wide pass rejects a block's triangles and queues the rest in order, which the
        // scalar pass then emits. Scenes of many small instances call this once per instance, and
        // clearing the queue there took a tenth of the time; every entry is written before it is
        // read.
        // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
        std::array<uint32_t, SETUP_BLOCK> queue;
        std::array<uint8_t, SETUP_BLOCK> kind;
        // NOLINTEND(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
        for (size_t block = job.first; block < job.end; block += SETUP_BLOCK)
        {
            const size_t block_end = std::min(job.end, block + SETUP_BLOCK);
            size_t queued = 0;
            for (size_t first = block; first < block_end; first += LANES)
            {
                const size_t count = std::min<size_t>(LANES, block_end - first);
                // Lanes past the end repeat the last triangle and are dropped below.
                alignas(LANE_ALIGN) std::array<std::array<int32_t, LANES>, 3> gx{};
                alignas(LANE_ALIGN) std::array<std::array<int32_t, LANES>, 3> gy{};
                for (size_t l = 0; l < LANES; ++l)
                {
                    const size_t t = first + std::min(l, count - 1);
                    for (size_t k = 0; k < 3; ++k)
                    {
                        const size_t v = vertex_of(job, t, k);
                        gx[k][l] = job.x[v];
                        gy[k][l] = job.y[v];
                    }
                }
                std::array<simd::i32v, 3> vx;
                std::array<simd::i32v, 3> vy;
                for (size_t k = 0; k < 3; ++k)
                {
                    vx[k] = simd::load(gx[k].data());
                    vy[k] = simd::load(gy[k].data());
                }

                const simd::m32v valid = lanes < simd::i32v(static_cast<int32_t>(count));
                const simd::m32v out0 = vx[0] < OUTSIDE_BELOW;
                const simd::m32v out1 = vx[1] < OUTSIDE_BELOW;
                const simd::m32v out2 = vx[2] < OUTSIDE_BELOW;
                const simd::m32v any_out = out0 | out1 | out2;
                // All three outside one plane.
                const simd::m32v beyond = out0 & out1 & out2 & ((vx[0] & vx[1] & vx[2] & CLIP_ALL) != 0);

                const simd::i32v first_x = first_center(simd::min(simd::min(vx[0], vx[1]), vx[2]));
                const simd::i32v last_x_center = last_center(simd::max(simd::max(vx[0], vx[1]), vx[2]));
                const simd::i32v first_y = first_center(simd::min(simd::min(vy[0], vy[1]), vy[2]));
                const simd::i32v last_y_center = last_center(simd::max(simd::max(vy[0], vy[1]), vy[2]));
                const simd::m32v empty = (simd::max(first_x, 0) > simd::min(last_x_center, last_x)) |
                                         (simd::max(first_y, 0) > simd::min(last_y_center, last_y));

                const simd::i32v x1 = vx[1] - vx[0];
                const simd::i32v y1 = vy[1] - vy[0];
                const simd::i32v x2 = vx[2] - vx[0];
                const simd::i32v y2 = vy[2] - vy[0];
                const simd::i32v extent =
                    simd::max(simd::max(simd::abs(x1), simd::abs(y1)), simd::max(simd::abs(x2), simd::abs(y2)));
                const simd::m32v small = extent < SMALL_EXTENT;
                // Exact in small lanes only; place() decides the others in 64 bits.
                const simd::i32v area = (x1 * y2) - (y1 * x2);
                const simd::m32v negative = area < 0;
                const simd::m32v culled = cull & ~(negative ^ flip);
                const simd::m32v rejected = beyond | (~any_out & (empty | (small & ((area == 0) | culled))));

                // One pixel center in the unclamped bounds, then whether the triangle covers it:
                // the edge functions of place() at that center, oriented as place() orients them.
                const simd::m32v single = ~any_out & small & (first_x == last_x_center) & (first_y == last_y_center);
                const simd::i32v cx = (first_x << 8) + SUBPIXEL_HALF;
                const simd::i32v cy = (first_y << 8) + SUBPIXEL_HALF;
                const std::array<simd::i32v, 3> ox = { vx[0], simd::select(negative, vx[2], vx[1]),
                                                       simd::select(negative, vx[1], vx[2]) };
                const std::array<simd::i32v, 3> oy = { vy[0], simd::select(negative, vy[2], vy[1]),
                                                       simd::select(negative, vy[1], vy[2]) };
                simd::m32v covered = single;
                for (size_t k = 0; k < 3; ++k)
                {
                    const size_t to = (k + 1) % 3;
                    const simd::i32v dx = ox[to] - ox[k];
                    const simd::i32v dy = oy[to] - oy[k];
                    const simd::m32v top_left = (dy < 0) | ((dy == 0) & (dx > 0));
                    // Within int32 in single lanes: every difference is below 2 pixels.
                    const simd::i32v edge = (dx * (cy - oy[k])) - (dy * (cx - ox[k])) -
                                            simd::select(top_left, simd::i32v(0), simd::i32v(1));
                    covered = covered & (edge >= 0);
                }

                const uint32_t live = simd::bitmask(valid & ~rejected & ~(single & ~covered));
                const uint32_t clip_lanes = simd::bitmask(any_out);
                const uint32_t compact_lanes = simd::bitmask(single);
                // Most dense-mesh batches keep no lane.
                for (uint32_t rest = live; rest != 0; rest &= rest - 1)
                {
                    const auto l = static_cast<uint32_t>(std::countr_zero(rest));
                    queue[queued] = static_cast<uint32_t>(first + l);
                    kind[queued] = static_cast<uint8_t>(((compact_lanes >> l) & 1U) | (((clip_lanes >> l) & 1U) << 1U));
                    ++queued;
                }
            }

            for (size_t q = 0; q < queued; ++q)
            {
                const uint32_t primitive = queue[q];
                if (bins.triangle_capacity - bins.triangle_count < MAX_FAN ||
                    bins.compact_capacity == bins.compact_count)
                {
                    return primitive;
                }
                if (kind[q] == KIND_CLIP)
                {
                    emit.clip(primitive);
                    continue;
                }
                std::array<Snapped, 3> v;
                for (size_t k = 0; k < 3; ++k)
                {
                    const size_t at = vertex_of(job, primitive, k);
                    v[k] = { job.x[at], job.y[at], job.depth[at] };
                }
                if (kind[q] == KIND_COMPACT)
                {
                    emit.compact(
                        primitive, v, first_center(std::min({ v[0].x, v[1].x, v[2].x })),
                        first_center(std::min({ v[0].y, v[1].y, v[2].y }))
                    );
                }
                else
                {
                    emit.place(primitive, v);
                }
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
