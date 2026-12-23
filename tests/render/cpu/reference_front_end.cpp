#include "tests/render/cpu/reference_front_end.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/front.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace render::cpu::reference
{
    namespace
    {
        // Pixels a triangle may reach past each side of the frame before clipping trims it. With
        // the 16384 render limit, snapped coordinates stay within (16384 + 8192) * 256 < 2^23.
        constexpr float GUARD_PIXELS = 8192.0f;
        // A clamp that holds snapped coordinates below 2^23 whatever the clip arithmetic rounds to.
        constexpr float SNAP_LIMIT_PIXELS = 32767.0f;
        constexpr size_t VERTEX_GRAIN = 16384;
        // Chunks hold at least this many triangles, and a frame has at most MAX_CHUNKS of them.
        // Both are constants of the scene, never of the thread count, so the bins are too.
        constexpr size_t MIN_CHUNK_TRIANGLES = 4096;
        constexpr size_t MAX_CHUNKS = 256;
        // Sutherland-Hodgman against five planes adds at most one vertex per plane.
        constexpr size_t MAX_CLIPPED = 3 + 5;

        // Outcode bits of the clip planes.
        constexpr uint32_t CLIP_NEAR = 1U << 0U; // reverse-Z: z <= w
        constexpr uint32_t CLIP_RIGHT = 1U << 1U;
        constexpr uint32_t CLIP_LEFT = 1U << 2U;
        constexpr uint32_t CLIP_TOP = 1U << 3U;
        constexpr uint32_t CLIP_BOTTOM = 1U << 4U;
        constexpr std::array<uint32_t, 5> PLANES = { CLIP_NEAR, CLIP_RIGHT, CLIP_LEFT, CLIP_TOP, CLIP_BOTTOM };

        // Positive inside the plane.
        float distance(uint32_t plane, const vec4 &v, float guard_x, float guard_y)
        {
            switch (plane)
            {
            case CLIP_NEAR:
                return v.w - v.z;
            case CLIP_RIGHT:
                return (guard_x * v.w) - v.x;
            case CLIP_LEFT:
                return (guard_x * v.w) + v.x;
            case CLIP_TOP:
                return (guard_y * v.w) - v.y;
            default:
                return (guard_y * v.w) + v.y;
            }
        }

        uint32_t outcode(const vec4 &v, float guard_x, float guard_y)
        {
            return std::accumulate(
                PLANES.begin(), PLANES.end(), 0U, [&](uint32_t code, uint32_t plane)
                { return code | (distance(plane, v, guard_x, guard_y) < 0.0f ? plane : 0U); }
            );
        }

        // From the inside vertex toward the outside one, so two triangles sharing the edge get
        // the same point.
        vec4 crossing(const vec4 &inside, float d_inside, const vec4 &outside, float d_outside)
        {
            const float t = d_inside / (d_inside - d_outside);
            return { inside.x + ((outside.x - inside.x) * t), inside.y + ((outside.y - inside.y) * t),
                     inside.z + ((outside.z - inside.z) * t), inside.w + ((outside.w - inside.w) * t) };
        }

        // mat4's products, spelled out.
        mat4 product(const mat4 &a, const mat4 &b)
        {
            mat4 result;
            for (size_t c = 0; c < 4; ++c)
            {
                for (size_t r = 0; r < 4; ++r)
                {
                    for (size_t k = 0; k < 4; ++k)
                    {
                        result.m[c][r] += a.m[k][r] * b.m[c][k];
                    }
                }
            }
            return result;
        }

        vec4 product(const mat4 &m, const vec4 &v)
        {
            return { (m.m[0][0] * v.x) + (m.m[1][0] * v.y) + (m.m[2][0] * v.z) + (m.m[3][0] * v.w),
                     (m.m[0][1] * v.x) + (m.m[1][1] * v.y) + (m.m[2][1] * v.z) + (m.m[3][1] * v.w),
                     (m.m[0][2] * v.x) + (m.m[1][2] * v.y) + (m.m[2][2] * v.z) + (m.m[3][2] * v.w),
                     (m.m[0][3] * v.x) + (m.m[1][3] * v.y) + (m.m[2][3] * v.z) + (m.m[3][3] * v.w) };
        }

        mat4 from_rows(const frame::InstanceTransform &t)
        {
            mat4 m = mat4::identity();
            for (size_t r = 0; r < 3; ++r)
            {
                const vec4 &row = t.rows.at(r);
                m.m[0][r] = row.x;
                m.m[1][r] = row.y;
                m.m[2][r] = row.z;
                m.m[3][r] = row.w;
            }
            return m;
        }

        int32_t snap(float pixels)
        {
            const float clamped = std::clamp(pixels, -SNAP_LIMIT_PIXELS, SNAP_LIMIT_PIXELS);
            // Ties to even, the default rounding mode.
            return static_cast<int32_t>(std::lrint(clamped * static_cast<float>(SUBPIXEL_ONE)));
        }

        // Division by SUBPIXEL_ONE rounding toward negative infinity.
        template <class T> T floor_div(T value)
        {
            return value >= 0 ? value / SUBPIXEL_ONE : -((-value + SUBPIXEL_ONE - 1) / SUBPIXEL_ONE);
        }

        // The first pixel whose center is at or right of `snapped`, and the last at or left of it.
        int32_t first_center(int32_t snapped)
        {
            return floor_div(snapped - SUBPIXEL_HALF + SUBPIXEL_ONE - 1);
        }
        int32_t last_center(int32_t snapped)
        {
            return floor_div(snapped - SUBPIXEL_HALF);
        }
    } // namespace

    void FrontEnd::run(
        const frame::FrameDesc &frame,
        const prep::PreparedScene *scene,
        uint32_t width,
        uint32_t height,
        platform::ThreadPool &pool
    )
    {
        m_width = width;
        m_height = height;
        m_tiles_x = (width + TILE_SIZE - 1) / TILE_SIZE;
        m_tiles_y = (height + TILE_SIZE - 1) / TILE_SIZE;
        m_bins.clear();
        collect(frame, scene);
        if (m_triangles == 0 || width == 0 || height == 0)
        {
            return;
        }
        m_guard_x = 1.0f + ((2.0f * GUARD_PIXELS) / static_cast<float>(width));
        m_guard_y = 1.0f + ((2.0f * GUARD_PIXELS) / static_cast<float>(height));
        transform(pool);

        const size_t per_chunk = std::max(MIN_CHUNK_TRIANGLES, (m_triangles + MAX_CHUNKS - 1) / MAX_CHUNKS);
        const size_t count = (m_triangles + per_chunk - 1) / per_chunk;
        if (m_chunks.size() < count)
        {
            m_chunks.resize(count);
        }
        pool.parallel_for(
            count, 1,
            [this, per_chunk](size_t first, size_t end, size_t /*slot*/)
            {
                for (size_t c = first; c < end; ++c)
                {
                    bin(m_chunks[c], c * per_chunk, std::min(m_triangles, (c + 1) * per_chunk));
                }
            }
        );
        m_bins.reserve(count);
        for (size_t c = 0; c < count; ++c)
        {
            const Chunk &chunk = m_chunks[c];
            m_bins.push_back({ chunk.triangles.data(), nullptr, chunk.tile_start.data(), chunk.entries.data() });
        }
    }

    void FrontEnd::collect(const frame::FrameDesc &frame, const prep::PreparedScene *scene)
    {
        m_jobs.clear();
        m_vertices = 0;
        m_triangles = 0;
        const mat4 clip_from_camera = product(frame.view.projection, frame.view.view);
        for (const frame::Draw &draw : frame.draws)
        {
            // Opaque triangle draws only: a test of masked draws passes them in as opaque and flags
            // the entries itself (cpu_masked.compact_records). Points and lines bin without records,
            // which test_cpu_points_lines.cpp checks against their coverage rules instead.
            if (draw.draw_class != frame::DrawClass::Opaque || draw.instance_count == 0)
            {
                continue;
            }
            if (draw.first_instance > frame.instances.size() ||
                draw.instance_count > frame.instances.size() - draw.first_instance)
            {
                throw std::invalid_argument("a draw's instances run past FrameDesc::instances");
            }
            if (scene == nullptr || draw.mesh >= scene->meshes.size())
            {
                throw std::out_of_range("a draw names a mesh the uploaded scene does not have");
            }
            const prep::PreparedMesh &mesh = scene->meshes[draw.mesh];
            if (draw.primitive >= mesh.primitives.size())
            {
                throw std::out_of_range("a draw names a primitive the uploaded scene does not have");
            }
            const prep::PreparedPrimitive &primitive = mesh.primitives[draw.primitive];
            const size_t triangles = primitive.indices.size() / 3;
            if (primitive.topology != scene::Topology::Triangles || triangles == 0 || primitive.positions.empty())
            {
                continue;
            }
            const vec3 *positions = primitive.positions.data();
            if (draw.deformed != scene::NONE)
            {
                if (draw.deformed >= frame.deformed.size() ||
                    frame.deformed[draw.deformed].positions.size() != primitive.positions.size())
                {
                    throw std::invalid_argument("a draw's deformed positions are not one per vertex");
                }
                positions = frame.deformed[draw.deformed].positions.data();
            }
            for (uint32_t i = 0; i < draw.instance_count; ++i)
            {
                const uint32_t instance = draw.first_instance + i;
                m_jobs.push_back({ .primitive = &primitive,
                                   .positions = positions,
                                   .clip_from_local = product(clip_from_camera, from_rows(frame.instances[instance])),
                                   .instance = instance,
                                   .cull_back = draw.cull_back,
                                   .flip_winding = draw.flip_winding,
                                   .first_vertex = m_vertices,
                                   .first_triangle = m_triangles });
                m_vertices += primitive.positions.size();
                m_triangles += triangles;
            }
        }
    }

    void FrontEnd::transform(platform::ThreadPool &pool)
    {
        m_clip.resize(m_vertices);
        pool.parallel_for(
            m_vertices, VERTEX_GRAIN,
            [this](size_t first, size_t end, size_t /*slot*/)
            {
                auto job = std::ranges::upper_bound(m_jobs, first, {}, &Job::first_vertex);
                job = std::prev(job);
                for (size_t v = first; v < end; ++v)
                {
                    while (v >= job->first_vertex + job->primitive->positions.size())
                    {
                        ++job;
                    }
                    const vec3 &p = job->positions[v - job->first_vertex];
                    m_clip[v] = product(job->clip_from_local, vec4{ p.x, p.y, p.z, 1.0f });
                }
            }
        );
    }

    void FrontEnd::bin(Chunk &chunk, size_t first, size_t end) const
    {
        chunk.triangles.clear();
        auto job = std::prev(std::ranges::upper_bound(m_jobs, first, {}, &Job::first_triangle));
        for (size_t g = first; g < end; ++g)
        {
            while (g >= job->first_triangle + (job->primitive->indices.size() / 3))
            {
                ++job;
            }
            const size_t t = g - job->first_triangle;
            const uint32_t *index = job->primitive->indices.data() + (t * 3);
            const vec4 *clip = m_clip.data() + job->first_vertex;
            setup(*job, static_cast<uint32_t>(t), clip[index[0]], clip[index[1]], clip[index[2]], chunk);
        }

        const size_t tiles = size_t{ m_tiles_x } * m_tiles_y;
        chunk.tile_start.assign(tiles + 1, 0);
        size_t total = 0;
        for (const PackedTriangle &s : chunk.triangles)
        {
            for (uint32_t ty = s.min_y / TILE_SIZE; ty <= s.max_y / TILE_SIZE; ++ty)
            {
                for (uint32_t tx = s.min_x / TILE_SIZE; tx <= s.max_x / TILE_SIZE; ++tx)
                {
                    ++chunk.tile_start[(size_t{ ty } * m_tiles_x) + tx + 1];
                }
            }
            total += size_t{ (s.max_x / TILE_SIZE) - (s.min_x / TILE_SIZE) + 1 } *
                     ((s.max_y / TILE_SIZE) - (s.min_y / TILE_SIZE) + 1);
        }
        if (total > std::numeric_limits<uint32_t>::max())
        {
            throw std::length_error("a front-end chunk has more bin entries than 32 bits index");
        }
        for (size_t t = 0; t < tiles; ++t)
        {
            chunk.tile_start[t + 1] += chunk.tile_start[t];
        }
        chunk.cursor.assign(chunk.tile_start.begin(), chunk.tile_start.end() - 1);
        chunk.entries.resize(total);
        for (size_t i = 0; i < chunk.triangles.size(); ++i)
        {
            const PackedTriangle &s = chunk.triangles[i];
            for (uint32_t ty = s.min_y / TILE_SIZE; ty <= s.max_y / TILE_SIZE; ++ty)
            {
                for (uint32_t tx = s.min_x / TILE_SIZE; tx <= s.max_x / TILE_SIZE; ++tx)
                {
                    chunk.entries[chunk.cursor[(size_t{ ty } * m_tiles_x) + tx]++] = static_cast<uint32_t>(i);
                }
            }
        }
    }

    // Clips against the near plane and the guard band in clip space, then places each triangle of
    // the clipped polygon's fan.
    void
    FrontEnd::setup(const Job &job, uint32_t primitive, const vec4 &a, const vec4 &b, const vec4 &c, Chunk &chunk) const
    {
        const uint32_t ca = outcode(a, m_guard_x, m_guard_y);
        const uint32_t cb = outcode(b, m_guard_x, m_guard_y);
        const uint32_t cc = outcode(c, m_guard_x, m_guard_y);
        if ((ca & cb & cc) != 0)
        {
            return;
        }
        const uint32_t crossed = ca | cb | cc;
        if (crossed == 0)
        {
            place(job, primitive, a, b, c, chunk);
            return;
        }
        std::array<vec4, MAX_CLIPPED> polygon = { a, b, c };
        std::array<vec4, MAX_CLIPPED> clipped{};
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
                const vec4 &p = polygon.at(i);
                const vec4 &q = polygon.at((i + 1) % count);
                const float dp = distance(plane, p, m_guard_x, m_guard_y);
                const float dq = distance(plane, q, m_guard_x, m_guard_y);
                if (dp >= 0.0f)
                {
                    clipped.at(out++) = p;
                }
                if ((dp >= 0.0f) != (dq >= 0.0f))
                {
                    clipped.at(out++) = dp >= 0.0f ? crossing(p, dp, q, dq) : crossing(q, dq, p, dp);
                }
            }
            std::swap(polygon, clipped);
            count = out;
            if (count < 3)
            {
                return;
            }
        }
        for (size_t i = 1; i + 1 < count; ++i)
        {
            place(job, primitive, polygon[0], polygon.at(i), polygon.at(i + 1), chunk);
        }
    }

    // Projects, snaps, culls and sets up one triangle inside the near plane and the guard band.
    void
    FrontEnd::place(const Job &job, uint32_t primitive, const vec4 &a, const vec4 &b, const vec4 &c, Chunk &chunk) const
    {
        const auto width = static_cast<float>(m_width);
        const auto height = static_cast<float>(m_height);
        std::array<int32_t, 3> x{};
        std::array<int32_t, 3> y{};
        std::array<float, 3> depth{};
        const std::array<const vec4 *, 3> corners = { &a, &b, &c };
        for (size_t i = 0; i < 3; ++i)
        {
            const vec4 &v = *corners.at(i);
            const float inv_w = 1.0f / v.w;
            // NDC has +y up and row 0 at the top.
            x.at(i) = snap(((v.x * inv_w * 0.5f) + 0.5f) * width);
            y.at(i) = snap((0.5f - (v.y * inv_w * 0.5f)) * height);
            depth.at(i) = v.z * inv_w;
        }
        // Twice the signed area in y-down pixels: negative when counterclockwise in y-up NDC, the
        // front face. Products of two coordinate differences below 2^24 need 64 bits.
        int64_t area = (int64_t{ x[1] - x[0] } * (y[2] - y[0])) - (int64_t{ y[1] - y[0] } * (x[2] - x[0]));
        if (area == 0)
        {
            return;
        }
        const bool front = (area < 0) != job.flip_winding;
        if (job.cull_back && !front)
        {
            return;
        }
        if (area < 0)
        {
            std::swap(x[1], x[2]);
            std::swap(y[1], y[2]);
            std::swap(depth[1], depth[2]);
            area = -area;
        }

        const auto [min_x, max_x] = std::minmax({ x[0], x[1], x[2] });
        const auto [min_y, max_y] = std::minmax({ y[0], y[1], y[2] });
        const int32_t left = std::max(first_center(min_x), 0);
        const int32_t right = std::min(last_center(max_x), static_cast<int32_t>(m_width) - 1);
        const int32_t top = std::max(first_center(min_y), 0);
        const int32_t bottom = std::min(last_center(max_y), static_cast<int32_t>(m_height) - 1);
        if (left > right || top > bottom)
        {
            return;
        }

        PackedTriangle s;
        for (size_t k = 0; k < 3; ++k)
        {
            s.x[k] = x.at(k);
            s.y[k] = y.at(k);
        }

        // The depth plane through the snapped vertices, solved in double.
        const double one = 1.0 / SUBPIXEL_ONE;
        const double x1 = (x[1] - x[0]) * one;
        const double y1 = (y[1] - y[0]) * one;
        const double x2 = (x[2] - x[0]) * one;
        const double y2 = (y[2] - y[0]) * one;
        const double d1 = static_cast<double>(depth[1]) - static_cast<double>(depth[0]);
        const double d2 = static_cast<double>(depth[2]) - static_cast<double>(depth[0]);
        const double area_pixels = static_cast<double>(area) * one * one;
        s.depth = depth[0];
        s.depth_dx = static_cast<float>(((d1 * y2) - (d2 * y1)) / area_pixels);
        s.depth_dy = static_cast<float>(((d2 * x1) - (d1 * x2)) / area_pixels);
        const auto plane = [&s](double px, double py)
        {
            return static_cast<double>(s.depth) + (static_cast<double>(s.depth_dx) * px) +
                   (static_cast<double>(s.depth_dy) * py);
        };
        const double highest = std::max({ plane(0.0, 0.0), plane(x1, y1), plane(x2, y2) });
        // The raster evaluates the plane at pixel centers in three float operations, and at block
        // corners up to a block past the vertices: 2^-20 of the largest term bounds both
        // roundings with room to spare.
        const double span_x = ((max_x - min_x) * one) + BLOCK_SIZE;
        const double span_y = ((max_y - min_y) * one) + BLOCK_SIZE;
        const double largest = std::abs(static_cast<double>(s.depth)) +
                               (std::abs(static_cast<double>(s.depth_dx)) * span_x) +
                               (std::abs(static_cast<double>(s.depth_dy)) * span_y);
        const double error = std::ldexp(largest, -20);
        s.depth_error = static_cast<float>(error);
        s.depth_max = static_cast<float>(highest + error);
        s.instance = job.instance;
        s.primitive = primitive;
        s.min_x = static_cast<uint16_t>(left);
        s.max_x = static_cast<uint16_t>(right);
        s.min_y = static_cast<uint16_t>(top);
        s.max_y = static_cast<uint16_t>(bottom);
        chunk.triangles.push_back(s);
    }

    void raster_tile(const TileJob &job)
    {
        std::fill_n(job.depth, TILE_PIXELS, 0.0f);
        std::fill_n(job.instance, TILE_PIXELS, NO_GEOMETRY);
        for (size_t c = 0; c < job.chunk_count; ++c)
        {
            const BinChunk &chunk = job.chunks[c];
            for (uint32_t e = chunk.tile_start[job.tile]; e < chunk.tile_start[job.tile + 1]; ++e)
            {
                const PackedTriangle &t = chunk.triangles[chunk.entries[e]];
                for (uint32_t i = 0; i < TILE_PIXELS; ++i)
                {
                    const uint32_t x = job.x + (i % TILE_SIZE);
                    const uint32_t y = job.y + (i / TILE_SIZE);
                    if (x < t.min_x || x > t.max_x || y < t.min_y || y > t.max_y)
                    {
                        continue;
                    }
                    const int64_t px = (int64_t{ x } * SUBPIXEL_ONE) + SUBPIXEL_HALF;
                    const int64_t py = (int64_t{ y } * SUBPIXEL_ONE) + SUBPIXEL_HALF;
                    bool inside = true;
                    for (size_t k = 0; k < 3; ++k)
                    {
                        const size_t to = (k + 1) % 3;
                        const int64_t dx = int64_t{ t.x[to] } - t.x[k];
                        const int64_t dy = int64_t{ t.y[to] } - t.y[k];
                        const int64_t edge = (dx * (py - t.y[k])) - (dy * (px - t.x[k]));
                        inside = inside && (edge > 0 || (edge == 0 && (dy < 0 || (dy == 0 && dx > 0))));
                    }
                    const auto from = [](int64_t center, int32_t origin)
                    { return static_cast<float>(center - origin) / static_cast<float>(SUBPIXEL_ONE); };
                    const float z = (t.depth + (t.depth_dx * from(px, t.x[0]))) + (t.depth_dy * from(py, t.y[0]));
                    if (inside && z > job.depth[i])
                    {
                        job.depth[i] = z;
                        job.instance[i] = t.instance;
                        job.primitive[i] = t.primitive;
                    }
                }
            }
        }
    }
} // namespace render::cpu::reference
