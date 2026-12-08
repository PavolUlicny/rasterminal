#include "src/render/cpu/front_end.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

// The clip matrices must come out bit for bit the same in every build, since the kernels snap from
// them (CMakeLists.txt compiles this file without fast math or contraction for GCC and Clang).
#ifdef _MSC_VER
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace render::cpu
{
    namespace
    {
        // Pixels a triangle may reach past each side of the frame before clipping trims it. With
        // the 16384 render limit, snapped coordinates stay within (16384 + 8192) * 256 < 2^23.
        constexpr float GUARD_PIXELS = 8192.0f;
        constexpr size_t VERTEX_GRAIN = 16384;
        // Chunks hold at least this many triangles, and a frame has at most MAX_CHUNKS of them.
        // Both are constants of the scene, never of the thread count, so the bins are too.
        constexpr size_t MIN_CHUNK_TRIANGLES = 4096;
        constexpr size_t MAX_CHUNKS = 256;
        // Room a chunk starts with; it doubles when the setup kernel runs out.
        constexpr size_t FIRST_ROOM = 1024;

        using Matrix = std::array<float, 16>;

        // mat4's product in its summation order. Spelled out here so that it compiles with this
        // file's flags, not as an inline copy the linker may take from a fast-math object.
        Matrix product(const Matrix &a, const Matrix &b)
        {
            Matrix result{};
            for (size_t c = 0; c < 4; ++c)
            {
                for (size_t r = 0; r < 4; ++r)
                {
                    for (size_t k = 0; k < 4; ++k)
                    {
                        result.at((c * 4) + r) += a.at((k * 4) + r) * b.at((c * 4) + k);
                    }
                }
            }
            return result;
        }

        Matrix elements(const mat4 &m)
        {
            Matrix result{};
            for (size_t c = 0; c < 4; ++c)
            {
                for (size_t r = 0; r < 4; ++r)
                {
                    result.at((c * 4) + r) = m.m[c][r];
                }
            }
            return result;
        }

        Matrix from_rows(const frame::InstanceTransform &t)
        {
            Matrix m = elements(mat4::identity());
            for (size_t r = 0; r < 3; ++r)
            {
                const vec4 &row = t.rows.at(r);
                m.at(r) = row.x;
                m.at(4 + r) = row.y;
                m.at(8 + r) = row.z;
                m.at(12 + r) = row.w;
            }
            return m;
        }

        // Records of a chunk at most, so that a bin entry can tag the compact ones.
        constexpr size_t MAX_RECORDS = COMPACT_ENTRY;

        // Doubles each array of `chunk` with less room left than the setup kernel needs and points
        // `bins` at the storage.
        template <class Chunk> void make_room(Chunk &chunk, SetupBins &bins)
        {
            if (chunk.triangles.size() - bins.triangle_count < MAX_FAN)
            {
                chunk.triangles.resize(std::max(FIRST_ROOM, chunk.triangles.size() * 2));
            }
            if (chunk.compact.size() == bins.compact_count)
            {
                chunk.compact.resize(std::max(FIRST_ROOM, chunk.compact.size() * 2));
            }
            if (chunk.triangles.size() + chunk.compact.size() > MAX_RECORDS)
            {
                throw std::length_error("a front-end chunk has more records than its bin entries index");
            }
            chunk.order.resize(chunk.triangles.size() + chunk.compact.size());
            bins.triangles = chunk.triangles.data();
            bins.compact = chunk.compact.data();
            bins.order = chunk.order.data();
            bins.triangle_capacity = chunk.triangles.size();
            bins.compact_capacity = chunk.compact.size();
        }
    } // namespace

    void FrontEnd::run(
        const frame::FrameDesc &frame,
        const prep::PreparedScene *scene,
        uint32_t width,
        uint32_t height,
        const Kernels &kernels,
        platform::ThreadPool &pool
    )
    {
        m_frame.width = width;
        m_frame.height = height;
        m_frame.tiles_x = (width + TILE_SIZE - 1) / TILE_SIZE;
        m_tiles_y = (height + TILE_SIZE - 1) / TILE_SIZE;
        m_bins.clear();
        collect(frame, scene);
        if (m_triangles == 0 || width == 0 || height == 0)
        {
            return;
        }
        m_frame.guard_x = 1.0f + ((2.0f * GUARD_PIXELS) / static_cast<float>(width));
        m_frame.guard_y = 1.0f + ((2.0f * GUARD_PIXELS) / static_cast<float>(height));
        transform(kernels, pool);

        const size_t per_chunk = std::max(MIN_CHUNK_TRIANGLES, (m_triangles + MAX_CHUNKS - 1) / MAX_CHUNKS);
        const size_t count = (m_triangles + per_chunk - 1) / per_chunk;
        if (m_chunks.size() < count)
        {
            m_chunks.resize(count);
        }
        pool.parallel_for(
            count, 1,
            [this, &kernels, per_chunk](size_t first, size_t end, size_t /*slot*/)
            {
                for (size_t c = first; c < end; ++c)
                {
                    bin(kernels, m_chunks[c], c * per_chunk, std::min(m_triangles, (c + 1) * per_chunk));
                }
            }
        );
        m_bins.reserve(count);
        for (size_t c = 0; c < count; ++c)
        {
            const Chunk &chunk = m_chunks[c];
            m_bins.push_back({ chunk.triangles.data(), chunk.compact.data(), chunk.tile_start.data(),
                               chunk.entries.data() });
        }
    }

    void FrontEnd::collect(const frame::FrameDesc &frame, const prep::PreparedScene *scene)
    {
        m_jobs.clear();
        m_vertices = 0;
        m_triangles = 0;
        const Matrix clip_from_camera = product(elements(frame.view.projection), elements(frame.view.view));
        for (const frame::Draw &draw : frame.draws)
        {
            // TODO(4.2a, 4.3a, 5.4a): masked and blended triangles, points and lines.
            // TODO(6.1a): deformed draws read their FrameDesc::deformed streams; they draw the rest
            // pose until then.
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
            for (uint32_t i = 0; i < draw.instance_count; ++i)
            {
                const uint32_t instance = draw.first_instance + i;
                m_jobs.push_back({ .primitive = &primitive,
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

    void FrontEnd::transform(const Kernels &kernels, platform::ThreadPool &pool)
    {
        m_x.resize(m_vertices);
        m_y.resize(m_vertices);
        m_depth.resize(m_vertices);
        pool.parallel_for(
            m_vertices, VERTEX_GRAIN,
            [this, &kernels](size_t first, size_t end, size_t /*slot*/)
            {
                auto job = std::prev(std::ranges::upper_bound(m_jobs, first, {}, &Job::first_vertex));
                for (size_t v = first; v < end;)
                {
                    const size_t job_end = job->first_vertex + job->primitive->positions.size();
                    const size_t stop = std::min(end, job_end);
                    const size_t local = v - job->first_vertex;
                    kernels.transform_vertices(
                        m_frame, { .positions = job->primitive->positions.data() + local,
                                   .count = stop - v,
                                   .clip_from_local = job->clip_from_local,
                                   .x = m_x.data() + v,
                                   .y = m_y.data() + v,
                                   .depth = m_depth.data() + v }
                    );
                    v = stop;
                    ++job;
                }
            }
        );
    }

    void FrontEnd::bin(const Kernels &kernels, Chunk &chunk, size_t first, size_t end) const
    {
        const size_t tiles = size_t{ m_frame.tiles_x } * m_tiles_y;
        chunk.tile_start.assign(tiles + 1, 0);
        SetupBins bins{ .tile_counts = chunk.tile_start.data() };
        make_room(chunk, bins);

        auto job = std::prev(std::ranges::upper_bound(m_jobs, first, {}, &Job::first_triangle));
        for (size_t g = first; g < end;)
        {
            const size_t job_end = std::min(end, job->first_triangle + (job->primitive->indices.size() / 3));
            SetupJob setup{ .positions = job->primitive->positions.data(),
                            .indices = job->primitive->indices.data(),
                            .clip_from_local = job->clip_from_local,
                            .x = m_x.data() + job->first_vertex,
                            .y = m_y.data() + job->first_vertex,
                            .depth = m_depth.data() + job->first_vertex,
                            .first = g - job->first_triangle,
                            .end = job_end - job->first_triangle,
                            .instance = job->instance,
                            .cull_back = job->cull_back,
                            .flip_winding = job->flip_winding };
            for (;;)
            {
                setup.first = kernels.setup_triangles(m_frame, setup, bins);
                if (setup.first == setup.end)
                {
                    break;
                }
                make_room(chunk, bins);
            }
            g = job_end;
            ++job;
        }

        size_t total = 0;
        for (size_t t = 0; t < tiles; ++t)
        {
            total += chunk.tile_start[t + 1];
            chunk.tile_start[t + 1] += chunk.tile_start[t];
        }
        if (total > std::numeric_limits<uint32_t>::max())
        {
            throw std::length_error("a front-end chunk has more bin entries than 32 bits index");
        }
        chunk.cursor.assign(chunk.tile_start.begin(), chunk.tile_start.end() - 1);
        chunk.entries.resize(total);
        const size_t records = bins.triangle_count + bins.compact_count;
        for (size_t r = 0; r < records; ++r)
        {
            const uint32_t entry = chunk.order[r];
            if ((entry & COMPACT_ENTRY) != 0)
            {
                const CompactRecord &c = chunk.compact[entry & ~COMPACT_ENTRY];
                const size_t tile = (size_t{ c.y / TILE_SIZE } * m_frame.tiles_x) + (c.x / TILE_SIZE);
                chunk.entries[chunk.cursor[tile]++] = entry;
                continue;
            }
            const TriangleSetup &s = chunk.triangles[entry];
            for (uint32_t ty = s.min_y / TILE_SIZE; ty <= s.max_y / TILE_SIZE; ++ty)
            {
                for (uint32_t tx = s.min_x / TILE_SIZE; tx <= s.max_x / TILE_SIZE; ++tx)
                {
                    chunk.entries[chunk.cursor[(size_t{ ty } * m_frame.tiles_x) + tx]++] = entry;
                }
            }
        }
    }
} // namespace render::cpu
