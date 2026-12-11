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
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

// The clip matrices must come out bit for bit the same in every build, since the kernels snap from
// them (CMakeLists.txt compiles this file without fast math or contraction for GCC and Clang).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#include <intrin.h>
#endif

namespace render::cpu
{
    namespace
    {
        // Pixels a triangle may reach past each side of the frame before clipping trims it. With
        // the 16384 render limit, snapped coordinates stay within (16384 + 8192) * 256 < 2^23.
        constexpr float GUARD_PIXELS = 8192.0f;
        // Triangles per transform and setup block: their vertices stay in a core's cache between
        // the two kernels.
        constexpr size_t BLOCK_TRIANGLES = 4096;
        static_assert(BLOCK_TRIANGLES * 3 <= RING_VERTICES, "a block's corners must fit the ring");
        // Chunks hold at least this many triangles, and a frame has at most MAX_CHUNKS of them.
        // Both are constants of the scene, never of the thread count, so the bins are too.
        constexpr size_t MIN_CHUNK_TRIANGLES = 4096;
        constexpr size_t MAX_CHUNKS = 256;
        // Room a chunk starts with; it doubles when the setup kernel runs out.
        constexpr size_t FIRST_ROOM = 1024;

        // Whether a pixel of tile (tx, ty) within the triangle's bounds can pass all three edges.
        // The setup kernel's count (front_end_isa.cpp) has the same test, since the count and the
        // scatter must agree on every tile.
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

        // Moves camera-relative positions to anchor-relative ones.
        Matrix translation(const vec3 &offset)
        {
            Matrix m = elements(mat4::identity());
            m[12] = offset.x;
            m[13] = offset.y;
            m[14] = offset.z;
            return m;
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

        // Primitives up to this size get their vertices and indices prefetched before their turn.
        // Each sits in its own allocation, where the hardware prefetchers start only after a few
        // misses: a scene of many small primitives otherwise waits on most of its first loads.
        // Larger ones are streams the hardware finds.
        constexpr size_t PREFETCH_BYTES = size_t{ 16 } << 10U;

        // A hint to start loading the cache line at `p`. A compiler without one skips it.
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

        constexpr size_t CACHE_LINE = 64;

        // Elements at most a cache line apart, so every line of the vector gets a hint.
        template <class T> void prefetch_all(const std::vector<T> &values) noexcept
        {
            constexpr size_t per_line = std::max<size_t>(1, CACHE_LINE / sizeof(T));
            for (size_t i = 0; i < values.size(); i += per_line)
            {
                prefetch(&values[i]);
            }
        }

        // Draws per range of the collect pass, whose work is a few lookups each.
        constexpr size_t DRAW_GRAIN = 256;

        // Records of a chunk at most, so that a bin entry has room for its flags.
        constexpr size_t MAX_RECORDS = size_t{ ENTRY_INDEX } + 1;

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

    std::array<vec3, 4> ground_corners(const frame::GroundPlane &ground)
    {
        const vec3 &c = ground.center;
        const float e = ground.half_extent;
        return { vec3{ c.x - e, c.y, c.z - e }, vec3{ c.x - e, c.y, c.z + e }, vec3{ c.x + e, c.y, c.z + e },
                 vec3{ c.x + e, c.y, c.z - e } };
    }

    void FrontEnd::run(
        const frame::FrameDesc &frame,
        const prep::PreparedScene *scene,
        uint32_t width,
        uint32_t height,
        const Kernels &kernels,
        platform::ThreadPool &pool
    )
    {
        m_clip_from_camera = product(elements(frame.view.projection), elements(frame.view.view));
        bin_all(frame, scene, width, height, false, kernels, pool);
    }

    void FrontEnd::run_shadow(
        const frame::FrameDesc &frame,
        const prep::PreparedScene *scene,
        const mat4 &clip_from_anchor,
        uint32_t size,
        const Kernels &kernels,
        platform::ThreadPool &pool
    )
    {
        m_clip_from_camera = product(elements(clip_from_anchor), translation(frame.eye_from_anchor));
        bin_all(frame, scene, size, size, true, kernels, pool);
    }

    void FrontEnd::bin_all(
        const frame::FrameDesc &frame,
        const prep::PreparedScene *scene,
        uint32_t width,
        uint32_t height,
        bool shadow,
        const Kernels &kernels,
        platform::ThreadPool &pool
    )
    {
        m_frame.width = width;
        m_frame.height = height;
        m_frame.tiles_x = (width + TILE_SIZE - 1) / TILE_SIZE;
        m_tiles_y = (height + TILE_SIZE - 1) / TILE_SIZE;
        m_opaque.bins.clear();
        m_blend.bins.clear();
        collect(frame, scene, shadow, pool);
        if ((m_opaque.triangles == 0 && m_blend.triangles == 0) || width == 0 || height == 0)
        {
            return;
        }
        m_frame.guard_x = 1.0f + ((2.0f * GUARD_PIXELS) / static_cast<float>(width));
        m_frame.guard_y = 1.0f + ((2.0f * GUARD_PIXELS) / static_cast<float>(height));
        m_scratch.resize(pool.concurrency());
        for (Scratch &scratch : m_scratch)
        {
            scratch.x.resize(RING_VERTICES);
            scratch.y.resize(RING_VERTICES);
            scratch.depth.resize(RING_VERTICES);
        }

        for (Pass *pass : { &m_opaque, &m_blend })
        {
            pass->per_chunk = std::max(MIN_CHUNK_TRIANGLES, (pass->triangles + MAX_CHUNKS - 1) / MAX_CHUNKS);
            pass->chunk_count = (pass->triangles + pass->per_chunk - 1) / pass->per_chunk;
            if (pass->chunks.size() < pass->chunk_count)
            {
                pass->chunks.resize(pass->chunk_count);
            }
        }
        // Both passes' chunks in one call, so the blend chunks do not wait for the last opaque one.
        pool.parallel_for(
            m_opaque.chunk_count + m_blend.chunk_count, 1,
            [this, &kernels](size_t first, size_t end, size_t slot)
            {
                for (size_t c = first; c < end; ++c)
                {
                    const bool blend = c >= m_opaque.chunk_count;
                    Pass &pass = blend ? m_blend : m_opaque;
                    const size_t local = blend ? c - m_opaque.chunk_count : c;
                    bin(kernels, pass, pass.chunks[local], m_scratch[slot], local * pass.per_chunk,
                        std::min(pass.triangles, (local + 1) * pass.per_chunk));
                }
            }
        );
        for (Pass *pass : { &m_opaque, &m_blend })
        {
            pass->bins.reserve(pass->chunk_count);
            for (size_t c = 0; c < pass->chunk_count; ++c)
            {
                const Chunk &chunk = pass->chunks[c];
                pass->bins.push_back({ chunk.triangles.data(), chunk.compact.data(), chunk.tile_start.data(),
                                       chunk.entries.data() });
            }
        }
    }

    FrontEnd::Job
    FrontEnd::job_of(const frame::FrameDesc &frame, const prep::PreparedScene *scene, const frame::Draw &draw)
    {
        // TODO(5.4a): points and lines.
        // TODO(6.1a): deformed draws read their FrameDesc::deformed streams; they draw the rest
        // pose until then.
        const bool masked = draw.draw_class == frame::DrawClass::Mask;
        const bool blend = draw.draw_class == frame::DrawClass::Blend;
        if ((draw.draw_class != frame::DrawClass::Opaque && !masked && !blend) || draw.instance_count == 0)
        {
            return {};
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
            return {};
        }
        uint32_t primitive_bits = 0;
        if (blend)
        {
            if (draw.material >= scene->materials.size())
            {
                throw std::out_of_range("a draw names a material the uploaded scene does not have");
            }
            if (triangles > prep::MAX_PRIMITIVE_ELEMENTS)
            {
                throw std::length_error("a blend draw's primitive has more triangles than a fragment's index holds");
            }
            primitive_bits = static_cast<uint32_t>(scene->materials[draw.material].blend_mode) << BLEND_MODE_SHIFT;
        }
        return { .primitive = &primitive,
                 .first_instance = draw.first_instance,
                 .instance_count = draw.instance_count,
                 .triangles = triangles,
                 .cull_back = draw.cull_back,
                 .flip_winding = draw.flip_winding,
                 .masked = masked,
                 .blend = blend,
                 .primitive_bits = primitive_bits };
    }

    void FrontEnd::collect(
        const frame::FrameDesc &frame, const prep::PreparedScene *scene, bool shadow, platform::ThreadPool &pool
    )
    {
        m_instances = frame.instances.data();
        m_jobs.resize(frame.draws.size());
        pool.parallel_for(
            frame.draws.size(), DRAW_GRAIN,
            [this, &frame, scene](size_t first, size_t end, size_t /*slot*/)
            {
                for (size_t d = first; d < end; ++d)
                {
                    m_jobs[d] = job_of(frame, scene, frame.draws[d]);
                }
            }
        );
        m_opaque.jobs.clear();
        m_blend.jobs.clear();
        m_opaque.triangles = 0;
        m_blend.triangles = 0;
        for (const Job &job : m_jobs)
        {
            // Blend materials cast no shadows (PLAN 5.5).
            if (job.primitive == nullptr || (job.blend && shadow))
            {
                continue;
            }
            Pass &pass = job.blend ? m_blend : m_opaque;
            pass.jobs.push_back(job);
            pass.jobs.back().first_triangle = pass.triangles;
            // A shadow map holds both faces of every caster (PLAN 5.6.2).
            pass.jobs.back().cull_back = job.cull_back && !shadow;
            pass.triangles += job.triangles * job.instance_count;
        }
        if (shadow || !frame.ground.on)
        {
            return;
        }
        const std::array<vec3, 4> corners = ground_corners(frame.ground);
        m_ground.positions.assign(corners.begin(), corners.end());
        m_ground.indices.assign(GROUND_INDICES.begin(), GROUND_INDICES.end());
        // Culled from below, where the plane is not drawn (PLAN 5.6.3).
        m_opaque.jobs.push_back({ .primitive = &m_ground,
                                  .first_instance = 0,
                                  .instance_count = 1,
                                  .triangles = GROUND_INDICES.size() / 3,
                                  .cull_back = true,
                                  .ground = true,
                                  .first_triangle = m_opaque.triangles });
        m_opaque.triangles += GROUND_INDICES.size() / 3;
    }

    void FrontEnd::bin(
        const Kernels &kernels, const Pass &pass, Chunk &chunk, Scratch &scratch, size_t first, size_t end
    ) const
    {
        const size_t tiles = size_t{ m_frame.tiles_x } * m_tiles_y;
        chunk.tile_start.assign(tiles + 1, 0);
        SetupBins bins{ .tile_counts = chunk.tile_start.data() };
        make_room(chunk, bins);

        auto job = std::prev(std::ranges::upper_bound(pass.jobs, first, {}, &Job::first_triangle));
        for (size_t g = first; g < end;)
        {
            const size_t copy = (g - job->first_triangle) / job->triangles;
            const size_t copy_first = job->first_triangle + (copy * job->triangles);
            const size_t copy_end = std::min(end, copy_first + job->triangles);
            const uint32_t instance = job->ground ? GROUND_INSTANCE : job->first_instance + static_cast<uint32_t>(copy);
            if (copy + 1 == job->instance_count && copy_end < end)
            {
                const prep::PreparedPrimitive &p = *std::next(job)->primitive;
                if ((p.positions.size() * sizeof(vec3)) + (p.indices.size() * sizeof(uint32_t)) <= PREFETCH_BYTES)
                {
                    prefetch_all(p.positions);
                    prefetch_all(p.indices);
                }
            }
            SetupJob setup{ .positions = job->primitive->positions.data(),
                            .vertex_count = job->primitive->positions.size(),
                            .indices = job->primitive->indices.data(),
                            .clip_from_local = job->ground
                                                   ? m_clip_from_camera
                                                   : product(m_clip_from_camera, from_rows(m_instances[instance])),
                            .instance = instance,
                            .cull_back = job->cull_back,
                            .flip_winding = job->flip_winding,
                            .masked = job->masked,
                            .primitive_bits = job->primitive_bits,
                            .x = scratch.x.data(),
                            .y = scratch.y.data(),
                            .depth = scratch.depth.data() };
            const size_t local_end = copy_end - copy_first;
            for (size_t block = g - copy_first; block < local_end; block += BLOCK_TRIANGLES)
            {
                setup.first = block;
                setup.end = std::min(local_end, block + BLOCK_TRIANGLES);
                kernels.transform_triangles(m_frame, setup);
                for (;;)
                {
                    setup.first = kernels.setup_triangles(m_frame, setup, bins);
                    if (setup.first == setup.end)
                    {
                        break;
                    }
                    make_room(chunk, bins);
                }
            }
            g = copy_end;
            if (copy + 1 == job->instance_count)
            {
                ++job;
            }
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
        // One spare entry past the bins takes the writes of tiles a triangle misses.
        chunk.entries.resize(total + 1);
        const size_t records = bins.triangle_count + bins.compact_count;
        for (size_t r = 0; r < records; ++r)
        {
            const uint32_t entry = chunk.order[r];
            if ((entry & COMPACT_ENTRY) != 0)
            {
                const CompactRecord &c = chunk.compact[entry & ENTRY_INDEX];
                const size_t tile = (size_t{ c.y / TILE_SIZE } * m_frame.tiles_x) + (c.x / TILE_SIZE);
                chunk.entries[chunk.cursor[tile]++] = entry;
                continue;
            }
            const TriangleSetup &s = chunk.triangles[entry & ENTRY_INDEX];
            const uint32_t first_tx = s.min_x / TILE_SIZE;
            const uint32_t first_ty = s.min_y / TILE_SIZE;
            const uint32_t last_tx = s.max_x / TILE_SIZE;
            const uint32_t last_ty = s.max_y / TILE_SIZE;
            if (last_tx - first_tx <= 1 && last_ty - first_ty <= 1)
            {
                // As the setup kernel counts them: tiles the triangle misses write the spare
                // entry instead.
                const uint32_t wide = last_tx - first_tx;
                const uint32_t tall = last_ty - first_ty;
                const size_t top_row = size_t{ first_ty } * m_frame.tiles_x;
                const size_t bottom_row = size_t{ last_ty } * m_frame.tiles_x;
                const auto add = [&chunk, spare = total, entry](size_t tile, uint32_t reached)
                {
                    uint32_t &cursor = chunk.cursor[tile];
                    chunk.entries[reached != 0 ? cursor : spare] = entry;
                    cursor += reached;
                };
                add(top_row + first_tx, 1);
                add(top_row + last_tx, wide);
                add(bottom_row + first_tx, tall);
                add(bottom_row + last_tx, wide & tall);
                continue;
            }
            for (uint32_t ty = first_ty; ty <= last_ty; ++ty)
            {
                for (uint32_t tx = first_tx; tx <= last_tx; ++tx)
                {
                    if (reaches_tile(s, tx, ty))
                    {
                        chunk.entries[chunk.cursor[(size_t{ ty } * m_frame.tiles_x) + tx]++] = entry;
                    }
                }
            }
        }
        assert(std::equal(chunk.cursor.begin(), chunk.cursor.end(), std::next(chunk.tile_start.begin())));
    }
} // namespace render::cpu
