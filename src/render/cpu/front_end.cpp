#include "src/render/cpu/front_end.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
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
        // Triangles per transform and setup block: their vertices stay in a core's cache between
        // the two kernels.
        constexpr size_t BLOCK_TRIANGLES = 4096;
        static_assert(BLOCK_TRIANGLES * 3 <= RING_VERTICES, "a block's corners must fit the ring");
        // Chunks hold at least this many triangles or elements, and a frame has at most MAX_CHUNKS
        // of them. Both are constants of the scene, never of the thread count, so the bins are too.
        constexpr size_t MIN_CHUNK_TRIANGLES = 4096;
        constexpr size_t MAX_CHUNKS = 256;
        // A Reached tile that is unused, or that stands for more than two.
        constexpr uint32_t NO_TILE = std::numeric_limits<uint32_t>::max();
        constexpr uint32_t MANY_TILES = NO_TILE - 1;

        // The most vertices a Wire block projects once for all its edges; a block whose indices
        // span more projects each edge's ends instead.
        constexpr size_t WIRE_VERTICES = 16384;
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

        // Where element tiles look past an element's quad: its arithmetic and the tile passes'
        // differ by far less than a pixel, and a covered center lies within half a pixel of it.
        constexpr float ELEMENT_MARGIN = 1.0f;
        // How far outside [0, 1] a point's depth may be and still be binned: the tile passes drop
        // it from their own clip rows, which differ from these in the last bits.
        constexpr float DEPTH_SLACK = 0x1p-16f;

        struct Clip
        {
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            float w = 0.0f;
        };

        Clip to_clip(const Matrix &m, const vec3 &p) noexcept
        {
            return { ((m[0] * p.x) + (m[4] * p.y)) + (m[8] * p.z) + m[12],
                     ((m[1] * p.x) + (m[5] * p.y)) + (m[9] * p.z) + m[13],
                     ((m[2] * p.x) + (m[6] * p.y)) + (m[10] * p.z) + m[14],
                     ((m[3] * p.x) + (m[7] * p.y)) + (m[11] * p.z) + m[15] };
        }

        Clip mix(const Clip &a, const Clip &b, float t) noexcept
        {
            return { a.x + ((b.x - a.x) * t), a.y + ((b.y - a.y) * t), a.z + ((b.z - a.z) * t),
                     a.w + ((b.w - a.w) * t) };
        }

        // Clips the segment from `a` to `b` to the near plane and the guard band, as
        // reconstruct::clip_segment does in the tile passes. False when nothing is left.
        bool clip_segment(Clip &a, Clip &b, const FrontFrame &f) noexcept
        {
            const auto distances = [&f](const Clip &v)
            {
                return std::array<float, 5>{ v.w - v.z, (f.guard_x * v.w) - v.x, (f.guard_x * v.w) + v.x,
                                             (f.guard_y * v.w) - v.y, (f.guard_y * v.w) + v.y };
            };
            const std::array<float, 5> da = distances(a);
            const std::array<float, 5> db = distances(b);
            float first = 0.0f;
            float last = 1.0f;
            for (size_t k = 0; k < da.size(); ++k)
            {
                if (!(da[k] >= 0.0f) && !(db[k] >= 0.0f))
                {
                    return false;
                }
                if (!(da[k] >= 0.0f))
                {
                    first = std::max(first, da[k] / (da[k] - db[k]));
                }
                else if (!(db[k] >= 0.0f))
                {
                    last = std::min(last, da[k] / (da[k] - db[k]));
                }
            }
            if (!(first <= last))
            {
                return false;
            }
            const Clip from = a;
            a = mix(from, b, first);
            b = mix(from, b, last);
            return true;
        }

        // A clip-space position in render pixels, +y down, or false when not finite.
        bool to_pixels(const Clip &c, const FrontFrame &f, float &x, float &y) noexcept
        {
            const float inverse_w = 1.0f / c.w;
            x = ((c.x * inverse_w * 0.5f) + 0.5f) * static_cast<float>(f.width);
            y = (0.5f - (c.y * inverse_w * 0.5f)) * static_cast<float>(f.height);
            return std::isfinite(x) && std::isfinite(y);
        }

        // The tiles, from 0 to `tiles` - 1, holding a pixel whose center lies in [low, high].
        // Pixel p's center is at p + 0.5.
        bool tile_range(float low, float high, uint32_t tiles, uint32_t &first, uint32_t &last) noexcept
        {
            const auto limit = static_cast<float>(tiles);
            const float from = std::floor((low - 0.5f) / static_cast<float>(TILE_SIZE));
            const float to = std::floor((high - 0.5f) / static_cast<float>(TILE_SIZE));
            if (to < 0.0f || from >= limit || from > to)
            {
                return false;
            }
            first = static_cast<uint32_t>(std::max(from, 0.0f));
            last = static_cast<uint32_t>(std::min(to, limit - 1.0f));
            return true;
        }

        // The tiles of a `columns` by `rows` grid holding a pixel center within `reach` of the
        // segment from (ax, ay) to (bx, by), in render pixels.
        template <class Each>
        void segment_tiles(
            float ax, float ay, float bx, float by, float reach, uint32_t columns, uint32_t rows, const Each &each
        )
        {
            uint32_t first_tx = 0;
            uint32_t last_tx = 0;
            uint32_t first_ty = 0;
            uint32_t last_ty = 0;
            if (!tile_range(std::min(ay, by) - reach, std::max(ay, by) + reach, rows, first_ty, last_ty))
            {
                return;
            }
            if (first_ty == last_ty)
            {
                if (tile_range(std::min(ax, bx) - reach, std::max(ax, bx) + reach, columns, first_tx, last_tx))
                {
                    for (uint32_t tx = first_tx; tx <= last_tx; ++tx)
                    {
                        each((size_t{ first_ty } * columns) + tx);
                    }
                }
                return;
            }
            const float dx = bx - ax;
            const float dy = by - ay;
            const auto tile = static_cast<float>(TILE_SIZE);
            for (uint32_t ty = first_ty; ty <= last_ty; ++ty)
            {
                // The part of the segment within `reach` of the row's pixel centers.
                float t0 = 0.0f;
                float t1 = 1.0f;
                if (dy != 0.0f)
                {
                    const float top = (static_cast<float>(ty) * tile) + 0.5f - reach;
                    const float bottom = (static_cast<float>(ty) * tile) + (tile - 0.5f) + reach;
                    const float at_top = (top - ay) / dy;
                    const float at_bottom = (bottom - ay) / dy;
                    t0 = std::max(t0, std::min(at_top, at_bottom));
                    t1 = std::min(t1, std::max(at_top, at_bottom));
                    if (!(t0 <= t1))
                    {
                        continue;
                    }
                }
                const float x0 = ax + (dx * t0);
                const float x1 = ax + (dx * t1);
                if (tile_range(std::min(x0, x1) - reach, std::max(x0, x1) + reach, columns, first_tx, last_tx))
                {
                    for (uint32_t tx = first_tx; tx <= last_tx; ++tx)
                    {
                        each((size_t{ ty } * columns) + tx);
                    }
                }
            }
        }

        // A Wireframe quad reaches half a pixel past its line's half width (tasks/5-common.md 3.9).
        float element_reach(ElementKind kind, float half) noexcept
        {
            return half + (kind == ElementKind::Wire ? 0.5f : 0.0f) + ELEMENT_MARGIN;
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
        const std::array<Pass *, 3> passes = { &m_opaque, &m_blend, &m_wire };
        for (Pass *pass : passes)
        {
            pass->bins.clear();
        }
        collect(frame, scene, shadow, pool);
        if (std::ranges::all_of(passes, [](const Pass *pass) { return pass->elements == 0; }) || width == 0 ||
            height == 0)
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

        size_t chunk_count = 0;
        for (Pass *pass : passes)
        {
            pass->per_chunk = std::max(MIN_CHUNK_TRIANGLES, (pass->elements + MAX_CHUNKS - 1) / MAX_CHUNKS);
            pass->chunk_count = (pass->elements + pass->per_chunk - 1) / pass->per_chunk;
            if (pass->chunks.size() < pass->chunk_count)
            {
                pass->chunks.resize(pass->chunk_count);
            }
            chunk_count += pass->chunk_count;
        }
        // Every pass's chunks in one call, so the later passes' chunks do not wait for the last of
        // an earlier one.
        pool.parallel_for(
            chunk_count, 1,
            [this, &kernels, &passes](size_t first, size_t end, size_t slot)
            {
                for (size_t c = first; c < end; ++c)
                {
                    size_t local = c;
                    Pass *pass = passes[0];
                    for (size_t p = 1; local >= pass->chunk_count; ++p)
                    {
                        local -= pass->chunk_count;
                        pass = passes.at(p);
                    }
                    bin(kernels, *pass, pass->chunks[local], m_scratch[slot], local * pass->per_chunk,
                        std::min(pass->elements, (local + 1) * pass->per_chunk));
                }
            }
        );
        for (Pass *pass : passes)
        {
            pass->bins.reserve(pass->chunk_count);
            for (size_t c = 0; c < pass->chunk_count; ++c)
            {
                const Chunk &chunk = pass->chunks[c];
                pass->bins.push_back({ .triangles = chunk.triangles.data(),
                                       .compact = chunk.compact.data(),
                                       .tile_start = chunk.tile_start.data(),
                                       .entries = chunk.entries.data(),
                                       .first = c * pass->per_chunk });
            }
        }
    }

    FrontEnd::Job FrontEnd::job_of(
        const frame::FrameDesc &frame, const prep::PreparedScene *scene, const frame::Draw &draw, bool wire
    )
    {
        // TODO(6.1a): triangle, point and line draws read their FrameDesc::deformed streams; they
        // draw the rest pose until then, which only the Wireframe's segments do not.
        const bool masked = draw.draw_class == frame::DrawClass::Mask;
        const bool blend = draw.draw_class == frame::DrawClass::Blend;
        const bool points = draw.draw_class == frame::DrawClass::Points;
        const bool lines = draw.draw_class == frame::DrawClass::Lines;
        const bool surface = draw.draw_class == frame::DrawClass::Opaque || masked || blend;
        if ((!surface && !points && !lines) || draw.instance_count == 0)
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
        if (primitive.positions.empty())
        {
            return {};
        }
        Job job{ .primitive = &primitive,
                 .positions = primitive.positions.data(),
                 .first_instance = draw.first_instance,
                 .instance_count = draw.instance_count };
        const auto factor = static_cast<float>(frame.view.supersample);
        if (points || lines)
        {
            if (primitive.topology != (points ? scene::Topology::Points : scene::Topology::Lines))
            {
                return {};
            }
            const bool sphere = draw.point_shape == frame::PointShape::Sphere;
            job.kind = lines ? ElementKind::Lines : (sphere ? ElementKind::SpherePoints : ElementKind::CirclePoints);
            job.elements = points ? primitive.positions.size() : primitive.indices.size() / 2;
            job.half = 0.5f * draw.size * factor;
            return job.elements != 0 ? job : Job{};
        }
        const size_t triangles = primitive.indices.size() / 3;
        if (primitive.topology != scene::Topology::Triangles || triangles == 0)
        {
            return {};
        }
        if (wire)
        {
            // A primitive without edge masks has no edges to draw.
            if (primitive.edge_masks.size() != triangles)
            {
                return {};
            }
            if (draw.deformed < frame.deformed.size() &&
                frame.deformed[draw.deformed].positions.size() == primitive.positions.size())
            {
                job.positions = frame.deformed[draw.deformed].positions.data();
            }
            job.kind = ElementKind::Wire;
            job.elements = 3 * triangles;
            job.half = 0.5f * frame.look.line_width * factor;
            return job;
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
        job.elements = triangles;
        job.cull_back = draw.cull_back;
        job.flip_winding = draw.flip_winding;
        job.masked = masked;
        job.blend = blend;
        job.primitive_bits = primitive_bits;
        return job;
    }

    void FrontEnd::collect(
        const frame::FrameDesc &frame, const prep::PreparedScene *scene, bool shadow, platform::ThreadPool &pool
    )
    {
        const bool wire = !shadow && frame.look.style == frame::Style::Wireframe;
        m_instances = frame.instances.data();
        m_jobs.resize(frame.draws.size());
        pool.parallel_for(
            frame.draws.size(), DRAW_GRAIN,
            [this, &frame, scene, wire](size_t first, size_t end, size_t /*slot*/)
            {
                for (size_t d = first; d < end; ++d)
                {
                    m_jobs[d] = job_of(frame, scene, frame.draws[d], wire);
                }
            }
        );
        for (Pass *pass : { &m_opaque, &m_blend, &m_wire })
        {
            pass->jobs.clear();
            pass->draws.clear();
            pass->elements = 0;
        }
        for (const Job &job : m_jobs)
        {
            const bool element = job.kind != ElementKind::Triangles;
            // Blend materials cast no shadows (PLAN 5.5), nor do points and lines
            // (tasks/5-common.md 3.8).
            if (job.primitive == nullptr || (shadow && (job.blend || element)))
            {
                continue;
            }
            Pass &pass = job.kind == ElementKind::Wire ? m_wire : (job.blend ? m_blend : m_opaque);
            pass.jobs.push_back(job);
            pass.jobs.back().first = pass.elements;
            // A shadow map holds both faces of every caster (PLAN 5.6.2).
            pass.jobs.back().cull_back = job.cull_back && !shadow;
            if (element)
            {
                const prep::PreparedPrimitive &p = *job.primitive;
                pass.draws.push_back({ .first = pass.elements,
                                       .count = static_cast<uint32_t>(job.elements),
                                       .first_instance = job.first_instance,
                                       .instance_count = job.instance_count,
                                       .kind = job.kind,
                                       .half = job.half,
                                       .positions = job.positions,
                                       .indices = p.indices.data(),
                                       .edge_masks = p.edge_masks.data() });
            }
            pass.elements += job.elements * job.instance_count;
        }
        if (shadow || wire || !frame.ground.on)
        {
            return;
        }
        const std::array<vec3, 4> corners = ground_corners(frame.ground);
        m_ground.positions.assign(corners.begin(), corners.end());
        m_ground.indices.assign(GROUND_INDICES.begin(), GROUND_INDICES.end());
        // Culled from below, where the plane is not drawn (PLAN 5.6.3).
        m_opaque.jobs.push_back({ .primitive = &m_ground,
                                  .positions = m_ground.positions.data(),
                                  .first_instance = 0,
                                  .instance_count = 1,
                                  .elements = GROUND_INDICES.size() / 3,
                                  .cull_back = true,
                                  .ground = true,
                                  .first = m_opaque.elements });
        m_opaque.elements += GROUND_INDICES.size() / 3;
    }

    bool FrontEnd::element_ends(const Job &job, const Matrix &clip_from_local, size_t element, Ends &ends) const
    {
        if (job.kind == ElementKind::CirclePoints || job.kind == ElementKind::SpherePoints)
        {
            const Clip c = to_clip(clip_from_local, job.positions[element]);
            const float depth = c.z / c.w;
            if (!(c.w > 0.0f) || !(depth >= -DEPTH_SLACK) || !(depth <= 1.0f + DEPTH_SLACK) ||
                !to_pixels(c, m_frame, ends[0], ends[1]))
            {
                return false;
            }
            ends[2] = ends[0];
            ends[3] = ends[1];
            return true;
        }
        size_t from = 0;
        size_t to = 0;
        if (job.kind == ElementKind::Wire)
        {
            const size_t triangle = element / 3;
            const size_t corner = element % 3;
            if ((job.primitive->edge_masks[triangle] & (8U << corner)) == 0)
            {
                return false;
            }
            from = job.primitive->indices[(3 * triangle) + corner];
            to = job.primitive->indices[(3 * triangle) + ((corner + 1) % 3)];
        }
        else
        {
            from = job.primitive->indices[2 * element];
            to = job.primitive->indices[(2 * element) + 1];
        }
        Clip a = to_clip(clip_from_local, job.positions[from]);
        Clip b = to_clip(clip_from_local, job.positions[to]);
        return clip_segment(a, b, m_frame) && to_pixels(a, m_frame, ends[0], ends[1]) &&
               to_pixels(b, m_frame, ends[2], ends[3]);
    }

    void FrontEnd::wire_ends(
        const Job &job, const Matrix &clip_from_local, size_t first, size_t end, Scratch &scratch, Ends *ends
    ) const
    {
        const uint32_t *indices = job.primitive->indices.data();
        const uint8_t *masks = job.primitive->edge_masks.data();
        constexpr float outside = std::numeric_limits<float>::infinity();
        scratch.wire_x.resize(WIRE_VERTICES);
        scratch.wire_y.resize(WIRE_VERTICES);
        for (size_t block = first; block < end; block += 3 * BLOCK_TRIANGLES)
        {
            const size_t block_end = std::min(end, block + (3 * BLOCK_TRIANGLES));
            // Both ends of every corner's edge are among its triangle's indices.
            const auto [lowest, highest] =
                std::minmax_element(indices + (block - (block % 3)), indices + (((block_end + 2) / 3) * 3));
            const size_t low = *lowest;
            const bool cached = *highest - low < WIRE_VERTICES;
            if (cached)
            {
                // Inside every plane clip_segment clips to, a segment's ends project unclipped.
                for (size_t v = low; v <= *highest; ++v)
                {
                    const Clip c = to_clip(clip_from_local, job.positions[v]);
                    float x = outside;
                    float y = outside;
                    const bool inside = c.w - c.z >= 0.0f && (m_frame.guard_x * c.w) - c.x >= 0.0f &&
                                        (m_frame.guard_x * c.w) + c.x >= 0.0f &&
                                        (m_frame.guard_y * c.w) - c.y >= 0.0f && (m_frame.guard_y * c.w) + c.y >= 0.0f;
                    if (!inside || !to_pixels(c, m_frame, x, y))
                    {
                        x = outside;
                        y = outside;
                    }
                    scratch.wire_x[v - low] = x;
                    scratch.wire_y[v - low] = y;
                }
            }
            for (size_t e = block; e < block_end; ++e)
            {
                Ends &out = ends[e - first];
                const size_t triangle = e / 3;
                const size_t corner = e % 3;
                const size_t from = indices[e] - low;
                const size_t to = indices[(3 * triangle) + ((corner + 1) % 3)] - low;
                const bool drawn = (masks[triangle] & (8U << corner)) != 0;
                if (drawn && cached && std::isfinite(scratch.wire_x[from]) && std::isfinite(scratch.wire_x[to]))
                {
                    out = { scratch.wire_x[from], scratch.wire_y[from], scratch.wire_x[to], scratch.wire_y[to] };
                }
                else if (!drawn || !element_ends(job, clip_from_local, e, out))
                {
                    out[0] = outside;
                }
            }
        }
    }

    template <class Each> void FrontEnd::element_tiles(const Job &job, const Ends &ends, const Each &each) const
    {
        const uint32_t columns = m_frame.tiles_x;
        if (job.kind != ElementKind::CirclePoints && job.kind != ElementKind::SpherePoints)
        {
            segment_tiles(
                ends[0], ends[1], ends[2], ends[3], element_reach(job.kind, job.half), columns, m_tiles_y, each
            );
            return;
        }
        const float reach = job.half + ELEMENT_MARGIN;
        uint32_t first_tx = 0;
        uint32_t last_tx = 0;
        uint32_t first_ty = 0;
        uint32_t last_ty = 0;
        if (!tile_range(ends[0] - reach, ends[0] + reach, columns, first_tx, last_tx) ||
            !tile_range(ends[1] - reach, ends[1] + reach, m_tiles_y, first_ty, last_ty))
        {
            return;
        }
        for (uint32_t ty = first_ty; ty <= last_ty; ++ty)
        {
            for (uint32_t tx = first_tx; tx <= last_tx; ++tx)
            {
                each((size_t{ ty } * columns) + tx);
            }
        }
    }

    void FrontEnd::bin(
        const Kernels &kernels, const Pass &pass, Chunk &chunk, Scratch &scratch, size_t first, size_t end
    ) const
    {
        if (end - first > size_t{ ENTRY_INDEX } + 1)
        {
            throw std::length_error("a front-end chunk has more elements than its bin entries index");
        }
        const size_t tiles = size_t{ m_frame.tiles_x } * m_tiles_y;
        chunk.tile_start.assign(tiles + 1, 0);
        chunk.spans.clear();
        SetupBins bins{ .tile_counts = chunk.tile_start.data() };
        make_room(chunk, bins);

        auto job = std::prev(std::ranges::upper_bound(pass.jobs, first, {}, &Job::first));
        for (size_t g = first; g < end;)
        {
            const size_t copy = (g - job->first) / job->elements;
            const size_t copy_first = job->first + (copy * job->elements);
            const size_t copy_end = std::min(end, copy_first + job->elements);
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
            const Matrix clip_from_local =
                job->ground ? m_clip_from_camera : product(m_clip_from_camera, from_rows(m_instances[instance]));
            const size_t local_end = copy_end - copy_first;
            if (job->kind != ElementKind::Triangles)
            {
                const Span span{ .job = &*job, .first = g - copy_first, .end = local_end, .base = copy_first };
                scratch.ends.resize(std::max(scratch.ends.size(), end - first));
                scratch.reached.resize(scratch.ends.size());
                Ends *ends = scratch.ends.data() + (g - first);
                Reached *reached = scratch.reached.data() + (g - first);
                if (job->kind == ElementKind::Wire)
                {
                    wire_ends(*job, clip_from_local, span.first, span.end, scratch, ends);
                }
                else
                {
                    for (size_t e = span.first; e < span.end; ++e)
                    {
                        if (!element_ends(*job, clip_from_local, e, ends[e - span.first]))
                        {
                            ends[e - span.first][0] = std::numeric_limits<float>::infinity();
                        }
                    }
                }
                for (size_t e = span.first; e < span.end; ++e)
                {
                    Reached &touched = reached[e - span.first];
                    touched = { .first = NO_TILE, .second = NO_TILE };
                    if (std::isfinite(ends[e - span.first][0]))
                    {
                        element_tiles(
                            *job, ends[e - span.first],
                            [&chunk, &touched](size_t tile)
                            {
                                ++chunk.tile_start[tile + 1];
                                const auto t = static_cast<uint32_t>(tile);
                                if (touched.first == NO_TILE)
                                {
                                    touched.first = t;
                                }
                                else if (touched.second == NO_TILE)
                                {
                                    touched.second = t;
                                }
                                else
                                {
                                    touched.first = MANY_TILES;
                                }
                            }
                        );
                    }
                }
                chunk.spans.push_back(span);
            }
            else
            {
                const size_t records = bins.triangle_count + bins.compact_count;
                SetupJob setup{ .positions = job->positions,
                                .vertex_count = job->primitive->positions.size(),
                                .indices = job->primitive->indices.data(),
                                .clip_from_local = clip_from_local,
                                .instance = instance,
                                .cull_back = job->cull_back,
                                .flip_winding = job->flip_winding,
                                .masked = job->masked,
                                .primitive_bits = job->primitive_bits,
                                .x = scratch.x.data(),
                                .y = scratch.y.data(),
                                .depth = scratch.depth.data() };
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
                const size_t records_end = bins.triangle_count + bins.compact_count;
                if (!chunk.spans.empty() && chunk.spans.back().job == nullptr)
                {
                    chunk.spans.back().end = records_end;
                }
                else
                {
                    chunk.spans.push_back({ .first = records, .end = records_end });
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
        for (const Span &span : chunk.spans)
        {
            if (span.job != nullptr)
            {
                for (size_t e = span.first; e < span.end; ++e)
                {
                    const size_t index = span.base + e - first;
                    const Reached touched = scratch.reached[index];
                    const auto entry = ELEMENT_ENTRY | static_cast<uint32_t>(index);
                    if (touched.first == MANY_TILES)
                    {
                        element_tiles(
                            *span.job, scratch.ends[index],
                            [&chunk, entry](size_t tile) { chunk.entries[chunk.cursor[tile]++] = entry; }
                        );
                        continue;
                    }
                    for (const uint32_t tile : { touched.first, touched.second })
                    {
                        if (tile != NO_TILE)
                        {
                            chunk.entries[chunk.cursor[tile]++] = entry;
                        }
                    }
                }
                continue;
            }
            for (size_t r = span.first; r < span.end; ++r)
            {
                scatter_record(chunk, chunk.order[r], total);
            }
        }
        assert(std::equal(chunk.cursor.begin(), chunk.cursor.end(), std::next(chunk.tile_start.begin())));
    }

    void FrontEnd::scatter_record(Chunk &chunk, uint32_t entry, size_t spare) const
    {
        if ((entry & COMPACT_ENTRY) != 0)
        {
            const CompactRecord &c = chunk.compact[entry & ENTRY_INDEX];
            const size_t tile = (size_t{ c.y / TILE_SIZE } * m_frame.tiles_x) + (c.x / TILE_SIZE);
            chunk.entries[chunk.cursor[tile]++] = entry;
            return;
        }
        const TriangleSetup &s = chunk.triangles[entry & ENTRY_INDEX];
        const uint32_t first_tx = s.min_x / TILE_SIZE;
        const uint32_t first_ty = s.min_y / TILE_SIZE;
        const uint32_t last_tx = s.max_x / TILE_SIZE;
        const uint32_t last_ty = s.max_y / TILE_SIZE;
        if (last_tx - first_tx <= 1 && last_ty - first_ty <= 1)
        {
            // As the setup kernel counts them: tiles the triangle misses write the spare entry
            // instead.
            const uint32_t wide = last_tx - first_tx;
            const uint32_t tall = last_ty - first_ty;
            const size_t top_row = size_t{ first_ty } * m_frame.tiles_x;
            const size_t bottom_row = size_t{ last_ty } * m_frame.tiles_x;
            const auto add = [&chunk, spare, entry](size_t tile, uint32_t reached)
            {
                uint32_t &cursor = chunk.cursor[tile];
                chunk.entries[reached != 0 ? cursor : spare] = entry;
                cursor += reached;
            };
            add(top_row + first_tx, 1);
            add(top_row + last_tx, wide);
            add(bottom_row + first_tx, tall);
            add(bottom_row + last_tx, wide & tall);
            return;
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
} // namespace render::cpu
