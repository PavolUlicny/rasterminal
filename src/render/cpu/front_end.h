#pragma once

// The CPU backend's front end (PLAN 5.10): transforms the frame's opaque, masked and blended
// triangles, clips them, snaps and sets them up, and bins them into TILE_SIZE tiles for the tile
// raster, for the frame's view or for a face of a shadow map. Blended triangles have bins of their
// own.
// Chunks of triangles in submission order run in parallel; each transforms the vertices of a block
// of its triangles into per-thread scratch and sets the block up 8 triangles at a time while the
// scratch is in cache, through the level's kernels (front_end_isa.cpp).

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace platform
{
    class ThreadPool;
}

namespace render::cpu
{
    // The ground catcher's corners, camera-relative, and its two triangles, counterclockwise seen
    // from +Y (PLAN 5.6.3).
    [[nodiscard]] std::array<vec3, 4> ground_corners(const frame::GroundPlane &ground);
    inline constexpr std::array<uint32_t, 6> GROUND_INDICES = { 0, 1, 2, 0, 2, 3 };

    class FrontEnd
    {
      public:
        // Bins `frame`'s opaque and masked triangle draws for a render of `width` by `height`
        // pixels, then the ground catcher's triangles with id GROUND_INSTANCE when it is on, and
        // its blend draws apart from them. `scene` may be null only when the frame draws nothing.
        // Throws std::invalid_argument for a draw whose instances run past the frame's,
        // std::out_of_range for one naming a mesh, primitive or material the scene lacks, and
        // std::length_error for a blend draw whose primitive has more triangles than its records'
        // primitive index holds.
        void
        run(const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            uint32_t width,
            uint32_t height,
            const Kernels &kernels,
            platform::ThreadPool &pool);

        // Bins the shadow casters of `frame`, its opaque and masked triangle draws with neither
        // face culled, for one face of a shadow map `size` texels square whose `clip_from_anchor`
        // takes anchor-relative positions (frame::ShadowMap). Throws as run does.
        void run_shadow(
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            const mat4 &clip_from_anchor,
            uint32_t size,
            const Kernels &kernels,
            platform::ThreadPool &pool
        );

        [[nodiscard]] uint32_t tiles_x() const { return m_frame.tiles_x; }
        [[nodiscard]] uint32_t tiles_y() const { return m_tiles_y; }

        // The chunks of the last run in submission order; valid until the next run.
        [[nodiscard]] const std::vector<BinChunk> &chunks() const { return m_opaque.bins; }
        // The chunks of the last run's blend draws, empty when it had none.
        [[nodiscard]] const std::vector<BinChunk> &blend_chunks() const { return m_blend.bins; }

      private:
        // The instances of one draw, each the primitive's triangles in turn.
        struct Job
        {
            const prep::PreparedPrimitive *primitive = nullptr; // null when the draw bins nothing
            uint32_t first_instance = 0;
            uint32_t instance_count = 0;
            size_t triangles = 0; // per instance
            bool cull_back = false;
            bool flip_winding = false;
            bool masked = false;
            bool blend = false;
            uint32_t primitive_bits = 0; // SetupJob::primitive_bits
            bool ground = false;         // camera-relative positions with id GROUND_INSTANCE
            size_t first_triangle = 0;   // in submission order over its Pass
        };

        // Storage grows to the largest frame seen and is reused across frames; the owner frees it
        // by replacing the FrontEnd.
        struct Chunk
        {
            std::vector<TriangleSetup> triangles;
            std::vector<CompactRecord> compact;
            std::vector<uint32_t> order;      // the records as bin entries, in submission order
            std::vector<uint32_t> tile_start; // tile count + 1 entries
            std::vector<uint32_t> cursor;     // per tile, while scattering
            std::vector<uint32_t> entries;
        };

        // The jobs of one set of bins, the opaque and masked draws with the ground or the blend
        // draws, and their chunks.
        struct Pass
        {
            std::vector<Job> jobs;
            size_t triangles = 0;
            size_t per_chunk = 0; // triangles per chunk
            size_t chunk_count = 0;
            std::vector<Chunk> chunks;
            std::vector<BinChunk> bins;
        };

        // Where a pool slot's blocks keep their vertices, as Kernels::transform_triangles writes
        // them.
        struct Scratch
        {
            std::vector<int32_t> x;
            std::vector<int32_t> y;
            std::vector<float> depth;
        };

        // The draw's job, or one with no primitive when it bins nothing; throws as run does.
        static Job job_of(const frame::FrameDesc &frame, const prep::PreparedScene *scene, const frame::Draw &draw);
        // Bins for a target of `width` by `height` pixels through m_clip_from_camera; a shadow
        // run culls nothing and leaves the ground out.
        void bin_all(
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            uint32_t width,
            uint32_t height,
            bool shadow,
            const Kernels &kernels,
            platform::ThreadPool &pool
        );
        void collect(
            const frame::FrameDesc &frame, const prep::PreparedScene *scene, bool shadow, platform::ThreadPool &pool
        );
        void
        bin(const Kernels &kernels, const Pass &pass, Chunk &chunk, Scratch &scratch, size_t first, size_t end) const;

        std::vector<Job> m_jobs;          // every draw's, while collecting
        prep::PreparedPrimitive m_ground; // the ground job's triangles
        const frame::InstanceTransform *m_instances = nullptr;
        std::array<float, 16> m_clip_from_camera{}; // column-major
        Pass m_opaque;
        Pass m_blend;
        std::vector<Scratch> m_scratch; // per pool slot
        FrontFrame m_frame;
        uint32_t m_tiles_y = 0;
    };
} // namespace render::cpu
