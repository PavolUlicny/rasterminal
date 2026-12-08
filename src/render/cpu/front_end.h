#pragma once

// The CPU backend's front end (PLAN 5.10): transforms the frame's opaque triangles, clips them,
// snaps and sets them up, and bins them into TILE_SIZE tiles for the tile raster. Two passes over
// the frame: every vertex once into frame-wide planes, then the triangles 8 at a time in chunks of
// submission order, through the level's kernels (front_end_isa.cpp).

#include "src/frame/frame_desc.h"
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
    class FrontEnd
    {
      public:
        // Bins `frame`'s opaque triangle draws for a render of `width` by `height` pixels. `scene`
        // may be null only when the frame draws nothing. Throws std::invalid_argument for a draw
        // whose instances run past the frame's, and std::out_of_range for one naming a mesh or
        // primitive the scene lacks.
        void
        run(const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            uint32_t width,
            uint32_t height,
            const Kernels &kernels,
            platform::ThreadPool &pool);

        [[nodiscard]] uint32_t tiles_x() const { return m_frame.tiles_x; }
        [[nodiscard]] uint32_t tiles_y() const { return m_tiles_y; }

        // The chunks of the last run in submission order; valid until the next run.
        [[nodiscard]] const std::vector<BinChunk> &chunks() const { return m_bins; }

      private:
        // One instance of one draw.
        struct Job
        {
            const prep::PreparedPrimitive *primitive = nullptr;
            std::array<float, 16> clip_from_local{}; // column-major
            uint32_t instance = 0;
            bool cull_back = false;
            bool flip_winding = false;
            size_t first_vertex = 0;   // into the vertex planes
            size_t first_triangle = 0; // in submission order over the whole frame
        };

        // Storage grows to the largest frame seen and is reused.
        struct Chunk
        {
            std::vector<TriangleSetup> triangles;
            std::vector<CompactRecord> compact;
            std::vector<uint32_t> order;      // the records as bin entries, in submission order
            std::vector<uint32_t> tile_start; // tile count + 1 entries
            std::vector<uint32_t> cursor;     // per tile, while scattering
            std::vector<uint32_t> entries;
        };

        void collect(const frame::FrameDesc &frame, const prep::PreparedScene *scene);
        void transform(const Kernels &kernels, platform::ThreadPool &pool);
        void bin(const Kernels &kernels, Chunk &chunk, size_t first, size_t end) const;

        std::vector<Job> m_jobs;
        size_t m_vertices = 0;
        size_t m_triangles = 0;
        // Per job and vertex, as Kernels::transform_vertices writes them.
        std::vector<int32_t> m_x;
        std::vector<int32_t> m_y;
        std::vector<float> m_depth;
        std::vector<Chunk> m_chunks;
        std::vector<BinChunk> m_bins;
        FrontFrame m_frame;
        uint32_t m_tiles_y = 0;
    };
} // namespace render::cpu
