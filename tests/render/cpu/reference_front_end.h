#pragma once

// The scalar CPU front end that src/render/cpu/front/front_end.cpp replaced, kept as the reference its
// output must match: the tile raster draws identical depth and ids from both. Its bins hold no
// compact records. It compiles without fast math or contraction (tests/CMakeLists.txt), as the
// replacement's arithmetic does, and spells out the linalg arithmetic it used so that no inline
// copy from a fast-math object can stand in.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace platform
{
    class ThreadPool;
}

namespace render::cpu::reference
{
    class FrontEnd
    {
      public:
        // Bins `frame`'s opaque triangle draws for a render of `width` by `height` pixels. `scene`
        // may be null only when the frame draws nothing. Throws std::invalid_argument for a draw
        // whose instances run past the frame's or whose deformed positions are not one per vertex,
        // and std::out_of_range for one naming a mesh or primitive the scene lacks.
        void
        run(const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            uint32_t width,
            uint32_t height,
            platform::ThreadPool &pool);

        [[nodiscard]] uint32_t tiles_x() const { return m_tiles_x; }
        [[nodiscard]] uint32_t tiles_y() const { return m_tiles_y; }

        // The chunks of the last run in submission order; valid until the next run.
        [[nodiscard]] const std::vector<BinChunk> &chunks() const { return m_bins; }

      private:
        // One instance of one draw.
        struct Job
        {
            const prep::PreparedPrimitive *primitive = nullptr;
            const vec3 *positions = nullptr; // the primitive's, or a deformed draw's entry's
            mat4 clip_from_local;
            uint32_t instance = 0;
            bool cull_back = false;
            bool flip_winding = false;
            size_t first_vertex = 0;   // into m_clip
            size_t first_triangle = 0; // in submission order over the whole frame
        };

        struct Chunk
        {
            std::vector<PackedTriangle> triangles;
            std::vector<uint32_t> tile_start; // tile count + 1 entries
            std::vector<uint32_t> cursor;     // per tile, while scattering
            std::vector<uint32_t> entries;
        };

        void collect(const frame::FrameDesc &frame, const prep::PreparedScene *scene);
        void transform(platform::ThreadPool &pool);
        void bin(Chunk &chunk, size_t first, size_t end) const;
        void setup(const Job &job, uint32_t primitive, const vec4 &a, const vec4 &b, const vec4 &c, Chunk &chunk) const;
        void place(const Job &job, uint32_t primitive, const vec4 &a, const vec4 &b, const vec4 &c, Chunk &chunk) const;

        std::vector<Job> m_jobs;
        size_t m_vertices = 0;
        size_t m_triangles = 0;
        std::vector<vec4> m_clip; // per job and vertex, clip space
        std::vector<Chunk> m_chunks;
        std::vector<BinChunk> m_bins;
        uint32_t m_width = 0;
        uint32_t m_height = 0;
        uint32_t m_tiles_x = 0;
        uint32_t m_tiles_y = 0;
        // The guard band in clip space: |x| <= m_guard_x * w and |y| <= m_guard_y * w.
        float m_guard_x = 1.0f;
        float m_guard_y = 1.0f;
    };

    // The kernels' raster_tile, pixel by pixel in every triangle's bounds, for a tile of unmasked
    // triangles.
    void raster_tile(const TileJob &job);
} // namespace render::cpu::reference
