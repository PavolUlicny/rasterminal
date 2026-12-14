#pragma once

// The CPU backend's front end (PLAN 5.10): transforms the frame's opaque, masked and blended
// triangles, clips them, snaps and sets them up, and bins them into TILE_SIZE tiles for the tile
// raster, for the frame's view or for a face of a shadow map. Blended triangles have bins of their
// own, and so do the Wireframe style's segments (tasks/5-common.md 3.9).
// Chunks of triangles in submission order run in parallel; each transforms the vertices of a block
// of its triangles into per-thread scratch and sets the block up 8 triangles at a time while the
// scratch is in cache, through the level's kernels (front_end_isa.cpp). Points and segments bin 8
// at a time through bin_elements without a record (ElementDraw): the tile passes rebuild them.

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

    // The vertex streams a draw renders its primitive from: the primitive's, or a deformed draw's
    // FrameDesc::deformed entry's, which the caller keeps until its next frame. Normals and
    // tangents are null where the primitive lacks one per vertex.
    struct VertexStreams
    {
        const vec3 *positions = nullptr;
        const vec3 *normals = nullptr;
        const vec4 *tangents = nullptr;
    };

    // Throws std::invalid_argument for a deformed draw whose entry the frame lacks, or whose
    // positions, or normals and tangents where the primitive has them, are not one per vertex.
    [[nodiscard]] VertexStreams
    vertex_streams(const frame::FrameDesc &frame, const frame::Draw &draw, const prep::PreparedPrimitive &primitive);

    class FrontEnd
    {
      public:
        // Bins `frame`'s opaque and masked triangle draws and its point and line draws for a render
        // of `width` by `height` pixels, then the ground catcher's triangles with id
        // GROUND_INSTANCE when it is on, and its blend draws apart from them. In the Wireframe
        // style it bins the segments of every triangle draw apart instead, and no triangle or
        // ground. `scene` may be null only when the frame draws nothing.
        // Throws std::invalid_argument for a draw whose instances run past the frame's or whose
        // deformed streams vertex_streams rejects, std::out_of_range for one naming a mesh,
        // primitive or material the scene lacks, and std::length_error for a blend draw whose
        // primitive has more triangles than its records' primitive index holds.
        void
        run(const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            uint32_t width,
            uint32_t height,
            const Kernels &kernels,
            platform::ThreadPool &pool);

        // Bins the shadow casters of `frame`, its opaque and masked triangle draws with neither
        // face culled whatever the style, for one face of a shadow map `size` texels square whose `clip_from_anchor`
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

        // The chunks of the last run in submission order and the draws of their element entries;
        // valid until the next run.
        [[nodiscard]] const std::vector<BinChunk> &chunks() const { return m_opaque.bins; }
        [[nodiscard]] const std::vector<ElementDraw> &element_draws() const { return m_opaque.draws; }
        // The chunks of the last run's blend draws, empty when it had none.
        [[nodiscard]] const std::vector<BinChunk> &blend_chunks() const { return m_blend.bins; }
        // The chunks of the last run's Wireframe segments and their draws, empty outside the style.
        [[nodiscard]] const std::vector<BinChunk> &wire_chunks() const { return m_wire.bins; }
        [[nodiscard]] const std::vector<ElementDraw> &wire_draws() const { return m_wire.draws; }

      private:
        // The instances of one draw, each the primitive's triangles or elements in turn.
        struct Job
        {
            const prep::PreparedPrimitive *primitive = nullptr; // null when the draw bins nothing
            ElementKind kind = ElementKind::Triangles;
            const vec3 *positions = nullptr; // VertexStreams::positions
            float half = 0.5f;               // elements: ElementDraw::half
            uint32_t first_instance = 0;
            uint32_t instance_count = 0;
            size_t elements = 0; // per instance: triangles, or ElementDraw's elements
            bool cull_back = false;
            bool flip_winding = false;
            bool masked = false;
            bool blend = false;
            uint32_t primitive_bits = 0; // SetupJob::primitive_bits
            bool ground = false;         // camera-relative positions with id GROUND_INSTANCE
            size_t first = 0;            // in submission order over its Pass
        };

        using Matrix = std::array<float, 16>; // column-major

        // A run of a chunk's bin entries in submission order: records [first, end) of `order`, or
        // with a job the elements [first, end) of one of its instances, whose element 0 is element
        // `base` of the pass.
        struct Span
        {
            const Job *job = nullptr;
            size_t first = 0;
            size_t end = 0;
            size_t base = 0;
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
            std::vector<Span> spans;
        };

        // The jobs of one set of bins, the opaque and masked triangle draws and the point and line
        // draws with the ground, the blend draws, or the Wireframe draws, and their chunks.
        struct Pass
        {
            std::vector<Job> jobs;
            std::vector<ElementDraw> draws; // of the element jobs
            size_t elements = 0;
            size_t per_chunk = 0; // triangles or elements per chunk
            size_t chunk_count = 0;
            std::vector<Chunk> chunks;
            std::vector<BinChunk> bins;
        };

        // Render pixels: a point's center twice, or a segment's clipped ends, x first.
        using Ends = std::array<float, 4>;

        // Where a pool slot's blocks keep their vertices, as Kernels::transform_triangles writes
        // them; where its chunk's elements keep their REACH codes (Kernels::bin_elements) between
        // counting and scattering, and the Ends of those coded REACH_OTHER, in order.
        struct Scratch
        {
            std::vector<int32_t> x;
            std::vector<int32_t> y;
            std::vector<float> depth;
            std::vector<uint32_t> reached;
            std::vector<Ends> ends;
        };

        // The draw's job, its Wire job with `wire`, or one with no primitive when it bins nothing;
        // throws as run does.
        static Job
        job_of(const frame::FrameDesc &frame, const prep::PreparedScene *scene, const frame::Draw &draw, bool wire);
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
        // Writes a triangle or compact record's bin entries, the misses of a small triangle to
        // entry `spare`.
        void scatter_record(Chunk &chunk, uint32_t entry, size_t spare) const;
        // The Ends of element `element` of an element job through `clip_from_local`, or false
        // when it bins nothing.
        bool element_ends(const Job &job, const Matrix &clip_from_local, size_t element, Ends &ends) const;
        // Calls each(tile) for every tile in which the tile passes may find a pixel center that an
        // element of `job` at `ends` covers: the tiles within a pixel of its quad, as the front
        // end's arithmetic places it.
        template <class Each> void element_tiles(const Job &job, const Ends &ends, const Each &each) const;

        std::vector<Job> m_jobs;          // every draw's, while collecting
        prep::PreparedPrimitive m_ground; // the ground job's triangles
        const frame::InstanceTransform *m_instances = nullptr;
        Matrix m_clip_from_camera{};
        Pass m_opaque;
        Pass m_blend;
        Pass m_wire;
        std::vector<Scratch> m_scratch; // per pool slot
        FrontFrame m_frame;
        uint32_t m_tiles_y = 0;
    };
} // namespace render::cpu
