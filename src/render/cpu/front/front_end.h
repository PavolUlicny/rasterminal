#pragma once

// The CPU backend's front end: transforms the frame's opaque, masked and blended triangles, clips
// them, snaps and sets them up, and bins them into TILE_SIZE tiles for the tile raster, for the
// frame's view or for a face of a shadow map. Blended triangles have bins of their own, and so do
// the Wireframe style's segments. Chunks of triangles in submission order run in parallel; each
// transforms the vertices of a block of its triangles into per-thread scratch and sets the block up
// LANES triangles at a time while the scratch is in cache, through the level's kernels
// (setup_isa.cpp). Points and segments bin LANES at a time through bin_elements without a record
// (ElementDraw): the tile passes rebuild them.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/front.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/cpu/kernels.h"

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

        // Bins the shadow casters of `frame`, the faces frame::Draw::casters names of its opaque and masked
        // triangle draws whatever the style, for face `face` of `map`. Throws as run does.
        void run_shadow(
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            const frame::ShadowMap &map,
            size_t face,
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
            float lift = 0.0f; // added to clip z's constant term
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

        // Render pixels: a point's center twice, or a segment's clipped ends, x first.
        using Ends = std::array<float, 4>;

        // Storage grows to the largest frame seen and is reused across frames; the owner frees it
        // by replacing the FrontEnd.
        struct Chunk
        {
            std::vector<PackedTriangle> triangles;
            std::vector<CompactRecord> compact;
            std::vector<uint32_t> order;      // the records as bin entries, in submission order
            std::vector<uint32_t> tile_start; // tile count + 1 entries
            std::vector<uint32_t> entries;
            std::vector<Span> spans;
            std::vector<Ends> ends; // of the elements coded REACH_OTHER, in order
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

        // Where a pool slot's blocks keep their vertices, as Kernels::transform_triangles writes
        // them, and where its chunk's elements keep their REACH codes (Kernels::bin_elements) between
        // counting and scattering.
        struct Scratch
        {
            std::vector<int32_t> xy;
            std::vector<float> depth;
            std::vector<uint32_t> reached;
            std::vector<uint32_t> cursor; // the next bin entry of each tile, while scattering
        };

        // The draw's job, its Wire job with `wire`, or one with no primitive when it bins nothing;
        // throws as run does.
        static Job
        job_of(const frame::FrameDesc &frame, const prep::PreparedScene *scene, const frame::Draw &draw, bool wire);
        // Bins for a target of `width` by `height` pixels through m_clip_from_camera, the shadow casters of a
        // face of `shadow` or, when it is null, what the view shows with the ground.
        void bin_all(
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            uint32_t width,
            uint32_t height,
            const frame::ShadowMap *shadow,
            const Kernels &kernels,
            platform::ThreadPool &pool
        );
        void collect(
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            const frame::ShadowMap *shadow,
            platform::ThreadPool &pool
        );
        void
        bin(const Kernels &kernels, const Pass &pass, Chunk &chunk, Scratch &scratch, size_t first, size_t end) const;
        // Writes a triangle or compact record's bin entries, the misses of a small triangle to
        // entry `spare`.
        void scatter_record(Chunk &chunk, std::vector<uint32_t> &cursors, uint32_t entry, size_t spare) const;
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
