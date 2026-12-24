#pragma once

// A prepared scene's geometry on the GPU: every primitive's vertex streams in byte-address
// buffers, its triangle or segment indices in one 32-bit index buffer and a triangle list's edge
// masks one byte per triangle in another byte-address buffer, back to back in mesh order, with a
// table that tells the shading pass where each primitive's streams start. Point and line
// primitives have positions, colors and UVs but no normals or tangents (their normal is the
// impostor's), so their vertices follow every triangle list's and the normal stream ends with the
// triangle lists.
//
// Deformed entries (frame::FrameDesc::deformed) get copies of their streams after the rest
// elements of the position, normal and tangent buffers, and records after the primitives' in the
// primitive table. The copies are placed the first frame that draws an entry, which recreates those
// buffers with room for them, and are written again only when the entry changed. A draw reads
// its entry's record, so every pass reads the deformed streams without a branch.

#include "src/frame/frame_desc.h"
#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/gpu/layer.h"

#include <cstdint>
#include <vector>

namespace render::gpu
{
    // Where one prepared primitive lives in the geometry buffers, in vertices and indices.
    struct PrimitiveRange
    {
        uint32_t first_vertex = 0;
        uint32_t first_index = 0;
        uint32_t index_count = 0;  // triangle and segment lists
        uint32_t vertex_count = 0; // a point list draws a point per vertex
    };

    // A primitive's entry in the primitive table, as shade.slang reads it. Offsets count
    // elements of their stream; NONE marks a stream the primitive lacks.
    struct PrimitiveRecord
    {
        uint32_t first_vertex = 0; // positions
        uint32_t first_index = 0;
        uint32_t first_edge = 0;  // the byte of the first triangle's edge mask
        uint32_t first_color = 0; // colors, or NONE
        // The primitive's first entry in the UV set table. Its uv_set_count entries hold each set's
        // first UV, or NONE for an empty set, and one more holds that of the set the UV checker shows.
        uint32_t first_uv_set = 0;
        uint32_t uv_set_count = 0;
        uint32_t first_tangent = 0; // tangents, or NONE
        uint32_t first_normal = 0;  // normals of a triangle list, or NONE
    };

    class SceneGeometry
    {
      public:
        // Marks a stream a primitive lacks, in PrimitiveRecord and the UV set table.
        static constexpr uint32_t NONE = 0xFFFFFFFFU;

        explicit SceneGeometry(Device &device) : m_device(&device) {}
        ~SceneGeometry();

        SceneGeometry(const SceneGeometry &) = delete;
        SceneGeometry &operator=(const SceneGeometry &) = delete;
        SceneGeometry(SceneGeometry &&) = delete;
        SceneGeometry &operator=(SceneGeometry &&) = delete;

        // Replaces the buffers with the scene's primitives, advancing `progress` once per mebibyte
        // written. Throws std::invalid_argument for streams of different lengths or a line list
        // with an odd index count.
        void upload(const prep::PreparedScene &scene, platform::Progress &progress);

        // Progress units upload() advances for `scene`, and the bytes it allocates.
        [[nodiscard]] static uint64_t progress_units(const prep::PreparedScene &scene);
        [[nodiscard]] static uint64_t bytes_needed(const prep::PreparedScene &scene);

        // Places the deformed entries `frame`'s draws name and writes the streams of those that
        // are new to the buffers or changed. Placing new entries recreates the buffers they grow,
        // which executes on the device. Call before the passes' prepare. Throws std::out_of_range
        // as range() does, std::invalid_argument for an entry the frame does not have, drawn with
        // two primitives, or whose streams are not one per vertex (normals and tangents may be
        // empty, which keeps the primitive's own), std::runtime_error past the binding limit, and
        // DeviceLost.
        void place_deformed(const frame::FrameDesc &frame);

        // Throws std::out_of_range for a mesh or primitive the uploaded scene does not have.
        [[nodiscard]] const PrimitiveRange &range(uint32_t mesh, uint32_t primitive) const;
        // The primitive's index in the primitive table.
        [[nodiscard]] uint32_t record_index(uint32_t mesh, uint32_t primitive) const;
        // What a draw reads after place_deformed: its deformed entry's record and range when it has
        // one, else its primitive's.
        [[nodiscard]] uint32_t draw_record(const frame::Draw &draw) const;
        [[nodiscard]] const PrimitiveRange &draw_range(const frame::Draw &draw) const;

        [[nodiscard]] BufferHandle positions() const { return m_positions; }
        [[nodiscard]] BufferHandle normals() const { return m_normals; }
        [[nodiscard]] BufferHandle tangents() const { return m_tangents; }
        [[nodiscard]] BufferHandle colors() const { return m_colors; }
        [[nodiscard]] BufferHandle uvs() const { return m_uvs; }
        [[nodiscard]] BufferHandle indices() const { return m_indices; }
        [[nodiscard]] BufferHandle edge_masks() const { return m_edge_masks; }
        [[nodiscard]] BufferHandle records() const { return m_records; }
        [[nodiscard]] BufferHandle uv_sets() const { return m_uv_sets; }
        [[nodiscard]] uint64_t bytes() const { return m_bytes; }
        // Bytes of deformed streams the last place_deformed wrote.
        // cppcheck-suppress unusedFunction -- tests read it.
        [[nodiscard]] uint64_t deformed_bytes_written() const { return m_deformed_written; }

      private:
        // An entry's record, or NONE before a frame drew it, and its primitive's record, which
        // every later draw of the entry must name.
        struct Slot
        {
            uint32_t record = NONE;
            uint32_t primitive = NONE;
        };

        // Element counts of the streams the deformed copies extend.
        struct StreamCounts
        {
            uint64_t positions = 0;
            uint64_t normals = 0;
            uint64_t tangents = 0;
        };

        void release();
        void grow(const StreamCounts &added);
        void write_deformed(const frame::Deformed &streams, const PrimitiveRecord &record, const PrimitiveRecord &rest);

        Device *m_device;
        BufferHandle m_positions;
        BufferHandle m_normals;
        BufferHandle m_tangents;
        BufferHandle m_colors;
        BufferHandle m_uvs;
        BufferHandle m_indices;
        BufferHandle m_edge_masks;
        BufferHandle m_records;
        BufferHandle m_uv_sets;
        // Index into m_ranges of each mesh's first primitive, then the primitives' total.
        std::vector<uint32_t> m_mesh_first;
        // Per primitive table entry: the primitives', then the deformed entries' in placement order.
        std::vector<PrimitiveRange> m_ranges;
        std::vector<PrimitiveRecord> m_records_list;
        StreamCounts m_counts;     // elements in each stream's buffer, deformed copies included
        std::vector<Slot> m_slots; // per FrameDesc::deformed entry

        // The frame being placed.
        std::vector<uint32_t> m_drawn_primitive; // per entry: the primitive's record, or NONE when not drawn
        std::vector<uint32_t> m_drawn;           // entries in the order the draws name them first
        std::vector<uint32_t> m_unplaced;        // the drawn entries without a slot yet
        uint64_t m_bytes = 0;
        uint64_t m_deformed_written = 0;
    };
} // namespace render::gpu
