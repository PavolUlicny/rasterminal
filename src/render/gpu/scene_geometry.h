#pragma once

// A prepared scene's geometry on the GPU: every primitive's vertex streams in byte-address
// buffers, its triangle or segment indices in one 32-bit index buffer and a triangle list's edge
// masks one byte per triangle in another byte-address buffer, back to back in mesh order, with a
// table that tells the shading pass where each primitive's streams start. Point and line
// primitives have positions, colors and UVs but no normals or tangents (their normal is the
// impostor's, PLAN 5.4.1), so their vertices follow every triangle list's and the normal stream
// ends with the triangle lists.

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
        uint32_t first_vertex = 0; // positions, and normals for triangle lists
        uint32_t first_index = 0;
        uint32_t first_edge = 0;    // the byte of the first triangle's edge mask
        uint32_t first_color = 0;   // colors, or NONE
        uint32_t first_uv_set = 0;  // the primitive's first entry in the UV set table
        uint32_t uv_set_count = 0;  // entries hold each set's first UV, or NONE for an empty set
        uint32_t first_tangent = 0; // tangents, or NONE
        uint32_t unused = 0;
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

        // Throws std::out_of_range for a mesh or primitive the uploaded scene does not have.
        [[nodiscard]] const PrimitiveRange &range(uint32_t mesh, uint32_t primitive) const;
        // The primitive's index in the primitive table.
        [[nodiscard]] uint32_t record_index(uint32_t mesh, uint32_t primitive) const;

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

      private:
        void release();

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
        std::vector<uint32_t> m_mesh_first; // index into m_ranges of each mesh's first primitive
        std::vector<PrimitiveRange> m_ranges;
        uint64_t m_bytes = 0;
    };
} // namespace render::gpu
