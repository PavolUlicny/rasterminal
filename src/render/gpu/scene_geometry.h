#pragma once

// A prepared scene's triangle geometry on the GPU: every primitive's positions in one
// byte-address buffer and its indices in one 32-bit index buffer, back to back in mesh order.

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
        uint32_t index_count = 0;
    };

    class SceneGeometry
    {
      public:
        explicit SceneGeometry(Device &device) : m_device(&device) {}
        ~SceneGeometry();

        SceneGeometry(const SceneGeometry &) = delete;
        SceneGeometry &operator=(const SceneGeometry &) = delete;
        SceneGeometry(SceneGeometry &&) = delete;
        SceneGeometry &operator=(SceneGeometry &&) = delete;

        // Replaces the buffers with the scene's triangle primitives, advancing `progress` once
        // per mebibyte written. Points and line primitives get an empty range.
        void upload(const prep::PreparedScene &scene, platform::Progress &progress);

        // Progress units upload() advances for `scene`.
        [[nodiscard]] static uint64_t progress_units(const prep::PreparedScene &scene);

        // Throws std::out_of_range for a mesh or primitive the uploaded scene does not have.
        [[nodiscard]] const PrimitiveRange &range(uint32_t mesh, uint32_t primitive) const;

        [[nodiscard]] BufferHandle positions() const { return m_positions; }
        [[nodiscard]] BufferHandle indices() const { return m_indices; }
        [[nodiscard]] uint64_t bytes() const { return m_bytes; }

      private:
        void release();

        Device *m_device;
        BufferHandle m_positions;
        BufferHandle m_indices;
        std::vector<uint32_t> m_mesh_first; // index into m_ranges of each mesh's first primitive
        std::vector<PrimitiveRange> m_ranges;
        uint64_t m_bytes = 0;
    };
} // namespace render::gpu
