#pragma once

// The visibility raster of PLAN 5.3 on the GPU: depth and a 64-bit id per render pixel for the
// frame's opaque triangles, and the one-texel reads behind Backend::id_at and depth_at.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace render::gpu
{
    // Set 0 storage buffers of visibility.slang.
    inline constexpr uint32_t POSITIONS_BINDING = 0;
    inline constexpr uint32_t INSTANCES_BINDING = 1;
    inline constexpr uint32_t PROBE_BINDING = 2;
    // The id target as a storage image, for the composite and the probe.
    inline constexpr uint32_t ID_BINDING = FIRST_STORAGE_IMAGE_BINDING + 1;
    // The bindless slot holding the depth target.
    inline constexpr uint32_t DEPTH_SLOT = 0;
    // Id x of a pixel no geometry covers.
    inline constexpr uint32_t NO_GEOMETRY = 0xFFFFFFFFU;

    class Visibility
    {
      public:
        // Creates the raster pipelines for every cull mode and front face, and the probe.
        explicit Visibility(Device &device);
        ~Visibility();

        Visibility(const Visibility &) = delete;
        Visibility &operator=(const Visibility &) = delete;
        Visibility(Visibility &&) = delete;
        Visibility &operator=(Visibility &&) = delete;

        // The targets keep the largest size rendered so far; a smaller frame uses their top-left
        // corner. Binds the id target and the depth slot when they are recreated.
        void grow(uint32_t width, uint32_t height);

        // Writes the instance table and the indirect commands of `frame`'s opaque draws and keeps
        // what id_at and depth_at need. Call after grow() with the frame's render size.
        void prepare(const frame::FrameDesc &frame, const SceneGeometry &geometry);

        // The raster pass of the prepared frame.
        [[nodiscard]] Pass raster() const;

        // A frame of zero pixels: id_at and depth_at answer nothing.
        void clear_frame();

        [[nodiscard]] TextureHandle id_target() const { return m_ids; }
        // The prepared frame's instance transforms, which shading reads too.
        [[nodiscard]] BufferHandle instance_buffer() const { return m_instances; }

        // Each call executes on the device: one texel of each target is copied to the host.
        [[nodiscard]] std::optional<Hit> id_at(uint32_t x, uint32_t y) const;
        [[nodiscard]] float depth_at(uint32_t x, uint32_t y) const;

      private:
        // One texel of the targets as the probe writes it.
        struct Texel
        {
            uint32_t id_x = NO_GEOMETRY;
            uint32_t id_y = 0;
            float stored = 0.0f; // reverse-Z depth
        };

        // VkDrawIndexedIndirectCommand.
        struct Command
        {
            uint32_t index_count = 0;
            uint32_t instance_count = 0;
            uint32_t first_index = 0;
            int32_t vertex_offset = 0;
            uint32_t first_instance = 0;
        };

        // Indirect commands per pipeline, in m_pipelines order.
        struct Group
        {
            uint32_t first = 0;
            uint32_t count = 0;
        };

        // What id_at needs of a draw in the last frame.
        struct DrawRecord
        {
            uint32_t first_instance = 0;
            uint32_t instance_count = 0;
            uint32_t material = 0;
        };

        [[nodiscard]] std::optional<Texel> probe(uint32_t x, uint32_t y) const;
        void
        reserve_buffer(BufferHandle &buffer, uint64_t &capacity, uint64_t size, BufferUsage usage, const char *name);

        Device *m_device;
        std::array<PipelineHandle, 4> m_pipelines; // index: cull back * 2 + clockwise front face
        PipelineHandle m_probe_pipeline;

        TextureHandle m_depth;
        TextureHandle m_ids;
        uint32_t m_capacity_width = 0;
        uint32_t m_capacity_height = 0;

        BufferHandle m_instances;
        uint64_t m_instance_capacity = 0; // bytes
        BufferHandle m_commands;
        uint64_t m_command_capacity = 0; // bytes
        BufferHandle m_probe;
        BufferHandle m_probe_readback;

        // The prepared frame.
        BufferHandle m_positions;
        BufferHandle m_indices;
        std::array<Group, 4> m_groups{};
        std::array<mat4, 2> m_raster_push{}; // view, then projection
        uint32_t m_width = 0;
        uint32_t m_height = 0;
        mat4 m_inverse_projection;
        bool m_orthographic = false;
        std::vector<DrawRecord> m_draws;
        std::vector<uint32_t> m_instance_nodes;
        std::array<std::vector<Command>, 4> m_buckets;
        std::vector<Command> m_command_list;
    };
} // namespace render::gpu
