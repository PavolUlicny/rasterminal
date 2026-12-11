#pragma once

// The opaque shading pass of PLAN 5.4 on the GPU: one compute thread per render pixel
// reconstructs the visibility buffer's surface, evaluates its material and lights it with the
// frame's punctual lights and the environment, and writes HDR radiance L with transmittance T in
// alpha (PLAN 5.9).

#include "src/frame/frame_desc.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace render::gpu
{
    // Set 0 storage buffers of shade.slang, after visibility.h's.
    inline constexpr uint32_t INDICES_BINDING = 3;
    inline constexpr uint32_t NORMALS_BINDING = 4;
    inline constexpr uint32_t COLORS_BINDING = 5;
    inline constexpr uint32_t UVS_BINDING = 6;
    inline constexpr uint32_t PRIMITIVES_BINDING = 7;
    inline constexpr uint32_t UV_SETS_BINDING = 8;
    inline constexpr uint32_t DRAWS_BINDING = 9;
    inline constexpr uint32_t INSTANCE_DRAWS_BINDING = 10;
    inline constexpr uint32_t MATERIALS_BINDING = 11;
    inline constexpr uint32_t LIGHTS_BINDING = 12;
    inline constexpr uint32_t SHADE_FRAME_BINDING = 13;
    inline constexpr uint32_t TANGENTS_BINDING = 14;
    inline constexpr uint32_t TEXTURE_TABLE_BINDING = 15;
    inline constexpr uint32_t LAYER_TABLE_BINDING = 16;
    // The radiance target as a storage image, written here and read by the post pass.
    inline constexpr uint32_t RADIANCE_BINDING = FIRST_STORAGE_IMAGE_BINDING + 2;

    // What the shading pass reads besides the frame.
    struct ShadingInputs
    {
        const SceneGeometry *geometry = nullptr;
        const SceneMaterials *materials = nullptr;
        const Environments *environments = nullptr;
        BufferHandle instances; // the visibility pass's instance table
        TextureHandle ids;
    };

    class Shading
    {
      public:
        explicit Shading(Device &device);
        ~Shading();

        Shading(const Shading &) = delete;
        Shading &operator=(const Shading &) = delete;
        Shading(Shading &&) = delete;
        Shading &operator=(Shading &&) = delete;

        // The radiance target keeps the largest size rendered so far, as the visibility targets do.
        void grow(uint32_t width, uint32_t height);

        // Writes the frame's tables and binds what the pass reads. Throws std::invalid_argument for
        // a draw naming a material the scene does not have.
        void prepare(const frame::FrameDesc &frame, const ShadingInputs &inputs);

        // The pass of the prepared frame.
        [[nodiscard]] Pass pass() const;

        [[nodiscard]] TextureHandle radiance() const { return m_radiance; }

      private:
        void reserve(BufferHandle &buffer, uint64_t &capacity, uint64_t size, const char *name);

        [[nodiscard]] PipelineHandle pipeline_for(const ShadeFeatures &features);

        Device *m_device;
        // Variants by the scene features they compile in; the device keeps pipelines until it is
        // destroyed, so a variant is created once.
        std::vector<std::pair<ShadeFeatures, PipelineHandle>> m_variants;
        PipelineHandle m_pipeline;
        TextureHandle m_radiance;
        uint32_t m_capacity_width = 0;
        uint32_t m_capacity_height = 0;

        BufferHandle m_frame;
        BufferHandle m_draws;
        uint64_t m_draw_capacity = 0;
        BufferHandle m_instance_draws;
        uint64_t m_instance_draw_capacity = 0;
        BufferHandle m_lights;
        uint64_t m_light_capacity = 0;

        // The prepared frame.
        uint32_t m_width = 0;
        uint32_t m_height = 0;
        std::vector<Access> m_accesses;
        std::vector<std::array<uint32_t, 4>> m_draw_records;
        std::vector<uint32_t> m_instance_draw_list;
    };
} // namespace render::gpu
