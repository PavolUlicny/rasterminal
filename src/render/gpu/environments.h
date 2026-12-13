#pragma once

// A prepared scene's environments on the GPU (PLAN 6.4): each one's specular cube with its
// prefiltered levels, its equirectangular background, and its SH irradiance, plus the split-sum
// BRDF table. The fixed samplers that read them take the first sampler slots.

#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/gpu/layer.h"

#include <array>
#include <cstdint>
#include <vector>

namespace render::gpu
{
    // Bindless slots: the depth target takes 0 (visibility.h), the BRDF table 1, the dithering
    // noise 2 (post.h), the Solid style's matcap 3 (shading.h), shadow map i
    // FIRST_SHADOW_MAP_SLOT + i (shadows.h), and environment i its specular cube at
    // FIRST_ENVIRONMENT_SLOT + 2i and its background one slot later. Material textures follow the
    // environments.
    inline constexpr uint32_t BRDF_SLOT = 1;
    inline constexpr uint32_t NOISE_SLOT = 2;
    inline constexpr uint32_t MATCAP_SLOT = 3;
    inline constexpr uint32_t FIRST_SHADOW_MAP_SLOT = 4;
    inline constexpr uint32_t SHADOW_MAP_SLOTS = 4;
    inline constexpr uint32_t FIRST_ENVIRONMENT_SLOT = FIRST_SHADOW_MAP_SLOT + SHADOW_MAP_SLOTS;
    inline constexpr uint32_t SLOTS_PER_ENVIRONMENT = 2;

    // Sampler slots. The panorama wraps around and clamps at the poles (prep::sample_equirect);
    // backgrounds read level 0 only. Shadow maps are read by gathers of nearest texels, with depth
    // 0 outside the map (shadows.h). Material samplers follow.
    inline constexpr uint32_t EQUIRECT_SAMPLER = 0;
    inline constexpr uint32_t CUBE_SAMPLER = 1;
    inline constexpr uint32_t TRILINEAR_CLAMP_SAMPLER = 2; // the specular levels, the BRDF table, the matcap
    inline constexpr uint32_t SHADOW_MAP_SAMPLER = 3;
    inline constexpr uint32_t FIRST_SCENE_SAMPLER = 4;

    struct UploadedEnvironment
    {
        TextureHandle specular; // none when the environment has no specular cube
        TextureHandle background;
        EnvironmentSource source = EnvironmentSource::None;
        float intensity = 1.0f;
        std::array<vec3, 9> irradiance = {}; // radiance SH, as prep stores them
        // The derived shadow light (prep::Environment): the direction toward it in the
        // environment's frame, and the radiance SH without it.
        vec3 light_direction = { 0.0f, 1.0f, 0.0f };
        std::array<vec3, 9> ambient = {};
    };

    class Environments
    {
      public:
        // Creates the fixed samplers.
        explicit Environments(Device &device);
        ~Environments();

        Environments(const Environments &) = delete;
        Environments &operator=(const Environments &) = delete;
        Environments(Environments &&) = delete;
        Environments &operator=(Environments &&) = delete;

        // Replaces the uploaded environments and BRDF table with the scene's.
        void upload(const prep::PreparedScene &scene);

        [[nodiscard]] static uint64_t bytes_needed(const prep::PreparedScene &scene);
        // The first bindless slot after the environments of `scene`.
        [[nodiscard]] static uint32_t slots_used(const prep::PreparedScene &scene);

        // The environment at `index`, or one with no source when the scene has none there.
        [[nodiscard]] const UploadedEnvironment &at(uint32_t index) const;
        [[nodiscard]] TextureHandle brdf_table() const { return m_brdf_table; }
        [[nodiscard]] uint64_t bytes() const { return m_bytes; }

        [[nodiscard]] static uint32_t specular_slot(uint32_t index)
        {
            return FIRST_ENVIRONMENT_SLOT + (SLOTS_PER_ENVIRONMENT * index);
        }
        [[nodiscard]] static uint32_t background_slot(uint32_t index) { return specular_slot(index) + 1; }

      private:
        void release();
        [[nodiscard]] TextureHandle
        upload_image(const prep::PreparedImage &image, TextureKind kind, uint32_t levels, const char *name);

        Device *m_device;
        std::vector<UploadedEnvironment> m_environments;
        UploadedEnvironment m_none;
        TextureHandle m_brdf_table;
        uint64_t m_bytes = 0;
    };
} // namespace render::gpu
