#pragma once

// A prepared scene's environments on the GPU: each one's specular cube with its prefiltered levels,
// its equirectangular background, and its SH irradiance, plus the split-sum BRDF table. The fixed
// samplers that read them take the first sampler slots.

#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/gpu/layer.h"

#include <array>
#include <cstdint>
#include <vector>

namespace platform
{
    class Progress;
} // namespace platform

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

    // Sampler slots. The panorama wraps around and clamps at the poles (prep::sample_equirect), and
    // a cube shown as the background reads level 0 only. Shadow maps are read by gathers of nearest texels, with depth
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
        uint32_t background_height = 0; // of the background's largest uploaded level
        EnvironmentSource source = EnvironmentSource::None;
        float intensity = 1.0f;
        std::array<vec3, 9> irradiance = {}; // radiance SH, as prep stores them
        // The derived shadow light (prep::Environment): the direction toward it in the
        // environment's frame, and the radiance SH without it.
        vec3 light_direction = { 0.0f, 1.0f, 0.0f };
        std::array<vec3, 9> ambient = {};
    };

    // The levels each environment's background uploads.
    struct EnvironmentPlan
    {
        std::vector<uint32_t> first_levels;
        uint64_t background_bytes = 0;
        uint64_t bytes = 0;   // the backgrounds, the specular cubes and the BRDF table
        bool smallest = true; // no background has a level left to skip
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

        // Replaces the uploaded environments and BRDF table with the scene's, each background with the
        // levels `plan` names. Advances `progress` once per mebibyte of uploaded texels and once more at the
        // end, so a small scene still has a unit. Throws std::invalid_argument for a plan for another scene.
        void upload(const prep::PreparedScene &scene, const EnvironmentPlan &plan, platform::Progress &progress);

        // Destroys what the last upload made.
        void release();

        // Backgrounds without their first `dropped` levels nor those larger than `max_texture_size`,
        // but always with their last.
        [[nodiscard]] static EnvironmentPlan
        plan(const prep::PreparedScene &scene, uint32_t max_texture_size, uint32_t dropped);
        [[nodiscard]] static uint64_t progress_units(const EnvironmentPlan &plan);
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
        [[nodiscard]] TextureHandle upload_image(
            const prep::PreparedImage &image,
            TextureKind kind,
            uint32_t levels,
            const char *name,
            platform::Progress &progress
        );
        [[nodiscard]] TextureHandle
        upload_panorama(const prep::Panorama &panorama, uint32_t first, platform::Progress &progress);
        // Adds to bytes(), and to `progress` the mebibytes that completes.
        void count_uploaded(uint64_t bytes, platform::Progress &progress);

        Device *m_device;
        std::vector<UploadedEnvironment> m_environments;
        UploadedEnvironment m_none;
        TextureHandle m_brdf_table;
        uint64_t m_bytes = 0;
    };
} // namespace render::gpu
