#pragma once

// What the CPU shading kernels read (shading.h), built outside the per-ISA objects: the scene's
// textures, materials and environments converted at upload, and the frame's instances and lights
// converted per frame.

#include "src/frame/frame_desc.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/cpu/shading.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace platform
{
    class Progress;
    class ThreadPool;
} // namespace platform

namespace render::cpu
{
    // An environment converted for the kernels. `view` points into the vectors, so the struct
    // moves but does not copy.
    struct ConvertedEnvironment
    {
        std::vector<float> cube;
        std::vector<float> equirect;
        ShadeEnvironment view;

        ConvertedEnvironment() = default;
        ~ConvertedEnvironment() = default;
        ConvertedEnvironment(const ConvertedEnvironment &) = delete;
        ConvertedEnvironment &operator=(const ConvertedEnvironment &) = delete;
        ConvertedEnvironment(ConvertedEnvironment &&) noexcept = default;
        ConvertedEnvironment &operator=(ConvertedEnvironment &&) noexcept = default;
    };

    // The specular cube with its borders, the equirectangular background and the irradiance of
    // `environment`, in float. Throws std::invalid_argument for texel formats other than RGBA16F
    // and RGBA32F.
    [[nodiscard]] ConvertedEnvironment convert_environment(const prep::Environment &environment);

    // The bytes convert_environment allocates for `environment`.
    [[nodiscard]] uint64_t converted_environment_bytes(const prep::Environment &environment);

    class ShadeScene
    {
      public:
        // Converts what the kernels read of `scene`: the images the core material slots use, the
        // materials, the environments and the BRDF table, on `pool`. Throws std::runtime_error
        // when that needs more than `budget` bytes, before allocating it, and std::out_of_range
        // for a material naming a texture, a texture naming an image or sampler, or a slot naming
        // a channel the scene does not have.
        void upload(
            const prep::PreparedScene &scene, uint64_t budget, platform::ThreadPool &pool, platform::Progress &progress
        );

        // What the converted data takes.
        [[nodiscard]] uint64_t bytes() const { return m_bytes; }

        [[nodiscard]] const std::vector<ShadeMaterial> &materials() const { return m_materials; }
        // Null for an index past the scene's environments.
        [[nodiscard]] const ShadeEnvironment *environment(uint32_t index) const;
        [[nodiscard]] const float *brdf_table() const { return m_brdf.data(); }
        [[nodiscard]] int32_t brdf_size() const { return m_brdf_size; }
        // Linear values of the 256 8-bit sRGB codes.
        [[nodiscard]] const float *srgb_table() const { return m_srgb.data(); }

      private:
        std::vector<std::vector<int32_t>> m_images; // per scene image; empty when no slot reads it
        std::vector<ShadeTexture> m_textures;       // per scene texture
        std::vector<ShadeMaterial> m_materials;
        std::vector<ConvertedEnvironment> m_environments;
        std::vector<float> m_brdf;
        int32_t m_brdf_size = 0;
        std::array<float, 256> m_srgb{};
        uint64_t m_bytes = 0;
    };

    // The per-frame tables of ShadeFrame.
    class ShadeFrameTables
    {
      public:
        // The shading inputs of `frame` over `shade`, the conversion of `scene`, with the
        // per-draw and per-instance work on `pool`. Throws std::out_of_range for a draw the front
        // end bins that names a material the scene does not have; it skips the draws the front
        // end rejects, so that both can run at once.
        [[nodiscard]] ShadeFrame build(
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            const ShadeScene &shade,
            const Background &background,
            platform::ThreadPool &pool
        );

      private:
        static constexpr uint32_t NO_DRAW = 0xFFFFFFFFU;

        std::vector<uint8_t> m_draw_shades; // per draw, whether its instances shade with it
        std::vector<uint32_t> m_draw_of;    // per instance, the draw it shades with or NO_DRAW
        std::vector<ShadeInstance> m_instances;
        std::vector<ShadeLight> m_lights;
    };
} // namespace render::cpu
