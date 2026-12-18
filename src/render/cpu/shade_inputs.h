#pragma once

// What the CPU shading kernels read (shading.h), built outside the per-ISA objects: the scene's
// textures, materials and environments converted at upload, and the frame's instances and lights
// converted per frame.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shading.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace platform
{
    class Progress;
    class ThreadPool;
} // namespace platform

namespace render::cpu
{
    // An environment converted for the kernels. `view` points into `cube`, so the struct moves
    // but does not copy, and into the prepared environment's background, which must outlive it.
    struct ConvertedEnvironment
    {
        // Allocated uninitialized, so the pool's rows first touch its pages.
        std::unique_ptr<float[]> cube;
        size_t floats = 0;
        ShadeEnvironment view;

        ConvertedEnvironment() = default;
        ~ConvertedEnvironment() = default;
        ConvertedEnvironment(const ConvertedEnvironment &) = delete;
        ConvertedEnvironment &operator=(const ConvertedEnvironment &) = delete;
        ConvertedEnvironment(ConvertedEnvironment &&) noexcept = default;
        ConvertedEnvironment &operator=(ConvertedEnvironment &&) noexcept = default;
    };

    // The specular cube of `environment` with its borders in float, its irradiance, and its
    // equirectangular background in place. The pool runs rows of the cube, and null runs them on
    // the caller; the floats do not depend on it. Throws std::invalid_argument for a specular cube
    // neither RGBA16F nor RGBA32F, or a background that is not RGBA16F or whose level 0 lies past
    // its texels.
    [[nodiscard]] ConvertedEnvironment
    convert_environment(const prep::Environment &environment, platform::ThreadPool *pool);

    // The bytes convert_environment allocates for `environment`.
    [[nodiscard]] uint64_t converted_environment_bytes(const prep::Environment &environment);

    class ShadeScene
    {
      public:
        // Converts what the kernels read of `scene`: the materials, the environments and the
        // BRDF table, on `pool`. The images the material slots use and the primitives' streams
        // are read in place, so `scene` must stay alive and unchanged while frames render. Throws
        // std::runtime_error when the conversion needs more than `budget` bytes, before
        // allocating it, and std::out_of_range for a material naming a texture, a layer or layer
        // blocks, a texture naming an image or sampler, a slot naming a channel the scene does not
        // have, a layer block without its texture, or an image whose levels or RGBA8 tail lie past
        // its texels.
        void upload(
            const prep::PreparedScene &scene, uint64_t budget, platform::ThreadPool &pool, platform::Progress &progress
        );

        // What the converted data takes.
        [[nodiscard]] uint64_t bytes() const { return m_bytes; }

        [[nodiscard]] const std::vector<ShadeMaterial> &materials() const { return m_materials; }
        // The materials with every texture slot empty, which frames with textures off shade with,
        // once build_untextured has run; upload frees them.
        [[nodiscard]] const std::vector<ShadeMaterial> &untextured_materials() const { return m_untextured; }
        void build_untextured();
        // Null for an index past the scene's environments.
        [[nodiscard]] const ShadeEnvironment *environment(uint32_t index) const;
        [[nodiscard]] const float *brdf_table() const { return m_brdf.data(); }
        [[nodiscard]] int32_t brdf_size() const { return m_brdf_size; }
        // Linear values of the 256 8-bit sRGB codes.
        [[nodiscard]] const float *srgb_table() const { return m_srgb.data(); }

      private:
        std::vector<ShadeTexture> m_textures; // per scene texture
        std::vector<ShadeMaterial> m_materials;
        std::vector<ShadeMaterial> m_untextured;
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
        // end rejects, so that both can run at once. The shadow maps have no depth until
        // attach_shadow_depth gives it, nor the Solid matcap a matcap. A frame with textures off
        // needs ShadeScene::build_untextured first, and throws std::logic_error without it.
        [[nodiscard]] ShadeFrame build(
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            const ShadeScene &shade,
            const Background &background,
            platform::ThreadPool &pool
        );

        // Points the last build's shadow map `map` at its rendered depth.
        void attach_shadow_depth(size_t map, const float *depth) { m_shadow_maps.at(map).depth = depth; }

      private:
        static constexpr uint32_t NO_DRAW = 0xFFFFFFFFU;

        std::vector<uint8_t> m_draw_shades; // per draw, whether its instances shade with it
        std::vector<uint32_t> m_draw_of;    // per instance, the draw it shades with or NO_DRAW
        std::vector<ShadeInstance> m_instances;
        std::vector<ShadeLight> m_lights;
        std::vector<ShadeShadowMap> m_shadow_maps;
        std::vector<float> m_solid_colors; // ShadeFrame::solid_colors, freed outside Solid frames
        std::array<vec3, 4> m_ground_corners{};
        ShadeInstance m_ground;
    };

    // The Solid style's matcap (ShadeFrame::matcap) as `kernels` computes it, each value rounded to
    // the nearest half float, ties to even, as the GPU stores it.
    [[nodiscard]] std::vector<float> matcap_image(const Kernels &kernels);

    // The AO planes (AoFrame) and the final codes of the tiles in flight, which exist only while
    // frames render with AO.
    class AoTargets
    {
      public:
        // Fits the planes to `frame`'s render size in rows of `tiles_x` tiles and the final codes
        // to `slots` tiles, and returns what the kernels read for `slices` (1 to AO_MAX_SLICES)
        // slices of `steps` steps. Throws std::invalid_argument for other slice counts.
        [[nodiscard]] AoFrame
        fit(const frame::FrameDesc &frame, uint32_t tiles_x, size_t slots, uint32_t slices, uint32_t steps);

        // TILE_PIXELS final codes for the tile pool slot `slot` works on.
        [[nodiscard]] uint8_t *codes(size_t slot) { return m_codes.data() + (slot * TILE_PIXELS); }

        // Frees everything it holds.
        void release();

        // What the planes, the codes and the direction table have allocated.
        [[nodiscard]] size_t capacity_bytes() const;

      private:
        std::vector<float> m_depth;
        std::vector<uint32_t> m_normal;
        std::vector<uint8_t> m_raw;
        std::vector<uint8_t> m_codes;
        size_t m_stride = 0;
        uint32_t m_height = 0;
        // ao_directions(m_slices), kept between frames.
        std::vector<std::array<float, 2>> m_directions;
        uint32_t m_slices = 0;
    };
} // namespace render::cpu
