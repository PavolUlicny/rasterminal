#pragma once

// A prepared scene's materials and their textures on the GPU: one bindless slot per image view
// (an RGBA8 image read both as sRGB and linear takes two), one sampler slot per prepared
// sampler, and the material records shade.slang reads.

#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/gpu/layer.h"

#include <array>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

namespace render::gpu
{
    // A texture use as shade.slang reads it. `image` is a bindless slot, NONE without a texture;
    // the rows are the slot's affine UV transform.
    struct MaterialSlot
    {
        uint32_t image = 0xFFFFFFFFU;
        uint32_t sampler = 0;
        uint32_t uv_set = 0;
        uint32_t channel = 0; // prep::Channel
        std::array<float, 4> u_row = { 1.0f, 0.0f, 0.0f, 0.0f };
        std::array<float, 4> v_row = { 0.0f, 1.0f, 0.0f, 0.0f };
    };

    // The metallic-roughness core of prep::Material.
    // TODO(4.2a): normal, occlusion, specular-glossiness and lightmap slots, and the unlit flag.
    struct MaterialRecord
    {
        std::array<float, 4> base_color = {};
        std::array<float, 4> emissive_ior = {}; // emissive, then ior
        std::array<float, 4> metallic_roughness = {};
        MaterialSlot base_color_texture;
        MaterialSlot metallic_texture;
        MaterialSlot roughness_texture;
        MaterialSlot emissive_texture;
    };

    // The device format of a material image (PLAN 5.11.2). RGBA8 keeps its bytes, in an sRGB
    // format when only sRGB reads need it. RGBA16 keeps its bits where the device filters
    // RGBA16Unorm linearly; everything else becomes RGBA16F.
    [[nodiscard]] Format texture_format(const prep::PreparedImage &image, const DeviceInfo &info);

    class SceneMaterials
    {
      public:
        explicit SceneMaterials(Device &device) : m_device(&device) {}
        ~SceneMaterials();

        SceneMaterials(const SceneMaterials &) = delete;
        SceneMaterials &operator=(const SceneMaterials &) = delete;
        SceneMaterials(SceneMaterials &&) = delete;
        SceneMaterials &operator=(SceneMaterials &&) = delete;

        // Replaces the textures, samplers and records with the scene's. Image views take slots
        // from `first_slot`. Throws std::runtime_error when the device has too few slots or a
        // texture is larger than it supports, and std::invalid_argument for references preparation
        // never makes. Advances `progress` once per mebibyte of texels.
        void upload(const prep::PreparedScene &scene, uint32_t first_slot, platform::Progress &progress);

        [[nodiscard]] static uint64_t progress_units(const prep::PreparedScene &scene);
        // Device bytes of the scene's textures and records.
        [[nodiscard]] static uint64_t bytes_needed(const prep::PreparedScene &scene);

        [[nodiscard]] BufferHandle records() const { return m_records; }
        [[nodiscard]] uint32_t count() const { return m_count; }
        [[nodiscard]] uint64_t bytes() const { return m_bytes; }

      private:
        // Bindless slots of an image's views, NONE for a view preparation did not ask for.
        struct ImageSlots
        {
            uint32_t srgb = 0xFFFFFFFFU;
            uint32_t linear = 0xFFFFFFFFU;
        };

        void release();
        [[nodiscard]] SamplerHandle sampler_for(const prep::Sampler &sampler);
        [[nodiscard]] MaterialSlot
        slot_of(const prep::PreparedScene &scene, const prep::TextureSlot &slot, bool srgb) const;

        Device *m_device;
        std::vector<TextureHandle> m_textures;
        std::vector<ImageSlots> m_image_slots;
        // Samplers live as long as the device, which cannot destroy them, so equal ones are shared
        // across uploads.
        std::map<std::tuple<Filter, Filter, Filter, Wrap, Wrap, float>, SamplerHandle> m_samplers;
        BufferHandle m_records;
        uint32_t m_count = 0;
        uint64_t m_bytes = 0;
    };
} // namespace render::gpu
