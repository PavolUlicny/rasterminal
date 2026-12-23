#pragma once

// Textures and materials as the kernels read them. scene/shade_inputs.cpp builds them at upload,
// and pointers stay valid until the next upload.

#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"

#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // What a kernel evaluates a material for, which decides the slots it reads: Lit every slot, Unlit
    // and Solid the few their style shows.
    enum class Purpose : uint8_t
    {
        Lit,
        Unlit,
        Solid,
    };

    // A 16384 texel image has 15 levels.
    inline constexpr uint32_t MAX_TEXTURE_LEVELS = 16;

    // An image read through a sampler. `words` holds every level's texels as 32-bit words, level
    // 0 first: one word per texel for RGBA8 (R in the low byte), two for RGBA16 and RGBA16F (R in
    // the low half of the first, B in the low half of the second), four for RGBA32F. Only RGBA8
    // has one more word after the last texel, for the sampler's paired read of a texel and its
    // right neighbor, which may touch that word but never samples it. Word indices stay below
    // 2^31.
    struct ShadeTexture
    {
        const int32_t *words = nullptr;
        prep::TexelFormat format = prep::TexelFormat::RGBA8;
        prep::Filter mag = prep::Filter::Linear;
        prep::Filter min = prep::Filter::Linear;
        prep::Filter mip = prep::Filter::Linear;
        prep::Wrap wrap_u = prep::Wrap::Repeat;
        prep::Wrap wrap_v = prep::Wrap::Repeat;
        float anisotropy = 1.0f; // the sampler's maximum ratio; 1 turns it off
        int32_t level_count = 0;
        int32_t width[MAX_TEXTURE_LEVELS] = {};
        int32_t height[MAX_TEXTURE_LEVELS] = {};
        int32_t first_texel[MAX_TEXTURE_LEVELS] = {}; // where each level starts, in texels
    };

    // The core material slots in the order ShadeMaterial::slots and ShadeInstance::uvs list them.
    enum class CoreSlot : uint8_t
    {
        BaseColor,
        Metallic,
        Roughness,
        Emissive,
        Normal,
        Occlusion,
        Specular,
        Glossiness,
    };
    inline constexpr size_t CORE_SLOTS = 8;

    // The texture slots of the shading layers' parameter blocks (prep::LAYERS), which follow the
    // core slots in ShadeMaterial::slots and ShadeInstance::uvs.
    enum class LayerSlot : uint8_t
    {
        Lightmap,
        Transmission,
        Thickness,
    };
    inline constexpr size_t LAYER_SLOTS = 3;
    inline constexpr size_t TEXTURE_SLOTS = CORE_SLOTS + LAYER_SLOTS;
    // The texture opacity reads (prep::OpacitySource) comes after them.
    inline constexpr size_t OPACITY_SLOT = TEXTURE_SLOTS;
    inline constexpr size_t SHADE_SLOTS = TEXTURE_SLOTS + 1;

    constexpr size_t slot_index(CoreSlot slot)
    {
        return static_cast<size_t>(slot);
    }

    constexpr size_t slot_index(LayerSlot slot)
    {
        return CORE_SLOTS + static_cast<size_t>(slot);
    }

    struct ShadeSlot
    {
        const ShadeTexture *texture = nullptr;                       // null when the slot has no texture
        float transform[6] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f }; // prep::TextureSlot::transform
        prep::Channel channel = prep::Channel::R;                    // scalar slots
        uint32_t uv_set = 0;                                         // prep::TextureSlot::uv_set
        float scale = 1.0f;                                          // the normal scale or the occlusion strength
    };

    // prep::Material as the kernels read it.
    struct ShadeMaterial
    {
        float base_color[3] = { 1.0f, 1.0f, 1.0f }; // linear; the diffuse color of specular-glossiness
        float metallic = 0.0f;
        float roughness = 1.0f; // 1 - glossiness for specular-glossiness
        float ior = 1.5f;
        float emissive[3] = {};                   // linear, strength applied
        float specular[3] = { 1.0f, 1.0f, 1.0f }; // F0 of specular-glossiness
        ShadeSlot slots[TEXTURE_SLOTS];
        uint32_t textured_slots = 0; // a bit at slot_index for each slot with a texture
        // Opacity (prep::Material): the factor times the source's channel, and the cutoff masked
        // draws keep pixels at or above. The opacity slot holds the source prep chose, the base
        // color texture with channel A or the opacity texture, and no texture for the factor alone.
        float opacity = 1.0f;
        float alpha_cutoff = 0.5f;
        ShadeSlot opacity_slot;
        uint32_t layer_mask = 0; // prep::Material::layer_mask
        // The transmission and volume layers' values, which their slots' channels scale: the
        // transmission factor, the thickness in mesh units, the attenuation distance in world units
        // (0 for infinity) and the attenuation color.
        float transmission = 0.0f;
        float thickness = 0.0f;
        float attenuation_distance = 0.0f;
        float attenuation_color[3] = { 1.0f, 1.0f, 1.0f };
        // Under prep::BlendMode::Transmission, how the material covers (prep::Material::coverage);
        // Opaque under the other modes.
        prep::AlphaClass coverage = prep::AlphaClass::Opaque;
        bool unlit = false;
        bool specular_glossiness = false;
        // The metallic and roughness slots read the same texels (a packed map): one sample
        // serves both.
        bool packed_metallic_roughness = false;
        // The occlusion slot reads those packed texels too (an occlusion-roughness-metallic map).
        bool packed_occlusion = false;
        // The specular slot's sRGB sample holds the glossiness in its alpha, which sRGB views
        // leave linear: one sample serves both.
        bool packed_specular_glossiness = false;
    };
} // namespace render::cpu
