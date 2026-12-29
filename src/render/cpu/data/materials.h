#pragma once

// Textures and materials as the kernels read them. scene/shade_inputs.cpp builds them at upload, and between
// frames writes the materials that an animation changes. Pointers stay valid until the next upload.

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
        Count
    };
    inline constexpr size_t PURPOSES = static_cast<size_t>(Purpose::Count);

    // A 16384 texel image has 15 levels.
    inline constexpr uint32_t MAX_TEXTURE_LEVELS = 16;

    // An image read through a sampler. `words` holds every level's texels as 32-bit words, level
    // 0 first: one word per texel for RGBA8, two for RGBA16 and RGBA16F, four for RGBA32F, with the
    // channels in the order R, G, B, A in memory. Only RGBA8 has one more word after the last
    // texel, for the sampler's paired read of a texel and its right neighbor, which may touch that
    // word but never samples it. Word indices stay below 2^31.
    struct ShadeTexture
    {
        const int32_t *words = nullptr;
        prep::TexelFormat format = prep::TexelFormat::RGBA8;
        prep::Sampler sampler; // its anisotropy is at least 1
        int32_t level_count = 0;
        int32_t width[MAX_TEXTURE_LEVELS] = {};
        int32_t height[MAX_TEXTURE_LEVELS] = {};
        int32_t first_texel[MAX_TEXTURE_LEVELS] = {}; // where each level starts, in texels
    };

    // The core material slots, in the order a program numbers them.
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
        Count
    };
    inline constexpr size_t CORE_SLOTS = static_cast<size_t>(CoreSlot::Count);

    // The texture slots of the shading layers' parameter blocks (prep::LAYERS), which follow the
    // core slots.
    enum class LayerSlot : uint8_t
    {
        SpecularColor, // before the weight, whose alpha can then share its texel
        SpecularWeight,
        Iridescence,
        IridescenceThickness,
        AnisotropyDirection, // before the strength, for the same reason
        AnisotropyStrength,
        DiffuseRoughness,
        Transmission,
        Thickness,
        DiffuseTransmissionColor, // before the factor, whose alpha can then share its texel
        DiffuseTransmission,
        SheenColor, // before the roughness, for the same reason
        SheenRoughness,
        Clearcoat,
        ClearcoatRoughness,
        ClearcoatNormal,
        Lightmap,
        Count
    };
    inline constexpr size_t LAYER_SLOTS = static_cast<size_t>(LayerSlot::Count);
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

    // How a slot's texels are read.
    enum class SlotKind : uint8_t
    {
        Color,     // three channels, decoded from sRGB
        Direction, // three channels as they are, in the frame of the surface's tangents
        Channel,   // the one that prep::TextureSlot names
    };

    // The switches name every slot, so the compiler warns about a new one without a kind.
    constexpr SlotKind slot_kind(CoreSlot slot)
    {
        switch (slot)
        {
        case CoreSlot::BaseColor:
        case CoreSlot::Emissive:
        case CoreSlot::Specular:
            return SlotKind::Color;
        case CoreSlot::Normal:
            return SlotKind::Direction;
        case CoreSlot::Metallic:
        case CoreSlot::Roughness:
        case CoreSlot::Occlusion:
        case CoreSlot::Glossiness:
        case CoreSlot::Count:
            break;
        }
        return SlotKind::Channel;
    }

    constexpr SlotKind slot_kind(LayerSlot slot)
    {
        switch (slot)
        {
        case LayerSlot::SpecularColor:
        case LayerSlot::DiffuseTransmissionColor:
        case LayerSlot::SheenColor:
        case LayerSlot::Lightmap:
            return SlotKind::Color;
        case LayerSlot::AnisotropyDirection:
        case LayerSlot::ClearcoatNormal:
            return SlotKind::Direction;
        case LayerSlot::SpecularWeight:
        case LayerSlot::Iridescence:
        case LayerSlot::IridescenceThickness:
        case LayerSlot::AnisotropyStrength:
        case LayerSlot::DiffuseRoughness:
        case LayerSlot::Transmission:
        case LayerSlot::Thickness:
        case LayerSlot::DiffuseTransmission:
        case LayerSlot::SheenRoughness:
        case LayerSlot::Clearcoat:
        case LayerSlot::ClearcoatRoughness:
        case LayerSlot::Count:
            break;
        }
        return SlotKind::Channel;
    }

    // A material's values in rows of four, so that lanes showing different materials load a row at
    // a time.
    enum class ValueRow : uint8_t
    {
        BaseColorMetallic,   // linear; the diffuse color of specular-glossiness, whose metallic is 0
        EmissiveRoughness,   // linear, strength applied; 1 - glossiness for specular-glossiness
        IorScales,           // ior, normal scale, occlusion strength, opacity
        Specular,            // F0 of specular-glossiness or the specular layer, and the layer's weight
        Iridescence,         // factor, the film's ior, its least and largest thickness in nanometers
        Anisotropy,          // strength, the direction's cosine and sine, scene::AnisotropyRule
        Attenuation,         // the volume's color and distance in world units, 0 for infinity
        LayerScalars,        // the volume's thickness in mesh units, transmission factor, dispersion, diffuse roughness
        DiffuseTransmission, // linear color, factor
        Sheen,               // linear color, roughness
        Clearcoat,           // factor, roughness, F0, normal scale
        ClearcoatColor,      // linear
        Count
    };
    inline constexpr size_t VALUE_ROWS = static_cast<size_t>(ValueRow::Count);

    struct MaterialValues
    {
        float rows[VALUE_ROWS][4] = {};
    };

    // Textures read with one footprint: the same coordinates, sampler state, texel format and mip
    // sizes, so one set of texel positions and weights serves them all.
    struct TexelGroup
    {
        uint8_t first = 0; // its texels, numbered as ShadeProgram::texel_of does
        uint8_t count = 0;
        // Set for one RGBA8 texel of which every slot reads `channel` alone: the other channels
        // are not filtered.
        bool one_channel = false;
        prep::Channel channel = prep::Channel::R;
        prep::TexelFormat format = prep::TexelFormat::RGBA8;
        prep::Sampler sampler;
        uint32_t slots = 0;      // a bit per slot its texels serve
        uint32_t uv_set = 0;     // indexes ShadeInstance::uvs
        float transform[6] = {}; // prep::TextureSlot::transform

        bool operator==(const TexelGroup &) const = default;
    };

    inline constexpr uint8_t NO_TEXEL = 0xFF;

    // What a program reads of the triangle besides its edge functions and texture coordinates.
    inline constexpr uint32_t NEEDS_NORMALS = 1; // and positions
    inline constexpr uint32_t NEEDS_TANGENTS = 2;
    inline constexpr uint32_t NEEDS_COLORS = 4;

    // How a material evaluates for a purpose, without its values. Materials that share a program can
    // shade in one vector.
    struct ShadeProgram
    {
        bool unlit = false;
        bool multiply = false; // its fragments show the unlit base color (prep::BlendMode::Multiply)
        bool specular_glossiness = false;
        bool transmits = false; // its fragments blend as prep::BlendMode::Transmission
        // How a program that transmits covers; Opaque in the others.
        prep::AlphaClass coverage = prep::AlphaClass::Opaque;
        uint32_t layer_mask = 0; // prep::Material::layer_mask
        uint32_t needs = 0;
        // Each group's texels follow the last group's. A slot that shares another's texture takes
        // the same texel, and one without a texture NO_TEXEL.
        uint8_t groups = 0;
        uint8_t texels = 0;
        uint8_t texel_of[SHADE_SLOTS] = {};
        prep::Channel channel[SHADE_SLOTS] = {}; // R in the slots that read a color
        uint32_t decode = 0;                     // a bit per texel decoded from sRGB
        TexelGroup group[SHADE_SLOTS];
        // The number plus 1 of a material with a texture that is not RGBA8, which shares no vector with
        // other materials, else 0.
        uint32_t only = 0;

        bool operator==(const ShadeProgram &) const = default;
    };

    // The size of a group's textures in one material.
    struct GroupSize
    {
        float width = 0.0f; // of level 0
        float height = 0.0f;
        int32_t last_level = 0;
        const ShadeTexture *levels = nullptr; // any of its textures, for the other levels
    };

    // The program a material evaluates with for one purpose, and where its entries start in
    // ScenePart::group_sizes, one per group, and ScenePart::texels, one per texel.
    struct MaterialBinding
    {
        uint32_t program = 0;
        uint32_t sizes = 0;
        uint32_t texels = 0;
    };

    // What the mask test reads: the factor times the source's channel, which keeps a pixel at or
    // above the cutoff.
    struct OpacityRead
    {
        const ShadeTexture *texture = nullptr; // null for the factor alone
        float transform[6] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
        uint32_t uv_set = 0; // indexes ShadeInstance::uvs
        prep::Channel channel = prep::Channel::A;
        float factor = 1.0f;
        float cutoff = 0.5f;
    };

    // prep::Material as the kernels read it.
    struct ShadeMaterial
    {
        MaterialValues values;
        MaterialBinding binding[PURPOSES]; // by Purpose
        OpacityRead opacity;
    };
} // namespace render::cpu
