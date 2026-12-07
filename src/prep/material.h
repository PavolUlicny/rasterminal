#pragma once

// Materials as both backends consume them: every scene::Material resolved by preparation into
// one record of plain values, so no backend interprets shading models, fallbacks or channel
// conventions. GPU and CPU read the same fields; the GPU backend packs them into its own buffer
// layout.

#include "src/math/linalg.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>

namespace prep
{
    inline constexpr uint32_t NO_TEXTURE = UINT32_MAX;

    // The channel a scalar slot reads, after preparation resolved scene::Channel::Default to the
    // slot's own convention.
    enum class Channel : uint8_t
    {
        R,
        G,
        B,
        A,
        Luminance,
    };

    // One texture use. 32-bit fields only, so a layer's parameter block (below) is an array of
    // words.
    struct TextureSlot
    {
        uint32_t texture = NO_TEXTURE; // index into PreparedScene::textures
        // Index into PreparedPrimitive::uvs. Preparation fills that array per primitive so this
        // index reads the set the material asked for, set names resolved.
        uint32_t uv_set = 0;
        // Affine map on v-up texture coordinates: u' = t[0] u + t[1] v + t[2],
        // v' = t[3] u + t[4] v + t[5]. Preparation converts KHR_texture_transform's top-left
        // form into it.
        std::array<float, 6> transform = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
        uint32_t channel = static_cast<uint32_t>(Channel::R); // a Channel; scalar slots only
        float scale = 1.0f;                                   // normal scale, occlusion strength; 1 elsewhere

        [[nodiscard]] bool present() const noexcept { return texture != NO_TEXTURE; }
    };

    enum class AlphaClass : uint8_t
    {
        Opaque,
        Mask,
        Blend,
    };

    // How a blend-class fragment combines with what lies behind it (PLAN 5.9).
    enum class BlendMode : uint8_t
    {
        Blend,
        Additive,
        Multiply,
    };

    // Where opacity comes from: always `opacity` times one source, chosen by preparation from
    // the shading model (scene/material.h).
    enum class OpacitySource : uint8_t
    {
        Factor,        // the factor alone
        ColorAlpha,    // times the base color texture's alpha
        OpacityTexture // times `opacity_texture` through its channel
    };

    // Optional shading layers (PLAN 5.4.5). The order here is the order their hooks run in, on
    // both backends. A material's layer mask has bit `1 << layer`.
    enum class Layer : uint8_t
    {
        Lightmap,
    };

    // Which hooks a layer has. A layer may have several.
    struct Hooks
    {
        bool surface = false; // modify the surface before lighting
        bool lobe = false;    // add a lobe per light and for the environment
        bool result = false;  // modify the lit result
    };

    // Baked lighting multiplies the lit result (scene::Material::lightmap_texture).
    struct LightmapParams
    {
        TextureSlot texture; // sRGB
    };

    struct LayerInfo
    {
        Layer layer;
        std::string_view name;
        uint32_t words; // size of the parameter block in the layer table, in 32-bit words
        Hooks hooks;
    };

    template <class Params> constexpr uint32_t block_words()
    {
        static_assert(std::is_trivially_copyable_v<Params> && sizeof(Params) % 4 == 0);
        return sizeof(Params) / 4;
    }

    // One row per layer, in Layer order. Adding a layer is a Layer value, its parameter block, a
    // row here, and its hooks in src/render/shaders/layers/ and the CPU shading table.
    inline constexpr std::array LAYERS = {
        LayerInfo{ Layer::Lightmap, "lightmap", block_words<LightmapParams>(), Hooks{ .result = true } },
    };

    static_assert(
        []
        {
            for (size_t i = 0; i < LAYERS.size(); ++i)
            {
                if (static_cast<size_t>(LAYERS[i].layer) != i)
                {
                    return false;
                }
            }
            return LAYERS.size() <= 32;
        }(),
        "LAYERS must list every Layer in order, and a mask holds 32"
    );

    struct Material
    {
        vec4 base_color = { 1.0f, 1.0f, 1.0f, 1.0f }; // linear; alpha is the opacity factor
        float metallic = 0.0f;
        float roughness = 1.0f;
        vec3 emissive = { 0.0f, 0.0f, 0.0f }; // linear, emissive strength applied
        float ior = 1.5f;
        float alpha_cutoff = 0.5f;
        AlphaClass alpha_class = AlphaClass::Opaque;
        BlendMode blend_mode = BlendMode::Blend;
        OpacitySource opacity_source = OpacitySource::Factor;
        bool double_sided = true; // unstated sidedness is double-sided (OPTIONS.md, --cull)
        bool unlit = false;
        // Specular-glossiness: base_color holds the diffuse color, `specular` is F0 and
        // roughness is 1 - glossiness; metallic stays 0.
        bool specular_glossiness = false;
        vec3 specular = { 1.0f, 1.0f, 1.0f };

        TextureSlot base_color_texture; // sRGB; alpha feeds opacity under ColorAlpha
        // Packed metallic-roughness maps put the same texture in both slots, B and G.
        TextureSlot metallic_texture;
        TextureSlot roughness_texture;
        TextureSlot normal_texture;    // tangent space; scale is the normal scale
        TextureSlot occlusion_texture; // scale is the strength
        TextureSlot emissive_texture;  // sRGB
        TextureSlot opacity_texture;
        TextureSlot specular_texture;   // sRGB, specular-glossiness only
        TextureSlot glossiness_texture; // specular-glossiness only, usually A of specular_texture

        uint32_t layer_mask = 0;
        uint32_t layer_offset = 0; // first word of this material's blocks in the layer table
    };

    [[nodiscard]] constexpr bool has_layer(const Material &material, Layer layer) noexcept
    {
        return (material.layer_mask & (1u << static_cast<uint32_t>(layer))) != 0;
    }

    // A material's parameter block for `layer`, empty when the material does not have it. The
    // blocks of the layers in the mask follow each other from layer_offset, in Layer order.
    [[nodiscard]] inline std::span<const uint32_t>
    layer_block(const Material &material, std::span<const uint32_t> table, Layer layer) noexcept
    {
        if (!has_layer(material, layer))
        {
            return {};
        }
        uint32_t offset = material.layer_offset;
        for (const LayerInfo &info : LAYERS)
        {
            if (info.layer == layer)
            {
                break;
            }
            if (has_layer(material, info.layer))
            {
                offset += info.words;
            }
        }
        return table.subspan(offset, LAYERS[static_cast<size_t>(layer)].words);
    }
} // namespace prep
