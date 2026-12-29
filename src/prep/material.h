#pragma once

// Materials as both backends consume them: every scene::Material resolved by preparation into
// one record of plain values, so no backend interprets shading models, fallbacks or channel
// conventions. GPU and CPU read the same fields; the GPU backend packs them into its own buffer
// layout.

#include "src/math/linalg.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>

namespace prep
{
    inline constexpr uint32_t NO_TEXTURE = UINT32_MAX;

    // TextureSlot::uv_set is below this.
    inline constexpr size_t MAX_UV_SETS = 16;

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

        bool operator==(const TextureSlot &) const = default;
    };

    enum class AlphaClass : uint8_t
    {
        Opaque,
        Mask,
        Blend,
    };

    // How a blend-class fragment combines with what lies behind it. Transmission lets the
    // background through tinted, and refracted where the material has volume or roughness
    // (KHR_materials_transmission); its coverage is Material::coverage.
    enum class BlendMode : uint8_t
    {
        Blend,
        Additive,
        Multiply,
        Transmission,
    };

    // Where opacity comes from: always `opacity` times one source, chosen by preparation from
    // the shading model (scene/material.h).
    enum class OpacitySource : uint8_t
    {
        Factor,        // the factor alone
        ColorAlpha,    // times the base color texture's alpha
        OpacityTexture // times `opacity_texture` through its channel
    };

    // Optional shading layers. The order here is the order their hooks run in, on both
    // backends. A material's layer mask has bit `1 << layer`.
    enum class Layer : uint8_t
    {
        Specular,
        Iridescence,
        Anisotropy,
        DiffuseRoughness,
        Transmission,
        Volume,
        Dispersion,
        DiffuseTransmission,
        Sheen,
        Clearcoat,
        Lightmap,
    };

    // Which hooks a layer has. A layer may have several.
    struct Hooks
    {
        bool surface = false; // modify the surface before lighting
        bool lobe = false;    // add light per punctual light
        bool image = false;   // add light from the environment
        bool result = false;  // modify the lit result

        friend constexpr bool operator==(const Hooks &, const Hooks &) = default;
    };

    // KHR_materials_specular: how strongly and in what color the dielectric reflects, present only where
    // that differs from what the ior says.
    struct SpecularParams
    {
        TextureSlot color_texture;                         // sRGB
        TextureSlot weight_texture;                        // channel A
        std::array<float, 3> f0 = { 0.04f, 0.04f, 0.04f }; // the ior's times the color, which may pass 1
        float weight = 1.0f;
    };

    // KHR_materials_iridescence: a thin film over the dielectric and the metal, present only with a factor and a
    // thickness above 0.
    struct IridescenceParams
    {
        TextureSlot factor_texture;    // channel R
        TextureSlot thickness_texture; // channel G
        float factor = 0.0f;
        float ior = 1.3f; // at least 1
        // In nanometers, where the thickness texture is 0 and where it is 1 or absent. Either may be the larger.
        float thickness_min = 100.0f;
        float thickness_max = 400.0f;
    };

    // KHR_materials_anisotropy: a specular lobe stretched along a direction in the surface, present only with a
    // strength above 0.
    struct AnisotropyParams
    {
        TextureSlot texture; // the strength in its channel, and the direction in R and G where directed
        float strength = 0.0f;
        // The direction in the frame of the tangents, which turns the texture's.
        float cosine = 1.0f;
        float sine = 0.0f;
        uint32_t rule = 0;     // a scene::AnisotropyRule
        uint32_t directed = 0; // 1 where the texture holds a direction
    };

    // A rough diffuse lobe in place of the Lambertian one, present only with a roughness above 0.
    struct DiffuseRoughnessParams
    {
        TextureSlot texture; // channel R
        float roughness = 0.0f;
    };

    // KHR_materials_transmission: the fraction of light the surface lets through.
    struct TransmissionParams
    {
        TextureSlot texture; // channel R
        float factor = 0.0f;
    };

    // KHR_materials_volume: the medium behind the surface, present only with a thickness above 0 and a kind of
    // transmission.
    struct VolumeParams
    {
        TextureSlot thickness_texture; // channel G
        float thickness = 0.0f;        // mesh units
        // World units; 0 stands for infinity, which attenuates nothing.
        float attenuation_distance = 0.0f;
        std::array<float, 3> attenuation_color = { 1.0f, 1.0f, 1.0f }; // linear, in [0, 1]
    };

    // KHR_materials_dispersion: how strongly the volume splits light into colors, present only above 0 where the
    // material refracts, with a volume and an ior above 1.
    struct DispersionParams
    {
        float dispersion = 0.0f; // 20 over the Abbe number
    };

    // KHR_materials_diffuse_transmission: the share of the diffuse light that goes through to the other side,
    // present only with a factor above 0.
    struct DiffuseTransmissionParams
    {
        TextureSlot color_texture;                         // sRGB
        TextureSlot factor_texture;                        // channel A
        std::array<float, 3> color = { 1.0f, 1.0f, 1.0f }; // linear, in [0, 1]
        float factor = 0.0f;
    };

    // KHR_materials_sheen: a layer of fibers over the material and under its coat, present only with a color
    // that is not black.
    struct SheenParams
    {
        TextureSlot color_texture;                         // sRGB
        TextureSlot roughness_texture;                     // channel A
        std::array<float, 3> color = { 0.0f, 0.0f, 0.0f }; // linear, in [0, 1]
        float roughness = 0.0f;
    };

    // KHR_materials_clearcoat: a thin dielectric layer over everything above, present only with a factor
    // above 0.
    struct ClearcoatParams
    {
        TextureSlot factor_texture;    // channel R
        TextureSlot roughness_texture; // channel G
        // Tangent space; scale is the normal scale. Without it the coat follows the surface, not the base's
        // normal map.
        TextureSlot normal_texture;
        float factor = 0.0f;
        float roughness = 0.0f;
        float f0 = 0.04f;
        std::array<float, 3> color = { 1.0f, 1.0f, 1.0f }; // linear, in [0, 1]: tints what lies under it
    };

    // Baked lighting multiplies the lit result (scene::Material::lightmap_texture). It is the last
    // layer, so it darkens what every other one adds.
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
        LayerInfo{ Layer::Specular, "specular", block_words<SpecularParams>(), Hooks{ .surface = true } },
        LayerInfo{ Layer::Iridescence, "iridescence", block_words<IridescenceParams>(), Hooks{ .surface = true } },
        LayerInfo{ Layer::Anisotropy, "anisotropy", block_words<AnisotropyParams>(), Hooks{ .surface = true } },
        LayerInfo{ Layer::DiffuseRoughness, "diffuse roughness", block_words<DiffuseRoughnessParams>(),
                   Hooks{ .surface = true } },
        LayerInfo{ Layer::Transmission, "transmission", block_words<TransmissionParams>(),
                   Hooks{ .surface = true, .lobe = true } },
        LayerInfo{ Layer::Volume, "volume", block_words<VolumeParams>(), Hooks{ .surface = true } },
        LayerInfo{ Layer::Dispersion, "dispersion", block_words<DispersionParams>(), Hooks{ .surface = true } },
        LayerInfo{ Layer::DiffuseTransmission, "diffuse transmission", block_words<DiffuseTransmissionParams>(),
                   Hooks{ .surface = true, .lobe = true, .result = true } },
        LayerInfo{ Layer::Sheen, "sheen", block_words<SheenParams>(),
                   Hooks{ .surface = true, .lobe = true, .result = true } },
        LayerInfo{ Layer::Clearcoat, "clearcoat", block_words<ClearcoatParams>(),
                   Hooks{ .surface = true, .lobe = true, .image = true, .result = true } },
        LayerInfo{ Layer::Lightmap, "lightmap", block_words<LightmapParams>(), Hooks{ .result = true } },
    };

    constexpr bool layers_in_order()
    {
        for (size_t i = 0; i < LAYERS.size(); ++i)
        {
            if (static_cast<size_t>(LAYERS[i].layer) != i)
            {
                return false;
            }
        }
        return LAYERS.size() <= 32;
    }
    static_assert(layers_in_order(), "LAYERS must list every Layer in order, and a mask holds 32");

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
        // Under BlendMode::Transmission, how the authored alpha covers the surface: Opaque fully,
        // Mask through alpha_cutoff, Blend by the opacity. alpha_class is then Blend.
        AlphaClass coverage = AlphaClass::Opaque;
        OpacitySource opacity_source = OpacitySource::Factor;
        bool double_sided = true; // unstated sidedness is double-sided, see --cull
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

        bool operator==(const Material &) const = default;
    };

    // What the backends size and skip transmission work by, over every material of the scene
    // (variants can switch any of them in).
    struct TransmissionFacts
    {
        bool present = false;    // some material has BlendMode::Transmission
        bool volume = false;     // and some of those the Volume layer
        bool dispersion = false; // and some of those the Dispersion layer
        // The largest backdrop blur, roughness * clamp(2 ior - 2, 0, 1), with the roughness
        // before shading's floor and at its material's largest roughness texel.
        float max_blur = 0.0f;
        // The same without the texel, for frames with textures off.
        float max_untextured_blur = 0.0f;

        [[nodiscard]] float blur(bool textures) const noexcept { return textures ? max_blur : max_untextured_blur; }

        [[nodiscard]] bool can_refract() const noexcept
        {
            return volume || max_blur > 0.0f || max_untextured_blur > 0.0f;
        }
    };

    [[nodiscard]] constexpr bool has_layer(const Material &material, Layer layer) noexcept
    {
        return (material.layer_mask & (1u << static_cast<uint32_t>(layer))) != 0;
    }

    // What of a material decides how its draws rasterize, cull, blend and cast shadows.
    struct DrawTraits
    {
        AlphaClass alpha_class = AlphaClass::Opaque;
        AlphaClass coverage = AlphaClass::Opaque;
        BlendMode blend_mode = BlendMode::Blend;
        bool double_sided = true;
        bool volume = false;
        bool diffuse_transmission = false;

        bool operator==(const DrawTraits &) const = default;
    };

    [[nodiscard]] constexpr DrawTraits draw_traits(const Material &material) noexcept
    {
        return { .alpha_class = material.alpha_class,
                 .coverage = material.coverage,
                 .blend_mode = material.blend_mode,
                 .double_sided = material.double_sided,
                 .volume = has_layer(material, Layer::Volume),
                 .diffuse_transmission = has_layer(material, Layer::DiffuseTransmission) };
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

    // The parameters of `layer`, whose block holds a `Params`: those of a material without the layer
    // are the defaults.
    template <class Params>
    [[nodiscard]] Params layer_params(const Material &material, std::span<const uint32_t> table, Layer layer)
    {
        const std::span<const uint32_t> block = layer_block(material, table, layer);
        if (block.empty())
        {
            return {};
        }
        std::array<uint32_t, block_words<Params>()> words{};
        std::ranges::copy(block, words.begin());
        return std::bit_cast<Params>(words);
    }
} // namespace prep
