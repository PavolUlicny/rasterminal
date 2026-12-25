#pragma once

#include "src/math/linalg.h"
#include "src/scene/types.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace scene
{
    // KHR_texture_transform, on glTF's top-left-origin coordinates (u, v), where v is 1 minus
    // the scene's v-up v (see scene.h):
    //   u' = offset.x + scale.x * cos(rotation) * u + scale.y * sin(rotation) * v
    //   v' = offset.y - scale.x * sin(rotation) * u + scale.y * cos(rotation) * v
    // That is, scale first, then rotation (radians), then offset. Loaders of other formats
    // convert into this form.
    struct UvTransform
    {
        vec2 offset = { 0.0f, 0.0f };
        float rotation = 0.0f;
        vec2 scale = { 1.0f, 1.0f };
    };

    // The channel a scalar slot reads. Default means the slot's own convention, as documented
    // on each slot below (R where a slot names none). Loaders set it whenever the map is not
    // packed as the slot documents, as for a grayscale map in a slot that reads A, and when the
    // file chooses (MTL -imfchan).
    enum class Channel : uint8_t
    {
        Default,
        R,
        G,
        B,
        A,
        Luminance,
    };

    // Slots marked sRGB below hold sRGB-encoded color; every other slot holds linear data.
    // A texture multiplies the factor beside it (glTF, MTL); a slot with no factor is used as
    // sampled. Formats where a map replaces the value (FBX, Collada) store a neutral factor
    // with it. A material is shared by primitives with different UV sets, so `uv_set` may name
    // a set a primitive lacks; validate cannot reject that, and consumers check it per
    // primitive.
    struct TextureRef
    {
        uint32_t texture = NONE;
        uint32_t uv_set = 0;
        // FBX names the UV set; when the primitive has a set of this name it wins over uv_set,
        // because primitives sharing a material can order their sets differently.
        std::string uv_set_name;
        std::optional<UvTransform> transform;
        // normalTexture.scale, occlusionTexture.strength, MTL bump multiplier; 1 elsewhere.
        float scale = 1.0f;
        Channel channel = Channel::Default;

        [[nodiscard]] bool valid() const noexcept { return texture != NONE; }
    };

    // Alpha modes. Unspecified: the format states none (OBJ, most Assimp formats) and opacity
    // lives in Phong::opacity or the diffuse texture's alpha.
    enum class AlphaMode : uint8_t
    {
        Unspecified,
        Opaque,
        Mask,
        Blend,
        Additive,
        Multiply,
    };

    // Whether back faces show. Unstated: the format has no sidedness flag (OBJ, STL, PLY, most
    // Assimp formats), or the file leaves it out where the format makes it optional.
    enum class Sidedness : uint8_t
    {
        Unstated,
        Single,
        Double,
    };

    // Which block describes the surface. The others may still be filled, for example an MTL
    // file with both classic and PBR keys.
    enum class ShadingModel : uint8_t
    {
        MetallicRoughness,
        SpecularGlossiness, // KHR_materials_pbrSpecularGlossiness
        Phong,              // MTL, Collada, 3DS, FBX legacy and the Assimp heuristics
        Unlit,              // KHR_materials_unlit: base color only
    };

    // The extension blocks below mirror their glTF extensions, with the same defaults. Each is
    // present only when the file used it.
    struct Clearcoat
    {
        float factor = 0.0f;
        TextureRef texture; // R
        float roughness = 0.0f;
        TextureRef roughness_texture; // G
        TextureRef normal_texture;
        // Not in glTF; FBX Standard Surface and OpenPBR coats have them.
        vec3 color = { 1.0f, 1.0f, 1.0f };
        float ior = 1.5f;
    };

    struct Sheen
    {
        vec3 color = { 0.0f, 0.0f, 0.0f };
        TextureRef color_texture; // RGB, sRGB
        float roughness = 0.0f;
        TextureRef roughness_texture; // A
    };

    struct Transmission
    {
        float factor = 0.0f;
        TextureRef texture; // R
    };

    struct Volume
    {
        // Thickness is in mesh units, so it scales with the node; attenuation_distance is in
        // world units.
        float thickness = 0.0f;
        TextureRef thickness_texture; // G
        float attenuation_distance = std::numeric_limits<float>::infinity();
        vec3 attenuation_color = { 1.0f, 1.0f, 1.0f };
    };

    struct VolumeScatter
    {
        vec3 multiscatter_color = { 0.0f, 0.0f, 0.0f };
        TextureRef multiscatter_color_texture; // RGB, sRGB
        float scatter_anisotropy = 0.0f;
    };

    struct Specular
    {
        float factor = 1.0f;
        TextureRef texture; // A
        vec3 color = { 1.0f, 1.0f, 1.0f };
        TextureRef color_texture; // RGB, sRGB
    };

    struct Iridescence
    {
        float factor = 0.0f;
        TextureRef texture; // R
        float ior = 1.3f;
        float thickness_min = 100.0f; // nanometres
        float thickness_max = 400.0f;
        TextureRef thickness_texture; // G
    };

    // How a strength stretches the lobe, as its GGX alpha along and across the direction. `alpha` is the
    // material's roughness squared, and q is 1 - strength.
    enum class AnisotropyRule : uint8_t
    {
        Gltf,            // along mix(alpha, 1, strength^2), across alpha
        StandardSurface, // along alpha / sqrt(q), across alpha * sqrt(q); MTL and 3ds Max's Physical Material too
        OpenPbr,         // along alpha * sqrt(2 / (1 + q^2)), across q times that
    };

    struct Anisotropy
    {
        float strength = 0.0f;
        float rotation = 0.0f; // radians
        // RG direction, B strength. With a channel set, the map holds strength alone in that
        // channel and the direction is `rotation`.
        TextureRef texture;
        AnisotropyRule rule = AnisotropyRule::Gltf;
    };

    struct DiffuseTransmission
    {
        float factor = 0.0f;
        TextureRef texture; // A
        vec3 color = { 1.0f, 1.0f, 1.0f };
        TextureRef color_texture; // RGB, sRGB
    };

    // Not in glTF: Autodesk Standard Surface and OpenPBR subsurface, as ufbx reports it.
    struct Subsurface
    {
        float factor = 0.0f;
        TextureRef texture;
        vec3 color = { 1.0f, 1.0f, 1.0f };
        TextureRef color_texture;           // sRGB
        vec3 radius = { 1.0f, 1.0f, 1.0f }; // mean free path per channel, world units
        float scale = 1.0f;
        float anisotropy = 0.0f;
    };

    struct SpecularGlossiness
    {
        vec4 diffuse = { 1.0f, 1.0f, 1.0f, 1.0f };
        TextureRef diffuse_texture; // RGBA, sRGB
        vec3 specular = { 1.0f, 1.0f, 1.0f };
        float glossiness = 1.0f;
        TextureRef specular_glossiness_texture; // RGB specular (sRGB), A glossiness
    };

    // Classic lighting-model materials as authored. Colors are linear floats as the file
    // states them. Emission uses Material::emissive for every model.
    struct Phong
    {
        vec3 ambient = { 0.0f, 0.0f, 0.0f };
        vec3 diffuse = { 0.8f, 0.8f, 0.8f };
        vec3 specular = { 0.0f, 0.0f, 0.0f };
        float shininess = 0.0f;                          // specular exponent as authored (MTL Ns, FBX shininess)
        float shininess_strength = 1.0f;                 // 3DS, Assimp
        float opacity = 1.0f;                            // MTL d, or 1 - Tr
        std::optional<float> optical_density;            // MTL Ni, Assimp REFRACTI
        vec3 transmission_filter = { 1.0f, 1.0f, 1.0f }; // MTL Tf, Assimp COLOR_TRANSPARENT
        vec3 reflective = { 0.0f, 0.0f, 0.0f };          // Assimp COLOR_REFLECTIVE, FBX Reflection
        float reflectivity = 0.0f;                       // Assimp REFLECTIVITY, FBX ReflectionFactor
        int32_t illum = -1;                              // MTL illum model; -1 when absent
        TextureRef ambient_texture;                      // sRGB
        TextureRef diffuse_texture;                      // sRGB; its alpha is opacity unless opacity_texture is set
        TextureRef specular_texture;                     // sRGB
        TextureRef shininess_texture;
        TextureRef reflection_texture; // sRGB
    };

    // The fields each shading model reads. Every model reads normal_texture, bump_texture,
    // displacement_texture, occlusion_texture, the emissive fields, lightmap_texture, the alpha
    // fields, sidedness and opacity_texture. Opacity is the model's opacity factor times
    // opacity_texture, or times the alpha of its color texture when opacity_texture is empty:
    // - MetallicRoughness: the core fields and the extension blocks; opacity factor
    //   base_color.a, color texture base_color_texture.
    // - SpecularGlossiness: specular_glossiness; opacity factor diffuse.a, color texture
    //   diffuse_texture. The core fields hold the file's metallic-roughness fallback.
    // - Phong: phong; opacity factor Phong::opacity, color texture Phong::diffuse_texture. The
    //   core fields hold what the file states for PBR consumers, if anything.
    // - Unlit: base_color and base_color_texture as the final color; opacity as for
    //   MetallicRoughness.

    struct Material
    {
        std::string name;

        // glTF metallic-roughness core. Color factors are linear; color textures are sRGB.
        vec4 base_color = { 1.0f, 1.0f, 1.0f, 1.0f };
        TextureRef base_color_texture; // RGBA, sRGB
        float metallic = 1.0f;
        float roughness = 1.0f;
        TextureRef metallic_roughness_texture; // G roughness, B metallic
        // Separate single-channel maps (MTL map_Pr / map_Pm, FBX and Standard Surface), read
        // through `channel` (Default: R). They apply where metallic_roughness_texture is empty.
        TextureRef roughness_texture;
        TextureRef metallic_texture;
        TextureRef normal_texture;    // tangent space, scale is normalTexture.scale
        TextureRef occlusion_texture; // R, scale is occlusionTexture.strength
        TextureRef opacity_texture;   // channel Default means luminance
        TextureRef bump_texture;      // height map; scale is the bump multiplier
        // Height along the normal; scale is the multiplier (MTL disp, FBX DisplacementFactor).
        TextureRef displacement_texture;
        vec3 emissive = { 0.0f, 0.0f, 0.0f };
        TextureRef emissive_texture;    // RGB, sRGB
        float emissive_strength = 1.0f; // KHR_materials_emissive_strength
        float ior = 1.5f;               // KHR_materials_ior
        float dispersion = 0.0f;        // KHR_materials_dispersion
        float diffuse_roughness = 0.0f; // Oren-Nayar roughness (Standard Surface, OpenPBR)
        float alpha_cutoff = 0.5f;
        // Baked lighting (Assimp LIGHTMAP, 3DS, MD3, BSP), sRGB; it multiplies the lit result.
        TextureRef lightmap_texture;

        std::optional<Clearcoat> clearcoat;
        std::optional<Sheen> sheen;
        std::optional<Transmission> transmission;
        std::optional<Volume> volume;
        std::optional<VolumeScatter> volume_scatter;
        std::optional<Specular> specular;
        std::optional<Iridescence> iridescence;
        std::optional<Anisotropy> anisotropy;
        std::optional<DiffuseTransmission> diffuse_transmission;
        std::optional<Subsurface> subsurface;
        std::optional<SpecularGlossiness> specular_glossiness;
        std::optional<Phong> phong;

        Extras extras;

        ShadingModel model = ShadingModel::MetallicRoughness;
        AlphaMode alpha_mode = AlphaMode::Unspecified;
        Sidedness sidedness = Sidedness::Unstated;
        bool thin_walled = false; // Standard Surface, OpenPBR
    };
} // namespace scene
