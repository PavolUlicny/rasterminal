#pragma once

// Resolves every scene::Material into the backend record prep::Material, and lists what
// geometry and texture preparation need from the materials.

#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace platform
{
    class ThreadPool;
}

namespace prep
{
    // A texture the materials sample, in the order slots refer to them (TextureSlot::texture is
    // an index into MaterialResult::textures). Texture preparation turns each into a
    // PreparedScene::Texture and its image; textures that share a scene image share the
    // prepared image.
    struct TextureUse
    {
        // Scene samples the image as it is. The others ask texture preparation to derive an
        // image from it first: BumpToNormal a tangent-space normal map from the height in
        // `channel`; ShininessToRoughness a roughness map in R from the exponent `shininess`
        // times `channel`, through the mapping that turns a Phong exponent into roughness.
        enum class Source : uint8_t
        {
            Scene,
            BumpToNormal,
            ShininessToRoughness,
        };
        Source source = Source::Scene;
        uint32_t image = scene::NONE;   // the scene image that decoded (fallback already resolved)
        uint32_t sampler = scene::NONE; // scene sampler, NONE for the default
        float bump_scale = 1.0f;        // BumpToNormal: the bump multiplier
        float shininess = 0.0f;         // ShininessToRoughness: the exponent a texel of 1 stands for
        Channel channel = Channel::R;   // derived sources: the channel of the scene image they read
        bool srgb = false;              // sampled as sRGB by some slot
        bool linear = false;            // sampled as linear data by some slot
        // Mask materials sampling this texture's alpha for coverage: their cutoffs, sorted and
        // unique, so texture preparation can keep coverage per mip. Empty when no mask
        // material uses it.
        std::vector<float> coverage_cutoffs;
        // Sampled by a blended material's opacity while masks sample the same image's: its mips keep
        // the average alpha, which coverage for the masks would change.
        bool blended = false;
    };

    // A UV set a material reads: a name wins when the primitive has a set of that name, else the
    // index.
    struct UvSet
    {
        uint32_t index = 0;
        std::string name;

        friend bool operator==(const UvSet &, const UvSet &) = default;
    };

    // Geometry preparation puts `set` at index `entry` of PreparedPrimitive::uvs, where the
    // material's slots look for it (TextureSlot::uv_set).
    struct UvRead
    {
        uint32_t entry = 0;
        UvSet set;
    };

    struct MaterialResult
    {
        std::vector<Material> materials; // [0] the default material; scene material i is i + 1
        std::vector<uint32_t> layer_table;
        std::vector<AnimatedMaterial> animated; // PreparedScene::animated_materials
        std::vector<TextureUse> textures;
        // Per prepared material, each entry once. Materials one primitive can switch between
        // number their sets together, so an entry is the same set in all of them.
        std::vector<std::vector<UvRead>> uv_reads;
        // Per prepared material, the sets its normal maps read, and the set its anisotropy wants tangents
        // along: its texture's, or set 0 without any map. Geometry builds tangents along the first the mesh
        // has, those of normal maps before the others.
        std::vector<std::vector<UvSet>> normal_uvs;
        std::vector<std::optional<UvSet>> anisotropy_uvs;
        std::vector<std::string> notes; // load notes, in material order, one per kind
        TransmissionFacts transmission;
    };

    // The prepared materials a primitive can draw with, its own first and then its variants', each
    // once.
    [[nodiscard]] std::vector<uint32_t> reachable_materials(const scene::Primitive &primitive);

    // The prepared material of a scene material, the default one for NONE.
    [[nodiscard]] constexpr uint32_t prepared_material(uint32_t scene_material) noexcept
    {
        return scene_material == scene::NONE ? 0 : scene_material + 1;
    }

    // Roughness for a Phong exponent of 0 or more. Shininess maps go through it per
    // texel, so a map and a constant exponent agree.
    [[nodiscard]] float phong_roughness(float exponent);

    // `scene` must have passed scene::validate. The pool runs the alpha scans of large images;
    // null runs everything on the caller. The result does not depend on the pool's size.
    [[nodiscard]] MaterialResult prepare_materials(const scene::Scene &scene, platform::ThreadPool *pool);
} // namespace prep
