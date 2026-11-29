#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <string>
#include <string_view>

struct aiMaterial;
struct aiScene;
struct aiTexture;

namespace importer::assimp
{
    // Materials, textures, samplers and images. `extension` is the loader's lowercase
    // extension. Never fails: an unreadable texture keeps no reference.
    //
    // Importer templates that stand in for a mesh with no material are not emitted; the
    // return value translates each aiScene material index into its index in
    // `out.materials`, or NONE for a template, so geometry can map meshes that carry one to
    // no material.
    [[nodiscard]] std::vector<uint32_t>
    read_materials(const aiScene &scene, const std::string &extension, ImportContext &ctx, scene::Scene &out);

    // AMF stores raw RGBA bytes in pcData; other importers use aiTexel fields.
    enum class TexelLayout : std::uint8_t
    {
        ArgbTexels,      // aiTexel field order: memory holds b,g,r,a per pixel
        RgbaInterleaved, // plain bytes hold r,g,b,a per pixel, absent channels omitted
    };

    // The layout of a raw embedded texture from its format hint. AMF may leave the hint's
    // terminator byte uninitialized, so only the first 8 bytes count.
    [[nodiscard]] TexelLayout embedded_texel_layout(std::string_view hint, bool amf_origin);

    // Some importers leave the ninth, terminator byte uninitialized.
    [[nodiscard]] std::string embedded_format_hint(const aiTexture &source);

    // Prefix lookup can match "$mat.blend.*" and overflow this one-int destination.
    [[nodiscard]] bool get_blend_func(const aiMaterial &source, int &out);
} // namespace importer::assimp
