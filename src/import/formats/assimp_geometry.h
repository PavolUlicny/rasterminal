#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <string>
#include <vector>

struct aiMesh;
struct aiScene;

namespace importer::assimp
{
    // Per-file data fixes, decided once from the extension and the whole aiScene.
    struct GeometryFixes
    {
        bool reverse_winding = false;   // .ter .hmp .bsp .pk3
        bool flip_v = false;            // .hmp .bsp .pk3: top-down texture coordinates
        bool drop_colors = false;       // .blend: legacy MCol exposed as signed bytes
        bool off_byte_colors = false;   // .off: red, green or blue above 1 selects 0..255
        bool amf_default_white = false; // .amf: (0, 0, 0, 0) means uncolored
        bool zero_alpha_opaque = false; // .irr .irrmesh .3mf: alpha 0 means RGB only
        bool synthetic_alpha = false;   // .dxf: alpha is never authored
        std::string extension;
    };

    // True for Unreal's weapon-attachment placeholder meshes, which no scene data describes.
    [[nodiscard]] bool is_weapon_placeholder(const aiScene &scene, const std::string &extension, const aiMesh &mesh);

    // One aiMesh (one primitive type after SortByPType) as a scene primitive.
    // `material_map` translates an aiScene material index into the scene's, or NONE for an
    // importer template that stands in for a mesh with no material. False with ctx.fail(reason)
    // on data the scene cannot hold.
    [[nodiscard]] bool read_primitive(
        const aiMesh &mesh,
        const std::vector<uint32_t> &material_map,
        const GeometryFixes &fixes,
        ImportContext &ctx,
        scene::Primitive &out
    );
} // namespace importer::assimp
