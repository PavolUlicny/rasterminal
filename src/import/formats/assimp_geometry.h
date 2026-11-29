#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <string>

struct aiMesh;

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

    // One aiMesh (one primitive type after SortByPType) as a scene primitive. False with
    // ctx.fail(reason) on data the scene cannot hold.
    [[nodiscard]] bool read_primitive(
        const aiMesh &mesh,
        uint32_t material_count,
        const GeometryFixes &fixes,
        ImportContext &ctx,
        scene::Primitive &out
    );
} // namespace importer::assimp
