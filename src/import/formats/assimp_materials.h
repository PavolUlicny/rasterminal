#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <string>
#include <vector>

struct aiScene;

namespace importer::assimp
{
    // Materials, textures, samplers and images, and the scene material of each aiMaterial: NONE
    // for the template Assimp invents for meshes that have none. `extension` is the loader's
    // lowercase extension. Never fails: an unreadable texture keeps no reference.
    //
    // `collada` is true for Collada files whatever their extension. `zero_alpha_opaque`: the
    // importer reports an absent diffuse alpha as 0.
    [[nodiscard]] std::vector<uint32_t> read_materials(
        const aiScene &scene,
        const std::string &extension,
        bool collada,
        bool zero_alpha_opaque,
        ImportContext &ctx,
        scene::Scene &out
    );
} // namespace importer::assimp
