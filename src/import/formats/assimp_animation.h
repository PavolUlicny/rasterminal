#pragma once

#include "src/import/context.h"
#include "src/import/formats/assimp_objects.h"
#include "src/scene/scene.h"

#include <string>

struct aiScene;

namespace importer::assimp
{
    // Animations, 1:1 with the aiScene's, as one sampler per node and animated path. Malformed
    // channels are dropped with notes; the animation itself always keeps its slot. `extension`
    // selects the time units of importers that leave the rate unstated.
    void read_animations(
        const aiScene &source,
        const std::string &extension,
        const NodeLookup &nodes,
        ImportContext &ctx,
        scene::Scene &out
    );
} // namespace importer::assimp
