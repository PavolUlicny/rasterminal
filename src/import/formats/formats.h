#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

namespace importer
{
    bool load_stl(ImportContext &ctx, scene::Scene &out);
    bool load_obj(ImportContext &ctx, scene::Scene &out);
    bool load_ply(ImportContext &ctx, scene::Scene &out);
    bool load_off(ImportContext &ctx, scene::Scene &out);
    bool load_gltf(ImportContext &ctx, scene::Scene &out);
    bool load_fbx(ImportContext &ctx, scene::Scene &out);
    bool load_assimp(ImportContext &ctx, scene::Scene &out);
} // namespace importer
