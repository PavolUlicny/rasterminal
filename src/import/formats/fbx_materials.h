#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include "ufbx.h"

namespace importer::fbx
{
    // Images, samplers, textures and materials. Scene textures and materials sit at their ufbx
    // typed_id, so mesh primitives can name materials by typed_id.
    void read_materials(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out);
} // namespace importer::fbx
