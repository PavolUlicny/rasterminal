#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

struct cgltf_data;

namespace importer::gltf
{
    class ZeroFillBudget;

    // One scene::Animation per glTF animation, at its index. Needs out.meshes and out.nodes
    // filled (weights channels take their component count from the target node's mesh).
    void read_animations(const cgltf_data &data, scene::Scene &out, ImportContext &ctx, ZeroFillBudget &budget);
} // namespace importer::gltf
