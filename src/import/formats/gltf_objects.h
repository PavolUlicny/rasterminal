#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

struct cgltf_data;

namespace importer::gltf
{
    class ZeroFillBudget;

    // Skins, cameras, punctual lights and variant names, each at its glTF index. False with
    // ctx.fail(reason) on malformed data.
    [[nodiscard]] bool
    read_objects(const cgltf_data &data, scene::Scene &out, ImportContext &ctx, ZeroFillBudget &budget);
} // namespace importer::gltf
