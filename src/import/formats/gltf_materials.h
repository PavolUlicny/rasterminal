#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

struct cgltf_data;

namespace importer::gltf
{
    // The file's images, samplers, textures and materials, each at its glTF index. Images are
    // registered, not decoded (import_scene decodes them). False with ctx.fail(reason) on
    // malformed data.
    [[nodiscard]] bool read_materials(const cgltf_data &data, scene::Scene &out, ImportContext &ctx);
} // namespace importer::gltf
