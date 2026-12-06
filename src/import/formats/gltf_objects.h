#pragma once

#include "src/import/context.h"
#include "src/import/formats/gltf_document.h"
#include "src/scene/scene.h"

#include <vector>

struct cgltf_data;

namespace importer::gltf
{
    class ZeroFillBudget;

    // Skins, cameras, punctual lights and variant names, each at its glTF index. False with
    // ctx.fail(reason) on malformed data.
    // `cameras` holds the authored camera numbers (Document::camera_values), empty when unknown.
    [[nodiscard]] bool read_objects(
        const cgltf_data &data,
        const std::vector<CameraValues> &cameras,
        scene::Scene &out,
        ImportContext &ctx,
        ZeroFillBudget &budget
    );
} // namespace importer::gltf
