#pragma once

#include "src/import/context.h"
#include "src/import/formats/gltf_document.h"
#include "src/scene/scene.h"

struct cgltf_data;
struct cgltf_mesh;

namespace importer::gltf
{
    class ZeroFillBudget;

    // One glTF mesh with every primitive, attribute set and morph target, in the scene's
    // conventions. `quantized` says that the file uses KHR_mesh_quantization; `draco_ids` comes
    // from the Document. False with ctx.fail(reason) on
    // malformed data.
    [[nodiscard]] bool read_mesh(
        const cgltf_data &data,
        bool quantized,
        const DracoIds &draco_ids,
        size_t index,
        scene::Mesh &out,
        ImportContext &ctx,
        ZeroFillBudget &budget
    );
} // namespace importer::gltf
