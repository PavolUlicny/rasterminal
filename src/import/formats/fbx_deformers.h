#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include "ufbx.h"

namespace importer::fbx
{
    // One scene skin per ufbx skin deformer, at its typed_id. False with ctx.fail(reason) on a
    // skin the scene cannot hold.
    [[nodiscard]] bool read_skins(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out);

    // Joint sets, the blended-skinning weight and morph targets of a mesh converted by
    // read_mesh, found through each vertex's source_position. False with ctx.fail(reason).
    [[nodiscard]] bool read_deformers(const ufbx_mesh &mesh, ImportContext &ctx, scene::Mesh &out);
} // namespace importer::fbx
