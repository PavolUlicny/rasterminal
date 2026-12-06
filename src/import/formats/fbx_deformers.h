#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include "ufbx.h"

namespace importer::fbx
{
    // One scene skin per ufbx skin deformer, at its typed_id. False with ctx.fail(reason) on a
    // skin the scene cannot hold.
    [[nodiscard]] bool read_skins(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out);

    // Whether the skin moves any vertex: it has a cluster and a positive weight. ufbx drops
    // clusters whose bone is missing, which can leave a skin with none.
    [[nodiscard]] bool binds_joints(const ufbx_skin_deformer &skin) noexcept;

    // The skin deformer a mesh binds: the first that binds joints, or null.
    [[nodiscard]] const ufbx_skin_deformer *bound_skin(const ufbx_mesh &mesh) noexcept;

    // Notes each mesh a vertex cache deformer animates: the cached point animation lives in
    // external files the scene has no channel for.
    void note_cache_deformers(const ufbx_scene &fbx, ImportContext &ctx);

    // Joint sets, the blended-skinning weight and morph targets of a mesh converted by
    // read_mesh, found through each vertex's source_position. False with ctx.fail(reason).
    [[nodiscard]] bool read_deformers(const ufbx_mesh &mesh, ImportContext &ctx, scene::Mesh &out);
} // namespace importer::fbx
