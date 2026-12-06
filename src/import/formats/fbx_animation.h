#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <vector>

#include "ufbx.h"

namespace importer::fbx
{
    // One scene animation per animation stack, in order. Malformed or unbakeable animation
    // keeps its slot with a name and no channels, with a note; it never fails the import.
    // `mesh_sources[i]` is the ufbx mesh scene mesh i was converted from (null for curves and
    // NURBS), for blend-shape weight channels.
    void read_animations(
        const ufbx_scene &fbx, const std::vector<const ufbx_mesh *> &mesh_sources, ImportContext &ctx, scene::Scene &out
    );
} // namespace importer::fbx
