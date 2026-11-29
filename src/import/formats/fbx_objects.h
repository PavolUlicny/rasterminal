#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include "ufbx.h"

namespace importer::fbx
{
    // Cameras and lights at their ufbx typed_id.
    void read_cameras_and_lights(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out);

    // Attaches cameras and lights to their nodes through axis helper nodes appended after the
    // ufbx nodes, and fills LOD groups. Runs after every ufbx node is in out.nodes.
    void attach_objects(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out);
} // namespace importer::fbx
