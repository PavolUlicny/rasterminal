#pragma once

#include "src/render/mesh.h"

#include <string>

struct MeshLoadOptions
{
    bool ao = true;
    int threads = 1;
    // Applies only when the format provides no normals or smoothing groups.
    float crease_angle_deg = 60.0f;
};

// Loads a model into `mesh`, ready for the renderer: dispatch by extension, then
// prepare_mesh. On failure `mesh` is empty.
[[nodiscard]] bool load_render_mesh(const std::string &path, const MeshLoadOptions &options, Mesh &mesh);
