#pragma once

#include "src/math/linalg.h"
#include "src/render/mesh.h"
#include "src/scene/scene.h"

#include <string>
#include <vector>

struct BakeOptions
{
    // Used where a primitive has neither normals nor smoothing groups.
    float crease_angle_deg = 60.0f;
};

// Places every visible triangle primitive instance of the scene's default scene into `mesh`
// in world space, generating missing normals. `authored_tangents` gets one entry per output
// vertex: the file's tangent direction in world space, or zero where the file had none.
// Returns false, with `mesh` empty and the reason in `*error` when given, when nothing is
// left to draw or a vertex does not fit the renderer. The caller then runs prepare_mesh. The
// pixels of the 8-bit images it draws move into mesh textures, so those scene images are left
// without pixels, even after a failed bake; baking the scene again loses their textures.
[[nodiscard]] bool bake_legacy_mesh(
    scene::Scene &scene,
    const BakeOptions &options,
    Mesh &mesh,
    std::vector<vec3> &authored_tangents,
    std::string *error = nullptr
);
