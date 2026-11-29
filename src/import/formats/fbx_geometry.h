#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <vector>

#include "ufbx.h"

namespace importer::fbx
{
    // Scene material index per material slot of one instance (ufbx_material::typed_id, or
    // scene::NONE for an empty slot).
    using MaterialSlots = std::vector<uint32_t>;

    // A polygon mesh with every UV set, color set, normal and tangent, one primitive per
    // material part and topology. `out` gets no primitives when the mesh has no faces left.
    // False with ctx.fail(reason) on data the scene cannot hold.
    [[nodiscard]] bool
    read_mesh(const ufbx_mesh &mesh, const MaterialSlots &materials, ImportContext &ctx, scene::Mesh &out);

    // A line curve (FBX "Line" geometry, or a tessellated NURBS curve) as one Lines primitive.
    [[nodiscard]] bool read_line_curve(const ufbx_line_curve &curve, ImportContext &ctx, scene::Mesh &out);
} // namespace importer::fbx
