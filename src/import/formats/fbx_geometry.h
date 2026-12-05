#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <string>
#include <vector>

#include "ufbx.h"

namespace importer::fbx
{
    // Scene material index per material slot of one instance (ufbx_material::typed_id, or
    // scene::NONE for an empty slot).
    using MaterialSlots = std::vector<uint32_t>;

    // A geometry's name for the scene, and how messages name it: "'Shape'", or "on node
    // 'Cube'" for a geometry without a name, which ufbx tessellations and many exporters give.
    struct GeometryName
    {
        std::string name;
        std::string label;
    };

    // The file's node that a ufbx helper node stands for. Geometry and scale helpers have no
    // name of their own, and a geometry helper can sit under a scale helper.
    [[nodiscard]] const ufbx_node &authored_node(const ufbx_node &node);

    // `node` is a node using the geometry, for the label of an unnamed one.
    [[nodiscard]] GeometryName geometry_name(const ufbx_string &name, const ufbx_node &node);

    // A polygon mesh with every UV set, color set, normal and tangent, one primitive per
    // material part and topology. `out` gets no primitives when the mesh has no faces left.
    // False with ctx.fail(reason) on data the scene cannot hold.
    [[nodiscard]] bool read_mesh(
        const ufbx_mesh &mesh,
        const GeometryName &names,
        const MaterialSlots &materials,
        ImportContext &ctx,
        scene::Mesh &out
    );

    // A line curve (FBX "Line" geometry, or a tessellated NURBS curve) as one Lines primitive.
    [[nodiscard]] bool
    read_line_curve(const ufbx_line_curve &curve, const GeometryName &names, ImportContext &ctx, scene::Mesh &out);
} // namespace importer::fbx
