#pragma once

#include "src/import/context.h"
#include "src/import/formats/assimp_collada_scan.h"
#include "src/import/formats/assimp_ogex_scan.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct aiScene;

namespace importer::assimp
{
    // First scene node index per name, in the pre-order the loader appends nodes in. Assimp
    // references bones, cameras, lights and animation targets by node name.
    using NodeLookup = std::map<std::string, uint32_t>;

    // Builds the lookup over a scene's nodes; the first node of a name wins.
    [[nodiscard]] NodeLookup nodes_by_name(const scene::Scene &scene);

    // One skin per scene mesh whose aiMeshes have bones: joints in first-seen order, inverse
    // bind matrices, joint sets on every primitive and Node::skin on every node with that
    // mesh. `mesh_lists[m]` holds the aiMesh indices behind scene mesh m. Fails on a weight
    // that is not finite; other malformed data drops the skin with a note.
    [[nodiscard]] bool read_skins(
        const aiScene &source,
        const std::vector<std::vector<uint32_t>> &mesh_lists,
        const NodeLookup &nodes,
        ImportContext &ctx,
        scene::Scene &out
    );

    // Morph targets from aiMesh::mAnimMeshes, with an equal target count on every primitive of
    // a mesh, the default weights and the morphing method as a mesh property. The anim meshes
    // store replacement values; the shapes store their deltas from the base. Never fails.
    void read_morph_targets(
        const aiScene &source,
        const std::vector<std::vector<uint32_t>> &mesh_lists,
        ImportContext &ctx,
        scene::Scene &out
    );

    // Cameras and lights, 1:1 with the aiScene's, each on a helper node appended after every
    // other node as the last child of the node the source names. Malformed camera or light
    // data keeps a note; false only when the scene outgrows the node index range. Camera
    // angles are multiplied by `radians_per_angle_unit`, for formats that declare their own. A
    // Collada camera that `collada_nodes.cameras` names reads its projection from the authored
    // optics, and an OpenGEX camera that `ogex_cameras` names from its object's parameters,
    // since Assimp drops or misreads them; a spot light `collada_nodes.hard_spots` names ends at
    // its falloff angle. `collada` is true for Collada files whatever their extension.
    [[nodiscard]] bool read_cameras_and_lights(
        const aiScene &source,
        const std::string &extension,
        bool collada,
        double radians_per_angle_unit,
        const ColladaNodes &collada_nodes,
        const std::map<std::string, OgexCamera> &ogex_cameras,
        const NodeLookup &nodes,
        ImportContext &ctx,
        scene::Scene &out
    );
} // namespace importer::assimp
