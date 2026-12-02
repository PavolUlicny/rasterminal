#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace importer::assimp
{
    // X3D light fields Assimp drops, as the XML encoding writes them. Assimp names a light by
    // its DEF, or by a generated name when it has none, so only DEF'd lights can be matched.
    struct X3dLightFields
    {
        std::optional<std::string> radius; // as written
        std::optional<bool> shadows;
    };

    struct X3dLights
    {
        std::map<std::string, X3dLightFields> named;
        bool unnamed_authored = false; // a light without DEF states radius or shadows
    };

    [[nodiscard]] X3dLights x3d_light_fields(const std::string &path);

    // The center fields of an X3D file's TextureTransform nodes, one entry per distinct value,
    // (0, 0) for a node without the field. Assimp keeps only translation minus center. nullopt
    // when the file cannot be read as XML or a center is not two numbers.
    [[nodiscard]] std::optional<std::vector<std::array<double, 2>>> x3d_texture_centers(const std::string &path);

    // The geometry node behind each of an X3D file's meshes: its `solid` field, which Assimp
    // reads into its own node elements and writes nowhere while the scene states sidedness on
    // the material, and its node type, which decides its default texture coordinates where
    // Assimp substitutes a generic projection.
    struct X3dMesh
    {
        bool solid = true;
        std::string geometry; // the node name, "Box" or "IndexedFaceSet"
    };

    struct X3dGeometries
    {
        // One entry per geometry node in the order Assimp builds their meshes, empty when a
        // node Assimp instantiates cannot be followed, as for a USE'd grouping node. Sidedness
        // then stays at the material's own value.
        std::vector<X3dMesh> meshes;
        // A geometry node states solid="false", whether or not its mesh could be placed.
        bool non_solid_authored = false;
        // The file could be read as XML; false for the binary encoding.
        bool scanned = false;
    };

    [[nodiscard]] X3dGeometries x3d_geometries(const std::string &path);
} // namespace importer::assimp
