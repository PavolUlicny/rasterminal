#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

struct aiMesh;

namespace importer::assimp
{
    // Per-file data fixes, decided from the extension.
    struct GeometryFixes
    {
        bool reverse_winding = false;   // .ter .hmp .bsp .pk3
        bool flip_v = false;            // .hmp .bsp .pk3: top-down texture coordinates
        bool amf_default_white = false; // .amf: (0, 0, 0, 0) means uncolored
        bool zero_alpha_opaque = false; // .irr .irrmesh .3mf: RGB only
        bool synthetic_alpha = false;   // .dxf: alpha is never authored
        std::string extension;
    };

    // Nonzero for each vertex a face uses. Importers can leave other vertices behind; their
    // values belong to no face, so no check on the mesh's data looks at them.
    [[nodiscard]] std::vector<char> referenced_vertices(const aiMesh &mesh);

    // One aiMesh (one primitive type after SortByPType) as a scene primitive using scene
    // material `material`. False with ctx.fail(reason) on data the scene cannot hold.
    // `normal_notes` holds the names of meshes whose dropped normals were already noted: 3DS
    // splits a mesh per material under one name.
    [[nodiscard]] bool read_primitive(
        const aiMesh &mesh,
        uint32_t material,
        const GeometryFixes &fixes,
        std::unordered_set<std::string> &normal_notes,
        ImportContext &ctx,
        scene::Primitive &out
    );

    // Merges the vertices whose every stream, joint sets and morph deltas included, is
    // bit-identical, and drops the vertices no index uses. Runs once the skin and morph
    // readers have filled the primitive. Assimp's JoinIdenticalVertices compares within 1e-5
    // and ignores bone weights and morph targets.
    void join_identical_vertices(scene::Primitive &primitive);
} // namespace importer::assimp
