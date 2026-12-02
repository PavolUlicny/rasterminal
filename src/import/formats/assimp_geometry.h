#pragma once

#include "src/import/context.h"
#include "src/import/formats/assimp_off_scan.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <string>
#include <vector>

struct aiMaterial;
struct aiMesh;
struct aiScene;

namespace importer::assimp
{
    // Per-file data fixes, decided once from the extension and the whole aiScene.
    struct GeometryFixes
    {
        bool reverse_winding = false;            // .ter .hmp .bsp .pk3
        bool flip_v = false;                     // .hmp .bsp .pk3: top-down texture coordinates
        bool drop_colors = false;                // .blend: legacy MCol exposed as signed bytes
        bool off_byte_colors = false;            // .off: red, green or blue above 1 selects 0..255
        std::vector<OffColors::Line> off_colors; // .off: what each vertex line states, if read
        bool amf_default_white = false;          // .amf: (0, 0, 0, 0) means uncolored
        bool zero_alpha_opaque = false;          // .irr .irrmesh, .3mf unless it authors alpha 0: RGB only
        bool synthetic_alpha = false;            // .dxf: alpha is never authored
        std::string extension;
    };

    // Nonzero for each vertex a face uses. Importers can leave other vertices behind; their
    // values belong to no face, so no check on the mesh's data looks at them.
    [[nodiscard]] std::vector<char> referenced_vertices(const aiMesh &mesh);

    // True for Unreal's weapon-attachment placeholder meshes, which no scene data describes.
    [[nodiscard]] bool is_weapon_placeholder(const aiScene &scene, const std::string &extension, const aiMesh &mesh);

    // Per aiScene material, the UV channels the first mesh using it holds (weapon placeholders
    // aside): projected textures read the sets generated after them.
    [[nodiscard]] std::vector<uint32_t> material_uv_set_counts(const aiScene &scene, const std::string &extension);

    // A projection Assimp leaves to the application instead of UVs: LWO, IRR, NFF and X3D
    // primitives. The scene has no projections, so project_uvs generates a UV set for each.
    // The X3D kinds are X3D's own default texture coordinates, which the loader puts in
    // place of Assimp's generic projections: per face for a Box, wrapped from the back for a
    // Sphere and the side of a Cylinder or Cone, whose caps cut a circle from the unit square,
    // and across the bounding box for the composed geometry nodes (X3dBounds). They ignore
    // the axis.
    enum class ProjectionKind : uint8_t
    {
        Sphere,
        Cylinder,
        Plane,
        Box,
        X3dBox,
        X3dCylinder,
        X3dSphere,
        X3dBounds,
    };

    struct UvProjection
    {
        ProjectionKind kind = ProjectionKind::Plane;
        scene::dvec3 axis = { 0.0, 1.0, 0.0 }; // Assimp's default
    };

    struct ProjectedTexture
    {
        unsigned int type = 0; // aiTextureType
        unsigned int index = 0;
        uint32_t projection = 0; // into MaterialProjections::projections
    };

    // A material's distinct projections in property order, which is the order of the UV sets
    // project_uvs appends, and the textures that use them. `unsupported` counts textures with
    // a projection Assimp does not describe (aiTextureMapping_OTHER).
    struct MaterialProjections
    {
        std::vector<UvProjection> projections;
        std::vector<ProjectedTexture> textures;
        uint32_t unsupported = 0;
    };

    [[nodiscard]] MaterialProjections material_projections(const aiMaterial &material);

    // Appends one UV set per projection after the primitive's own sets, in mesh space. A
    // vertex whose faces need different coordinates, across a sphere or cylinder seam or on
    // two sides of a box, is copied for each. Runs once the skin and morph readers have filled
    // the primitive, since copies carry every stream.
    void project_uvs(scene::Primitive &primitive, const std::vector<UvProjection> &projections);

    // One aiMesh (one primitive type after SortByPType) as a scene primitive.
    // `material_map` translates an aiScene material index into the scene's, or NONE for an
    // importer template that stands in for a mesh with no material. False with ctx.fail(reason)
    // on data the scene cannot hold.
    [[nodiscard]] bool read_primitive(
        const aiMesh &mesh,
        const std::vector<uint32_t> &material_map,
        const GeometryFixes &fixes,
        ImportContext &ctx,
        scene::Primitive &out
    );

    // Merges the vertices whose every stream, joint sets and morph deltas included, is
    // bit-identical, and drops the vertices no index uses. Runs once the skin and morph
    // readers have filled the primitive. Assimp's JoinIdenticalVertices compares within 1e-5
    // and ignores bone weights and morph targets.
    void join_identical_vertices(scene::Primitive &primitive);
} // namespace importer::assimp
