#pragma once

#include "src/math/linalg.h"
#include "src/scene/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace scene
{
    struct UvSet
    {
        std::string name; // FBX and Assimp set name; empty elsewhere
        std::vector<vec2> values;
    };

    // colors[0] multiplies the material's base or diffuse color, as glTF COLOR_0 does; later
    // sets are data no material reads. Unknown space: the format does not say, and consumers
    // decode it as sRGB.
    struct ColorSet
    {
        std::string name;
        ColorSpace space = ColorSpace::Unknown;
        bool has_alpha = false; // false: the file stored RGB and every alpha is 1
        std::vector<vec4> values;
    };

    // Four influences per vertex. Indices point into the node's Skin::joints. Formats with more
    // than four influences use several sets, as glTF JOINTS_1 does.
    struct JointSet
    {
        std::vector<std::array<uint16_t, 4>> joints;
        std::vector<vec4> weights;
    };

    // Any per-vertex stream the scene has no field for, `components` floats per vertex. Integer
    // properties are stored as floats, exact up to 2^24.
    //
    // Reserved names for Gaussian splats, on Points primitives that carry the first three:
    // - "splat:scale" (3): standard deviations along the splat's own axes, linear, node units.
    // - "splat:rotation" (4): unit quaternion x y z w from the splat's axes to the node's.
    // - "splat:opacity" (1): in [0, 1], after the logistic activation 3DGS training stores.
    // - "splat:sh" (3 per coefficient): spherical harmonics beyond degree 0, degree 1 first,
    //   coefficient by coefficient with R, G and B adjacent; 3, 8 or 15 coefficients for degrees
    //   1 to 3, evaluated for view directions in the node's frame.
    // colors[0] holds the degree-0 color, 0.5 + 0.2820948 * coefficient per channel, with the
    // opacity again in alpha; a glTF file's own point fallback color is then the last set, named
    // "COLOR_0". These follow KHR_gaussian_splatting; loaders of other splat
    // sources convert into them.
    // "skin:dq_weight" (1) is the per-vertex dual-quaternion share for SkinningMethod::Blended.
    // A loader that takes attribute names from the file drops names starting with "splat:" or
    // "skin:", so a file cannot claim a reserved meaning it does not have.
    struct CustomAttribute
    {
        std::string name;
        uint32_t components = 1;
        std::vector<float> values; // vertex count * components
    };

    // Parallel per-vertex arrays: each non-empty array has one entry per position. Empty means
    // the file did not provide the attribute.
    struct VertexData
    {
        std::vector<vec3> positions;
        std::vector<vec3> normals; // absent: the renderer's preparation step generates them
        // xyz along increasing u of uvs[tangent_uv_set]; w is +1 or -1, and
        // w * cross(normal, xyz) is the bitangent, along increasing (v-up) v: the +Y of a
        // normal map in glTF's convention (glTF TANGENT).
        std::vector<vec4> tangents;
        uint32_t tangent_uv_set = 0; // the UV set the tangents follow
        std::vector<UvSet> uvs;      // v-up, see scene.h
        std::vector<ColorSet> colors;
        std::vector<JointSet> joints;
        // Index of the source point this vertex was split from (OBJ v, PLY vertex, FBX control
        // point), unique across the mesh's primitives. Vertices sharing it, in any primitive of
        // the mesh, are one point with different corner data, which lets a renderer smooth
        // normals across UV seams and material borders.
        std::vector<uint32_t> source_position;
        std::vector<CustomAttribute> custom;

        [[nodiscard]] size_t count() const noexcept { return positions.size(); }
    };

    // How smoothing group values combine. Ids (OBJ s n): faces with the same nonzero value
    // smooth together. Masks (3DS, FBX, Assimp): faces sharing any set bit smooth together.
    // Zero is never smoothed in either.
    enum class SmoothingKind : uint8_t
    {
        Ids,
        Masks,
    };

    // Per-face arrays. A face is a source polygon when Primitive::polygon_sizes is filled, and a
    // point, line or triangle otherwise. Each non-empty array has one entry per face.
    struct FaceData
    {
        std::vector<uint32_t> smoothing_groups;
        SmoothingKind smoothing_kind = SmoothingKind::Ids;
        // PLY, STL and OFF face colors: on a primitive without vertex colors they act as colors[0]
        // for every corner of their face; vertex colors win where both exist.
        std::vector<vec4> colors;
        ColorSpace color_space = ColorSpace::Unknown;
        std::vector<vec3> normals; // STL and PLY face normals, as authored (may be zero or unnormalized)
    };
} // namespace scene
