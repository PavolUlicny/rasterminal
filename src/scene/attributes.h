#pragma once

#include "src/math/linalg.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace scene
{
    enum class ColorSpace : uint8_t
    {
        Unknown,
        Linear, // glTF COLOR_n
        SRGB,
    };

    struct UvSet
    {
        std::string name; // FBX and Assimp set name; empty elsewhere
        std::vector<vec2> values;
    };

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
    // Reserved names for gaussian splats, on Points primitives: "splat:scale" (3),
    // "splat:rotation" (4, quaternion x y z w), "splat:opacity" (1) and "splat:sh" (spherical
    // harmonics coefficients beyond the base color, which goes into colors[0]). Values follow
    // KHR_gaussian_splatting's definitions; loaders of other splat sources convert into them.
    // "skin:dq_weight" (1) is the per-vertex dual-quaternion share for SkinningMethod::Blended.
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
        std::vector<vec3> normals;  // absent: the renderer's preparation step generates them
        std::vector<vec4> tangents; // xyz direction, w = +1 or -1 bitangent sign (glTF TANGENT)
        std::vector<UvSet> uvs;     // v-up, see scene.h
        std::vector<ColorSet> colors;
        std::vector<JointSet> joints;
        // Index of the source point this vertex was split from (OBJ v, PLY vertex, FBX control
        // point). Vertices sharing it are one point with different corner data, which lets a
        // renderer smooth normals across UV seams.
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
        std::vector<vec4> colors; // PLY face colors
        ColorSpace color_space = ColorSpace::Unknown;
        std::vector<vec3> normals; // STL facet normals, as authored (may be zero or unnormalized)
    };
} // namespace scene
