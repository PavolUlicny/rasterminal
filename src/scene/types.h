#pragma once

#include "src/math/dlinalg.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace scene
{
    // Absent index. Every cross-reference in the scene is a uint32_t index into one of the
    // Scene arrays, or NONE.
    inline constexpr uint32_t NONE = UINT32_MAX;

    // Node and instance transforms are double so geospatial and CAD coordinates survive until a
    // renderer recenters them; vertex data stays float.
    using dvec3 = ::dvec3;
    using dquat = ::dquat;
    using dmat4 = ::dmat4;

    // The matrix T * R * S: a point is scaled first, then rotated, then translated.
    struct Trs
    {
        dvec3 translation;
        dquat rotation;
        dvec3 scale = { 1.0, 1.0, 1.0 };
    };

    // A node's local transform. A matrix is kept when the file authored one (glTF matrix) or
    // when a translation, rotation and scale cannot reproduce it (Assimp shear); no
    // translation, rotation or scale channel may then target the node.
    struct Transform
    {
        Trs trs;
        std::optional<dmat4> matrix;
    };

    // A transfer function. glTF COLOR_n is Linear.
    enum class ColorSpace : uint8_t
    {
        Unknown,
        Linear,
        SRGB,
    };

    struct Property
    {
        std::string name;
        std::string value;
    };

    // Data the scene does not model, kept verbatim so a later consumer can read it without a
    // loader change.
    struct Extras
    {
        std::string json;                 // glTF "extras", raw JSON text; empty when absent
        std::vector<Property> extensions; // glTF extensions the loader does not map: name, raw JSON
        std::vector<Property> properties; // other formats' unmapped values: name, authored text

        [[nodiscard]] bool empty() const noexcept { return json.empty() && extensions.empty() && properties.empty(); }
    };
} // namespace scene
