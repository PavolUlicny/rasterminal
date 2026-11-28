#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct cgltf_accessor;

namespace importer::gltf
{
    // Component count of the accessor's type (SCALAR 1 ... MAT4 16).
    [[nodiscard]] size_t component_count(const cgltf_accessor &accessor) noexcept;

    // Every element as `component_count` floats, tightly packed (matrices column-major without
    // padding). Normalized integers convert per glTF (signed: max(c / max, -1)); other integers
    // convert exactly as far as float allows. Sparse substitution applied. False with a reason
    // on any out-of-bounds read, a sparse index out of range or not strictly increasing, or a
    // missing buffer.
    [[nodiscard]] bool read_floats(const cgltf_accessor &accessor, std::vector<float> &out, std::string &error);

    // Every component as an unsigned integer. Only unsigned, non-normalized component types
    // (UNSIGNED_BYTE, UNSIGNED_SHORT, UNSIGNED_INT); anything else fails. Used for indices
    // (SCALAR) and joints (VEC4).
    [[nodiscard]] bool read_uints(const cgltf_accessor &accessor, std::vector<uint32_t> &out, std::string &error);
} // namespace importer::gltf
