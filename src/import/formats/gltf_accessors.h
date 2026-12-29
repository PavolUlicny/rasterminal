#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cgltf.h"

namespace importer::gltf
{
    // Component count of the accessor's type (SCALAR 1 ... MAT4 16).
    [[nodiscard]] size_t component_count(const cgltf_accessor &accessor) noexcept;

    // The glTF name of a component type, for messages: BYTE, SHORT, FLOAT and so on.
    [[nodiscard]] const char *component_type_name(cgltf_component_type type) noexcept;

    // The glTF name of an accessor type, for messages: SCALAR, VEC3, MAT4 and so on.
    [[nodiscard]] const char *type_name(cgltf_type type) noexcept;

    // The zero-filled bytes one import may materialize from accessors that have no buffer
    // view, summed over every read, so a small file cannot ask for gigabytes of zeros. The
    // object also names an accessor's index in its document for failure messages.
    class ZeroFillBudget
    {
      public:
        ZeroFillBudget(const cgltf_data &data, uint64_t limit) noexcept;

        [[nodiscard]] size_t index(const cgltf_accessor &accessor) const noexcept;
        // Records `bytes` of zero fill, or of anything else that a file can ask for without holding it;
        // false once the import has passed its limit.
        [[nodiscard]] bool take(uint64_t bytes) noexcept;

      private:
        const cgltf_data *data_ = nullptr;
        uint64_t limit_ = 0;
        uint64_t spent_ = 0;
    };

    // The zero-fill limit for a file of `bytes` bytes: max(64 MiB, 16 * bytes).
    [[nodiscard]] uint64_t zero_fill_limit(uint64_t bytes) noexcept;

    // Every element as `component_count` floats, tightly packed (matrices column-major without
    // padding). Normalized integers convert per glTF (signed: max(c / max, -1)); other integers
    // convert exactly as far as float allows. Sparse substitution applied. False with a reason
    // on any out-of-bounds read, a sparse index out of range or not strictly increasing, or a
    // missing buffer.
    [[nodiscard]] bool
    read_floats(const cgltf_accessor &accessor, std::vector<float> &out, ZeroFillBudget &budget, std::string &error);

    // Every component as an unsigned integer. Only unsigned, non-normalized component types
    // (UNSIGNED_BYTE, UNSIGNED_SHORT, UNSIGNED_INT); anything else fails. Used for indices
    // (SCALAR) and joints (VEC4).
    [[nodiscard]] bool
    read_uints(const cgltf_accessor &accessor, std::vector<uint32_t> &out, ZeroFillBudget &budget, std::string &error);
} // namespace importer::gltf
