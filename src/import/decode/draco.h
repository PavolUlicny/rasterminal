#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace importer::decode
{
    // One attribute the caller wants, by the unique id the glTF extension maps it to.
    struct DracoAttribute
    {
        uint32_t unique_id = 0;
        uint32_t components = 0; // the glTF accessor's component count; must match the bitstream
        bool integer = false;    // true: `uints` (JOINTS_n); false: `floats`
        // How integer bitstream values become `floats`: 0 as stored, otherwise divided by this
        // and kept at -1 or above, as the accessor's normalized component type asks. Unset:
        // as the bitstream's own normalized flag asks.
        std::optional<float> normalize_by;
        std::vector<float> floats;   // filled: points * components
        std::vector<uint32_t> uints; // filled: points * components
    };

    struct DracoGeometry
    {
        size_t points = 0;
        std::vector<uint32_t> indices; // 3 per face; empty for a point cloud
    };

    // Decodes a Draco mesh or point cloud and fills every requested attribute. False with a
    // reason on a corrupt stream, a missing unique id, a component count that differs from
    // the request, or output beyond MAX_EXPANSION times the input size.
    [[nodiscard]] bool decode_draco(
        const uint8_t *data,
        size_t size,
        std::vector<DracoAttribute> &attributes,
        DracoGeometry &out,
        std::string &error
    );
} // namespace importer::decode
