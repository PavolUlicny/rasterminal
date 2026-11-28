#pragma once

#include "src/scene/image.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace importer
{
    // Whether `data` starts with the DDS magic "DDS ".
    [[nodiscard]] bool is_dds(const uint8_t *data, size_t size) noexcept;

    // A 2D DDS texture with every mip level it ships. BC1, BC2, BC3, BC7, BC4, BC5 and 8-bit
    // formats decode to RGBA8 (BC4 as R, 0, 0, 1 and BC5 as R, G, 0, 1, as Direct3D samples
    // them); BC6H and float formats to RGBA32F; 16-bit unorm to RGBA16. Cube maps, arrays,
    // volumes, premultiplied DXT2/DXT4 and formats outside that list fail. On failure sets
    // `error` and leaves `image` unchanged; never throws.
    [[nodiscard]] bool decode_dds(const uint8_t *data, size_t size, scene::Image &image, std::string &error);
} // namespace importer
