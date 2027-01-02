#pragma once

#include "src/scene/image.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace importer
{
    // Whether `data` starts with the OpenEXR magic number 76 2f 31 01.
    [[nodiscard]] bool is_exr(const uint8_t *data, size_t size) noexcept;

    // The image of a single-part file as linear RGBA32F: R, G and B with an optional A (1 when
    // absent), or a single channel as gray. Half and float channels decode, and other channels are
    // ignored. UINT or subsampled color channels, multi-part and deep files, and DWAA, DWAB, HTJ2K
    // and Zstandard compression fail. A tiled file with mip levels keeps level 0.
    // On failure sets `error` and leaves `image` unchanged; never throws.
    [[nodiscard]] bool decode_exr(const uint8_t *data, size_t size, scene::Image &image, std::string &error);
} // namespace importer
