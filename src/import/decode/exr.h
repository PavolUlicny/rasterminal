#pragma once

#include "src/scene/image.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace importer
{
    // Whether `data` starts with the OpenEXR magic number 76 2f 31 01.
    [[nodiscard]] bool is_exr(const uint8_t *data, size_t size) noexcept;

    // The image tinyexr reads as one RGBA image, as linear RGBA32F: R, G and B with an optional
    // A (1 when absent), or a single channel as gray. Half and float channels decode; UINT in R,
    // G, B, A or a single channel fails, and other UINT channels are ignored; multi-part and deep
    // files fail. A tiled file with mip levels keeps level 0.
    // On failure sets `error` (tinyexr's message where it gives one) and leaves `image`
    // unchanged; never throws.
    [[nodiscard]] bool decode_exr(const uint8_t *data, size_t size, scene::Image &image, std::string &error);
} // namespace importer
