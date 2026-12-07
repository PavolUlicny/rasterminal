#pragma once

#include "src/scene/image.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace importer
{
    // Decodes an image file held in memory into image.format, image.levels and
    // image.source_channels, choosing the decoder by content, never by file name or MIME type:
    // KTX2, WebP, DDS, OpenEXR, then stb_image (PNG, JPEG, BMP, TGA, the first frame of a GIF,
    // PSD, Radiance HDR, PNM). 16-bit PNG and PNM keep 16 bits (RGBA16), Radiance HDR and OpenEXR
    // keep floats (RGBA32F), everything else is RGBA8; missing channels are filled as stb_image
    // fills them (gray to RGB, alpha 1). KTX2 keeps every mip level it ships. DDS keeps every mip
    // level it ships; BC6H and float DDS formats decode to RGBA32F, 16-bit unorm to RGBA16.
    // Other fields of `image` are not touched. On failure returns false with a short reason in
    // `error` and leaves `image` unchanged. Safe to call from several threads at once.
    [[nodiscard]] bool decode_image(const uint8_t *data, size_t size, scene::Image &image, std::string &error);
} // namespace importer
