#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace importer
{
    // Decode a still WebP image to row-major RGBA8. Animation and malformed input fail,
    // leaving all outputs unchanged. `source_channels`, when not null, receives the channel
    // count the file stores: 4 with alpha, 3 without. The implementation alone includes libwebp
    // headers.
    bool decode_webp_rgba(
        const void *data,
        size_t size,
        std::vector<uint8_t> &out_rgba,
        int &w,
        int &h,
        uint8_t *source_channels = nullptr
    );
} // namespace importer
