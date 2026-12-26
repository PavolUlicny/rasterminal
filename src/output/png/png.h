#pragma once

#include "src/render/image.h"

#include <cstdint>
#include <string>
#include <vector>

namespace output
{
    // An 8-bit PNG: RGBA when the image has alpha, else RGB. Empty for an empty image, one whose
    // rows take more than 2 GiB (INT_MAX bytes with a filter byte each), or when the encoder
    // cannot allocate.
    [[nodiscard]] std::vector<uint8_t> encode_png(const render::Image &image);

    // Writes the PNG to `path` (UTF-8) through a temporary file in the same directory that is
    // renamed over the target, so a failed write leaves no partial file. A symlink stays and the
    // file it names is replaced; a FIFO or device is written to directly. "-" writes to standard
    // output in binary mode. On failure returns false with a message in `error`; throws nothing.
    [[nodiscard]] bool write_png(const render::Image &image, const std::string &path, std::string &error);
} // namespace output
