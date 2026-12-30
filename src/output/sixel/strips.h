#pragma once

#include "src/render/image.h"

#include <cstdint>
#include <vector>

namespace sixel
{
    struct StripLimits
    {
        uint32_t height = 0; // of the full picture, in whole bands
        uint32_t pixel = 1;  // rows of it for each of the image's
        uint32_t cell = 1;   // rows of a cell; the cursor can only go to the first
        uint32_t most = 1;   // strips
    };

    // Cuts a picture into strips that take about the same number of bytes, and returns where each one
    // starts. A movement has to wait for the strip on its way, so none should be much larger than the rest.
    std::vector<uint32_t> find_strips(const render::Image &image, const StripLimits &limits);
} // namespace sixel
