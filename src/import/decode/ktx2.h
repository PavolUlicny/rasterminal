#pragma once

#include "src/scene/image.h"

#include <cstddef>
#include <string>

namespace importer
{
    // The decoder lives behind this header because basisu's headers fail the project's warning
    // set. Fills `image` with every mip level of the single layer and face, as RGBA8, largest
    // first, and its source channels and transfer function from the data format descriptor.
    // Cube maps, arrays with more than one layer and HDR KTX2 (UASTC HDR) fail, because this
    // decoder produces 8-bit levels of one 2D image only. Failure sets `error` and leaves
    // `image` unchanged.
    bool decode_ktx2(const void *data, size_t size, scene::Image &image, std::string &error);
} // namespace importer
