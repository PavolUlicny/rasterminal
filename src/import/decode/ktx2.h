#pragma once

#include "src/scene/image.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace importer
{
    // The decoder lives behind this header because basisu's headers fail the project's warning
    // set. Every mip level of layer 0, face 0, as RGBA8, largest first. `source_channels` receives
    // the channel count the file stores: 4 when the transcoder reports alpha, else 3. HDR KTX2
    // (UASTC HDR) fails, because this decoder produces 8-bit levels only. Failure sets `error`
    // and leaves `levels` unchanged.
    bool decode_ktx2_levels(
        const void *data,
        size_t size,
        std::vector<scene::ImageLevel> &levels,
        uint8_t &source_channels,
        std::string &error
    );
} // namespace importer
