#pragma once

#include "src/scene/image.h"

namespace importer
{
    // The built-in environment (PLAN 8.2): Poly Haven's "Studio Kontrast 04" (CC0), a 1024 by 512
    // Radiance HDR embedded in the binary, decoded through decode_image to RGBA32F. Decodes on
    // every call. Throws std::bad_alloc when memory runs out.
    [[nodiscard]] scene::Image default_environment();
} // namespace importer
