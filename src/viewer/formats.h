#pragma once

#include <string>

namespace viewer
{
    // The --formats text: the model formats, native ones by name and then the extensions only
    // Assimp claims, and the environment image formats. One row per format, its extensions
    // lowercase with the dot; rows sorted by name and wrapped at 80 columns.
    [[nodiscard]] std::string formats_text();
} // namespace viewer
