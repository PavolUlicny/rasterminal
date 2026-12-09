#pragma once

#include "src/terminal/cells.h"
#include "src/terminal/session.h"

#include <cstdint>

namespace terminal
{
    // The cell rectangle the image occupies: the terminal less the HUD rows at the bottom, or
    // the presenter's reserved rows there when it reserves more.
    [[nodiscard]] CellRect image_viewport(const Size &size, uint32_t hud_rows, uint32_t reserved_rows);
} // namespace terminal
