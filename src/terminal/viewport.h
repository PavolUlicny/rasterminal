#pragma once

#include "src/terminal/cells.h"
#include "src/terminal/session.h"

#include <cstdint>

namespace terminal
{
    // The cell rectangle the image occupies: the terminal minus the HUD rows at the bottom, and for
    // sixel also the last row, since an image touching the bottom row scrolls the screen.
    [[nodiscard]] CellRect image_viewport(const Size &size, uint32_t hud_rows, bool sixel);
} // namespace terminal
