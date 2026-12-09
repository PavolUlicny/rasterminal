#include "src/terminal/viewport.h"

#include "src/terminal/cells.h"
#include "src/terminal/session.h"

#include <algorithm>
#include <cstdint>

namespace terminal
{
    CellRect image_viewport(const Size &size, uint32_t hud_rows, uint32_t reserved_rows)
    {
        const uint32_t bottom = std::max(hud_rows, reserved_rows);
        if (size.cols == 0 || size.rows <= bottom)
        {
            return {};
        }
        return { 0, 0, size.cols, size.rows - bottom };
    }
} // namespace terminal
