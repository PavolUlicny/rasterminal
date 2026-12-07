#include "src/terminal/viewport.h"

#include "src/terminal/cells.h"
#include "src/terminal/session.h"

#include <algorithm>
#include <cstdint>

namespace terminal
{
    CellRect image_viewport(const Size &size, uint32_t hud_rows, bool sixel)
    {
        // With a HUD the last row is already reserved; sixel needs it even without one.
        const uint32_t reserved = sixel ? std::max(hud_rows, 1U) : hud_rows;
        if (size.cols == 0 || size.rows <= reserved)
        {
            return {};
        }
        return { 0, 0, size.cols, size.rows - reserved };
    }
} // namespace terminal
