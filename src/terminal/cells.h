#pragma once

#include <cstdint>

namespace terminal
{
    // A rectangle of character cells, 0-based from the top-left of the screen.
    struct CellRect
    {
        uint32_t col = 0;
        uint32_t row = 0;
        uint32_t cols = 0;
        uint32_t rows = 0;
    };

    // Pixels per cell as the terminal reported them. Zero when it did not, which leaves only
    // the blocks presenter usable.
    struct CellMetrics
    {
        uint32_t width = 0;
        uint32_t height = 0;
    };
} // namespace terminal
