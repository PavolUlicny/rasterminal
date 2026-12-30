#pragma once

#include "src/output/presenter.h"
#include "src/terminal/cells.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace output::kitty_sizes
{
    // The area in pixels. Empty without the cell's size.
    [[nodiscard]] inline PixelSize full(terminal::CellRect area, terminal::CellMetrics cell)
    {
        if (cell.width == 0 || cell.height == 0)
        {
            return {};
        }
        return { area.cols * cell.width, area.rows * cell.height };
    }

    // The same picture with fewer pixels, which the terminal scales up to its cells.
    [[nodiscard]] inline PixelSize scaled(PixelSize size, double scale)
    {
        const auto side = [scale](uint32_t pixels)
        { return pixels == 0 ? 0 : std::max(1U, static_cast<uint32_t>(std::lround(pixels * scale))); };
        return { side(size.width), side(size.height) };
    }
} // namespace output::kitty_sizes
