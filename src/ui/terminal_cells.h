#pragma once

// Draws cell layouts on a terminal: cursor moves, foreground colors and text. The session owns
// autowrap, cursor visibility and the alternate screen; this writes no other escape codes.

#include "src/terminal/color.h"
#include "src/ui/cells.h"

#include <cstdint>
#include <string>

namespace ui
{
    class TerminalCells final : public CellRenderer
    {
      public:
        // Truecolor writes the role colors as they are; 256 colors quantizes them.
        explicit TerminalCells(ColorMode mode) : m_mode(mode) {}

        // Writes every cell of every row, blanks included, and ends with an SGR reset.
        void draw(const CellLayout &layout, uint32_t col, uint32_t row, std::string &out) override;

      private:
        ColorMode m_mode;
    };
} // namespace ui
