#pragma once

// The HUD model (DECISIONS 1, HUD model and HUD content): fields with a priority and a minimum
// width, laid out in columns for a width in cells. The app fills the fields from viewer state;
// this module decides which fit. Field spellings, order and breakpoints are task 2.5's.

#include "src/ui/cells.h"

#include <cstdint>
#include <span>
#include <string>

namespace ui
{
    enum class Column : uint8_t
    {
        Left,
        Right, // fps sits here: the slot the layout protects
    };

    struct Field
    {
        std::string text;       // full text when there is room
        uint32_t priority = 0;  // higher stays longer as the width shrinks
        uint32_t min_width = 0; // cells; the text is cut down to this before the field is dropped
        Role role = Role::Normal;
        Column column = Column::Left;
    };

    // One row, `cols` wide.
    [[nodiscard]] CellLayout layout_hud(std::span<const Field> fields, uint32_t cols);

    // A help screen line: the keys or flag, and what it does, grouped by section.
    struct HelpEntry
    {
        std::string section;
        std::string keys;
        std::string text;
    };

    // The help screen (`?`), from the options and bindings tables, scrolled by `first_row`.
    [[nodiscard]] CellLayout
    layout_help(std::span<const HelpEntry> entries, uint32_t cols, uint32_t rows, uint32_t first_row);
} // namespace ui
