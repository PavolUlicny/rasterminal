#pragma once

// The HUD model: fields with a priority and a minimum width, laid out in columns for a width
// in cells. The app fills the fields from viewer state; this module decides which fit.

#include "src/ui/cells.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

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
        std::string short_text; // used before the field is cut or dropped; empty when it has none
        uint32_t priority = 0;  // higher stays longer as the width shrinks
        uint32_t min_width = 0; // cells the text may be cut down to; 0: never cut, only shortened or dropped
        Role role = Role::Normal;
        Column column = Column::Left;
    };

    // One row, `cols` wide. Fields come in bar order: within a column, left to right. When the
    // row overflows, the lowest priority gives up space first (the later field on a tie), by
    // switching to its short text, then being cut to `min_width`, then being dropped.
    [[nodiscard]] CellLayout layout_hud(std::span<const Field> fields, uint32_t cols);

    // A help screen line: the keys or flag, and what it does, grouped by section.
    struct HelpEntry
    {
        std::string section;
        std::string keys;
        std::string text;
    };

    // Lines the help screen has above its footer at this width, for clamping the scroll position.
    [[nodiscard]] uint32_t help_line_count(std::span<const HelpEntry> entries, uint32_t cols);

    // The help screen, from the options and bindings tables: `rows - 1` lines from `first_row`,
    // clamped so the last page is full, above a footer with the close keys and the shown range.
    // `help_key` is the key bound to help, empty when none is.
    [[nodiscard]] CellLayout layout_help(
        std::span<const HelpEntry> entries, std::string_view help_key, uint32_t cols, uint32_t rows, uint32_t first_row
    );
} // namespace ui
