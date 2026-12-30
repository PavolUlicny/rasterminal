#pragma once

// The terminals that need something else than the defaults, in one table. A terminal missing from
// it can lose quality or speed, never correctness, so every default is safe everywhere.

#include <cstdint>
#include <string_view>

namespace terminal
{
    // Escapes around one frame that make the terminal show it whole.
    struct FrameMarks
    {
        std::string_view begin;
        std::string_view end;
    };

    struct Quirks
    {
        // Accepts a broken PNG in a query, which proves nothing, but does draw PNG.
        bool png_unproven = false;
        // Answers the cell size in other pixels than the window and the images are in.
        bool cell_from_window = false;
        // Shows nothing of a sixel image with more bytes; 0 for no such limit.
        uint32_t sixel_max_bytes = 0;
        // Keeps every sixel image until the screen is cleared, which has to happen after this many
        // frames; 0 for never.
        uint32_t sixel_clear_every = 0;
        // In place of synchronized output (mode 2026); empty for none.
        FrameMarks frame_marks;
    };

    // By what the terminal answered: its XTVERSION text, such as "xterm(390)", and the first
    // parameter of its DA2 reply, 0 when it sent none. Environment names are left out, since a
    // terminal inherits those of the one it was started from and ssh drops them.
    [[nodiscard]] Quirks quirks_of(std::string_view version, int device_type) noexcept;
} // namespace terminal
