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

    // The block characters blocks mode may use.
    enum class BlockGlyphs : uint8_t
    {
        Reduced, // the lower half and the left half, which every terminal's font has
        Full,    // U+2580 to U+259F without the shades
    };

    // tmux before 3.6 drops its output at 8 (TTY_BLOCK_START in its tty.c). A part of a picture ends at
    // a cell, so it can be a little longer than asked for.
    inline constexpr uint32_t OLD_TMUX_BYTES_PER_CELL = 7;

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
        // How many images a picture may be cut into. xterm keeps 16 and frees the oldest, and those of the
        // picture before need room too. So little counts for terminals nobody has looked at.
        uint32_t most_sixel_images = 12;
        // In place of synchronized output (mode 2026); empty for none.
        FrameMarks frame_marks;
        // A smaller sixel image drawn over the last one leaves the rest of that on screen.
        bool sixel_over_sixel = false;
        BlockGlyphs glyphs = BlockGlyphs::Reduced;
        // ECH fills with the background color.
        bool erases_in_color = false;
        // Every pair of character and colors it has not drawn yet costs it as much time as a long text.
        bool slow_new_cells = false;
        // Throws away everything it holds when more bytes than this for each cell of the window wait in
        // it, then draws the screen anew after 0.1 s; 0 for never.
        uint32_t most_bytes_per_cell = 0;
    };

    // What tells terminals apart. Other environment names are left out: a terminal inherits those of
    // the one it was started from, and ssh drops them.
    struct Identity
    {
        std::string_view version; // the XTVERSION text, such as "XTerm(390)"
        int device_type = 0;      // the first two parameters of its DA2 reply
        int device_version = 0;
        bool synchronized_output = false; // it knows mode 2026
        std::string_view term;            // TERM, which ssh carries
    };

    [[nodiscard]] Quirks quirks_of(const Identity &identity) noexcept;
} // namespace terminal
