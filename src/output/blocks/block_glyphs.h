#pragma once

#include "src/terminal/terminals.h"

#include <array>
#include <cstddef>
#include <cstdint>

// The block characters as shapes over the 4x8 samples of a cell.
namespace blocks
{
    inline constexpr int COLUMNS = 4;
    inline constexpr int ROWS = 8;
    inline constexpr int SAMPLES = COLUMNS * ROWS;

    // Shapes 0 to 15 say which samples are foreground: none, the lower 1 to 7 eighths, the left 1 to 3
    // quarters, the quadrants top left, top right, bottom left and bottom right, and the top left with the
    // bottom right one. A shape with MIRROR added is its complement.
    inline constexpr int SHAPES = 16;
    inline constexpr int BLANK = 0;
    inline constexpr int LOWER_HALF = 4;
    inline constexpr int LEFT_HALF = 9;
    inline constexpr int MIRROR = 16;

    [[nodiscard]] constexpr int complement(int shape) noexcept
    {
        return shape < MIRROR ? shape + MIRROR : shape - MIRROR;
    }

    // The foreground samples of each shape, a multiple of 4.
    inline constexpr std::array<uint8_t, SHAPES> COVERED = { 0, 4, 8, 12, 16, 20, 24, 28, 8, 16, 24, 8, 8, 8, 8, 16 };

    // Whether a shape's sample is foreground.
    [[nodiscard]] constexpr bool covers(int shape, int column, int row) noexcept
    {
        const int kind = shape % MIRROR;
        bool on = false;
        if (kind < 8)
        {
            on = row >= ROWS - kind;
        }
        else if (kind < 11)
        {
            on = column < kind - 7;
        }
        else if (kind < 15)
        {
            const int quadrant = kind - 11;
            on = (column >= 2) == (quadrant % 2 == 1) && (row >= 4) == (quadrant >= 2);
        }
        else
        {
            on = (column < 2) == (row < 4);
        }
        return on != (shape >= MIRROR);
    }

    // The code point of each shape, 0 where no character has it. A full block counts as none: fonts
    // smooth its edges, so the background shows through as thin lines.
    using Characters = std::array<uint16_t, size_t{ 2 } * SHAPES>;
    inline constexpr Characters FULL_CHARACTERS = { ' ',    0x2581, 0x2582, 0x2583, 0x2584, 0x2585, 0x2586, 0x2587,
                                                    0x258E, 0x258C, 0x258A, 0x2598, 0x259D, 0x2596, 0x2597, 0x259A,
                                                    0,      0,      0,      0,      0x2580, 0,      0,      0,
                                                    0,      0x2590, 0,      0x259F, 0x2599, 0x259C, 0x259B, 0x259E };
    // Without the upper and the right half, which the fonts of the Chinese and Japanese Windows consoles
    // lack. Swapped colors draw the same.
    inline constexpr Characters REDUCED_CHARACTERS = { ' ', 0, 0, 0, 0x2584, 0, 0, 0, 0, 0x258C };

    [[nodiscard]] constexpr const Characters &characters(terminal::BlockGlyphs set) noexcept
    {
        return set == terminal::BlockGlyphs::Full ? FULL_CHARACTERS : REDUCED_CHARACTERS;
    }
} // namespace blocks
