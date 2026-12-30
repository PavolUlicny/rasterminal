#pragma once

#include "src/output/blocks/block_glyphs.h"
#include "src/terminal/color.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace blocks
{
    // A color as the terminal gets it: 0x00BBGGRR, or the palette index.
    using Code = uint32_t;
    // No color: the terminal's is unknown.
    inline constexpr Code UNKNOWN = ~Code{ 0 };

    // The most bytes one cell takes: a cursor position with two numbers of 10 digits, two colors and a
    // character. Colors are written with up to 3 bytes to spare, which the last cell needs too.
    inline constexpr size_t MOST_CELL_BYTES = 24 + 36 + 3;

    // Writes cells as text and follows where that leaves the cursor and which colors are set. The caller
    // has MOST_CELL_BYTES of room for each cell.
    class CellWriter
    {
      public:
        CellWriter(ColorMode mode, const Characters &characters, uint32_t left, uint32_t top, uint32_t columns)
            : m_characters(&characters), m_left(left), m_top(top), m_columns(columns), m_mode(mode)
        {
        }

        // Continues at `to`.
        void write_to(char *to) noexcept { m_out = to; }
        [[nodiscard]] char *end() const noexcept { return m_out; }
        // Something else may write in between, and resets the colors.
        void lose_state() noexcept
        {
            m_fore = m_back = UNKNOWN;
            m_row = NOWHERE;
            m_inverted = false;
        }

        [[nodiscard]] Code fore() const noexcept { return m_fore; }
        [[nodiscard]] Code back() const noexcept { return m_back; }
        [[nodiscard]] bool in_row(uint32_t row) const noexcept { return m_row == row; }

        void move(uint32_t row, uint32_t column) noexcept;
        // Sets the colors given.
        void colors(std::optional<Code> fore, std::optional<Code> back) noexcept;
        // Swaps the two colors, in fewer bytes than setting them.
        void invert() noexcept;
        [[nodiscard]] bool inverted() const noexcept { return m_inverted; }
        // Whether the character set has the shape.
        [[nodiscard]] bool has(int shape) const noexcept { return (*m_characters)[static_cast<size_t>(shape)] != 0; }
        // A character at the cursor, which moves on.
        void put(int shape) noexcept;
        // Fills cells with the background color. The cursor stays. Not while inverted, when terminals
        // differ in which color that is.
        void erase(uint32_t cells) noexcept;

      private:
        static constexpr uint32_t NOWHERE = ~uint32_t{ 0 };
        // Up to here a step back is shorter as backspaces.
        static constexpr uint32_t MOST_BACKSPACES = 4;

        [[nodiscard]] bool step_beside(uint32_t row, uint32_t column) noexcept;
        void number(uint32_t value) noexcept;
        void color(char layer, Code code) noexcept;
        void counted(uint32_t count, char command) noexcept;

        const Characters *m_characters;
        char *m_out = nullptr;
        Code m_fore = UNKNOWN;
        Code m_back = UNKNOWN;
        bool m_inverted = false;  // SGR 7 is on, so SGR 38 sets the background
        uint32_t m_row = NOWHERE; // in the area
        uint32_t m_column = 0;
        uint32_t m_left;
        uint32_t m_top;
        uint32_t m_columns;
        ColorMode m_mode;
    };
} // namespace blocks
