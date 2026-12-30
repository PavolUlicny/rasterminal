#pragma once

#include "tests/output_test_util.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

// A terminal for the text that blocks mode writes. Whatever that text should never hold fails the test:
// other escapes and characters, cells outside the screen, and moves that depend on the kind of margin.
class CellScreen
{
  public:
    // Where the cursor is after a character in the last column. Terminals differ.
    enum class Margin : uint8_t
    {
        Stays,  // on that column, and the next character wraps
        Beyond, // one further
    };

    struct Options
    {
        Margin margin = Margin::Stays;
        bool erases_in_color = false; // else ECH leaves the default color behind
    };

    // A color as it was sent: 0x00BBGGRR or a palette index, which is above any of those.
    using Color = uint32_t;
    static constexpr Color DEFAULT = ~Color{ 0 };
    static constexpr Color FIXED = Color{ 1 } << 24U;

    struct Cell
    {
        uint32_t covered = 0; // the 4x8 samples in the foreground color, the top left one lowest
        Color fore = DEFAULT;
        Color back = DEFAULT;

        // Whether they look the same, however they were drawn.
        bool operator==(const Cell &other) const noexcept;
        [[nodiscard]] Color at(uint32_t x, uint32_t y) const noexcept
        {
            return ((covered >> ((y * 4) + x)) & 1U) != 0 ? fore : back;
        }
    };

    CellScreen(uint32_t columns, uint32_t rows, Options options);

    void write(std::string_view text);

    [[nodiscard]] const Cell &cell(uint32_t column, uint32_t row) const
    {
        return m_cells[(static_cast<size_t>(row) * m_columns) + column];
    }
    [[nodiscard]] const std::vector<Cell> &cells() const noexcept { return m_cells; }
    // Bit i: U+2580 + i was drawn.
    [[nodiscard]] uint32_t drawn() const noexcept { return m_drawn; }
    [[nodiscard]] bool resets_colors() const noexcept { return m_fore == DEFAULT && m_back == DEFAULT && !m_inverted; }

    // The mean squared error against an image of 4x8 pixels per cell whose first cell is at the given one.
    [[nodiscard]] double error(const TestImage &image, uint32_t column = 0, uint32_t row = 0) const;

  private:
    void escape(std::string_view parameters, char command);
    void color(const std::vector<uint32_t> &values);
    void put(uint32_t character);
    void move(int64_t columns, int64_t rows);

    uint32_t m_columns;
    uint32_t m_rows;
    Options m_options;
    std::vector<Cell> m_cells;
    uint32_t m_column = 0;
    uint32_t m_row = 0;
    bool m_margin = false; // the last character went into the last column
    Color m_fore = DEFAULT;
    Color m_back = DEFAULT;
    bool m_inverted = false;
    uint32_t m_drawn = 0;
};

// The red, green and blue of a CellScreen::Color.
[[nodiscard]] std::array<int, 3> channels_of(CellScreen::Color color);
