#include "src/output/blocks/cell_writer.h"

#include "src/output/blocks/block_glyphs.h"
#include "src/output/escape.h"
#include "src/terminal/color.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <utility>

namespace blocks
{
    namespace
    {
        // A byte's digits and a semicolon.
        struct Digits
        {
            std::array<char, 4> text;
            uint8_t length;
        };

        constexpr std::array<Digits, 256> make_digits() noexcept
        {
            std::array<Digits, 256> table{};
            for (size_t value = 0; value < table.size(); value++)
            {
                Digits &digits = table[value];
                size_t length = 0;
                if (value >= 100)
                {
                    digits.text[length++] = static_cast<char>('0' + (value / 100));
                }
                if (value >= 10)
                {
                    digits.text[length++] = static_cast<char>('0' + (value / 10 % 10));
                }
                digits.text[length++] = static_cast<char>('0' + (value % 10));
                digits.text[length++] = ';';
                digits.length = static_cast<uint8_t>(length);
            }
            return table;
        }

        constexpr std::array<Digits, 256> DIGITS = make_digits();

        // Always writes 4 bytes, which the next write covers.
        char *append_digits(char *out, uint32_t value) noexcept
        {
            const Digits &digits = DIGITS[value & 255U];
            std::memcpy(out, digits.text.data(), digits.text.size());
            return out + digits.length;
        }

        size_t length_of(uint32_t value) noexcept
        {
            size_t length = 1;
            for (; value >= 10; value /= 10)
            {
                length++;
            }
            return length;
        }
    } // namespace

    void CellWriter::number(uint32_t value) noexcept
    {
        m_out += output::detail::write_uint(m_out, value);
    }

    // CSI with a count, which 1 leaves out.
    void CellWriter::counted(uint32_t count, char command) noexcept
    {
        *m_out++ = '\033';
        *m_out++ = '[';
        if (count > 1)
        {
            number(count);
        }
        *m_out++ = command;
    }

    // Goes to the row above or below and back along it, if that is shorter than an absolute position.
    bool CellWriter::step_beside(uint32_t row, uint32_t column) noexcept
    {
        if (m_row == NOWHERE || (row != m_row + 1 && row + 1 != m_row) || column > m_column)
        {
            return false;
        }
        const uint32_t steps = m_column - column;
        const bool spaced = steps > MOST_BACKSPACES;
        const size_t length = 3 + (spaced ? 3 + length_of(steps) : steps);
        if (length > 4 + length_of(m_top + row + 1) + length_of(m_left + column + 1))
        {
            return false;
        }
        counted(1, row > m_row ? 'B' : 'A');
        if (spaced)
        {
            counted(steps, 'D');
        }
        else
        {
            std::memset(m_out, '\b', steps);
            m_out += steps;
        }
        return true;
    }

    void CellWriter::move(uint32_t row, uint32_t column) noexcept
    {
        if (row == m_row && column == m_column)
        {
            return;
        }
        if (row == m_row && column > m_column)
        {
            counted(column - m_column, 'C');
        }
        else if (!step_beside(row, column))
        {
            *m_out++ = '\033';
            *m_out++ = '[';
            number(m_top + row + 1);
            *m_out++ = ';';
            number(m_left + column + 1);
            *m_out++ = 'H';
        }
        m_row = row;
        m_column = column;
    }

    void CellWriter::color(char layer, Code code) noexcept
    {
        *m_out++ = layer;
        std::memcpy(m_out, m_mode == ColorMode::TrueColor ? "8;2;" : "8;5;", 4);
        m_out = append_digits(m_out + 4, code);
        if (m_mode == ColorMode::TrueColor)
        {
            m_out = append_digits(m_out, code >> 8U);
            m_out = append_digits(m_out, code >> 16U);
        }
    }

    void CellWriter::colors(std::optional<Code> fore, std::optional<Code> back) noexcept
    {
        if (!fore && !back)
        {
            return;
        }
        *m_out++ = '\033';
        *m_out++ = '[';
        if (fore)
        {
            m_fore = *fore;
            color(m_inverted ? '4' : '3', m_fore);
        }
        if (back)
        {
            m_back = *back;
            color(m_inverted ? '3' : '4', m_back);
        }
        m_out[-1] = 'm'; // in place of the last semicolon
    }

    void CellWriter::invert() noexcept
    {
        const std::string_view text = m_inverted ? "\033[27m" : "\033[7m";
        m_out = std::ranges::copy(text, m_out).out;
        m_inverted = !m_inverted;
        std::swap(m_fore, m_back);
    }

    void CellWriter::put(int shape) noexcept
    {
        const uint32_t character = (*m_characters)[static_cast<size_t>(shape)];
        if (character < 0x80)
        {
            *m_out++ = static_cast<char>(character);
        }
        else
        {
            *m_out++ = static_cast<char>(0xE0U | (character >> 12U));
            *m_out++ = static_cast<char>(0x80U | ((character >> 6U) & 63U));
            *m_out++ = static_cast<char>(0x80U | (character & 63U));
        }
        m_column++;
        if (m_column == m_columns)
        {
            // Terminals keep the cursor on the last column or put it behind, so relative moves differ.
            m_row = NOWHERE;
        }
    }

    void CellWriter::erase(uint32_t cells) noexcept
    {
        counted(cells, 'X');
    }
} // namespace blocks
