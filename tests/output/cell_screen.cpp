#include "tests/output/cell_screen.h"

#include "src/terminal/color.h"
#include "tests/output_test_util.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    constexpr uint32_t WHOLE = ~uint32_t{ 0 };

    // The samples of 4x8 that a character covers by its definition in Unicode.
    uint32_t covered_by(uint32_t character)
    {
        const auto rows_from = [](uint32_t row) { return row == 8 ? 0U : WHOLE << (row * 4); };
        const auto left = [](uint32_t columns) { return ((1U << columns) - 1) * 0x11111111U; };
        constexpr uint32_t UPPER_LEFT = 0x3333;
        constexpr uint32_t UPPER_RIGHT = 0xCCCC;
        constexpr uint32_t LOWER_LEFT = UPPER_LEFT << 16U;
        constexpr uint32_t LOWER_RIGHT = UPPER_RIGHT << 16U;
        switch (character)
        {
        case ' ':
            return 0;
        case 0x2580:
            return ~rows_from(4);
        case 0x2581:
        case 0x2582:
        case 0x2583:
        case 0x2584:
        case 0x2585:
        case 0x2586:
        case 0x2587:
            return rows_from(8 - (character - 0x2580));
        case 0x258A:
            return left(3);
        case 0x258C:
            return left(2);
        case 0x258E:
            return left(1);
        case 0x2590:
            return ~left(2);
        case 0x2596:
            return LOWER_LEFT;
        case 0x2597:
            return LOWER_RIGHT;
        case 0x2598:
            return UPPER_LEFT;
        case 0x2599:
            return UPPER_LEFT | LOWER_LEFT | LOWER_RIGHT;
        case 0x259A:
            return UPPER_LEFT | LOWER_RIGHT;
        case 0x259B:
            return UPPER_LEFT | UPPER_RIGHT | LOWER_LEFT;
        case 0x259C:
            return UPPER_LEFT | UPPER_RIGHT | LOWER_RIGHT;
        case 0x259D:
            return UPPER_RIGHT;
        case 0x259E:
            return UPPER_RIGHT | LOWER_LEFT;
        case 0x259F:
            return UPPER_RIGHT | LOWER_LEFT | LOWER_RIGHT;
        default:
            // The full block and the shades too: they must not be drawn.
            ASSERT_FAIL("character " + std::to_string(character) + " was drawn");
        }
        return 0;
    }
} // namespace

std::array<int, 3> channels_of(CellScreen::Color color)
{
    ASSERT_TRUE(color != CellScreen::DEFAULT);
    if ((color & CellScreen::FIXED) != 0)
    {
        const Color fixed = quant256_palette_entry(static_cast<int>(color & 0xFFU) - 16);
        return { fixed.r, fixed.g, fixed.b };
    }
    return { static_cast<int>(color & 0xFFU), static_cast<int>((color >> 8U) & 0xFFU),
             static_cast<int>((color >> 16U) & 0xFFU) };
}

bool CellScreen::Cell::operator==(const Cell &other) const noexcept
{
    for (uint32_t i = 0; i < 32; i++)
    {
        if (at(i % 4, i / 4) != other.at(i % 4, i / 4))
        {
            return false;
        }
    }
    return true;
}

CellScreen::CellScreen(uint32_t columns, uint32_t rows, Options options)
    : m_columns(columns), m_rows(rows), m_options(options), m_cells(static_cast<size_t>(columns) * rows)
{
}

void CellScreen::write(std::string_view text)
{
    size_t at = 0;
    const auto next = [&]
    {
        ASSERT_TRUE(at < text.size());
        return static_cast<uint8_t>(text[at++]);
    };
    while (at < text.size())
    {
        const uint8_t byte = next();
        if (byte == '\033')
        {
            ASSERT_EQ(next(), uint8_t{ '[' });
            const size_t first = at;
            while (at < text.size() && (text[at] == ';' || (text[at] >= '0' && text[at] <= '9')))
            {
                at++;
            }
            const std::string_view parameters = text.substr(first, at - first);
            escape(parameters, static_cast<char>(next()));
        }
        else if (byte == '\b')
        {
            move(-1, 0);
        }
        else if (byte < 0x80)
        {
            put(byte);
        }
        else
        {
            ASSERT_EQ(byte >> 4U, 0xE); // three bytes hold every block character
            const uint32_t middle = next();
            const uint32_t low = next();
            put(((byte & 0xFU) << 12U) | ((middle & 0x3FU) << 6U) | (low & 0x3FU));
        }
    }
}

void CellScreen::escape(std::string_view parameters, char command)
{
    std::vector<uint32_t> values(1, 0);
    for (const char c : parameters)
    {
        if (c == ';')
        {
            values.push_back(0);
        }
        else
        {
            values.back() = (values.back() * 10) + static_cast<uint32_t>(c - '0');
        }
    }
    const uint32_t count = std::max(values[0], 1U);
    switch (command)
    {
    case 'A':
        move(0, -int64_t{ count });
        break;
    case 'B':
        move(0, count);
        break;
    case 'C':
        move(count, 0);
        break;
    case 'D':
        move(-int64_t{ count }, 0);
        break;
    case 'H':
        ASSERT_EQ(values.size(), 2u);
        ASSERT_TRUE(values[0] >= 1 && values[0] <= m_rows && values[1] >= 1 && values[1] <= m_columns);
        m_row = values[0] - 1;
        m_column = values[1] - 1;
        m_margin = false;
        break;
    case 'X':
        ASSERT_FALSE(m_margin);
        ASSERT_FALSE(m_inverted); // terminals differ in the color
        ASSERT_TRUE(m_column + count <= m_columns);
        for (uint32_t i = 0; i < count; i++)
        {
            const Color color = m_options.erases_in_color ? m_back : DEFAULT;
            m_cells[(static_cast<size_t>(m_row) * m_columns) + m_column + i] = { .fore = color, .back = color };
        }
        break;
    case 'm':
        color(values);
        break;
    default:
        ASSERT_FAIL(std::string("escape ") + command);
    }
}

void CellScreen::color(const std::vector<uint32_t> &values)
{
    for (size_t i = 0; i < values.size(); i++)
    {
        switch (values[i])
        {
        case 0:
            m_fore = m_back = DEFAULT;
            m_inverted = false;
            break;
        case 7:
            m_inverted = true;
            break;
        case 27:
            m_inverted = false;
            break;
        case 38:
        case 48:
        {
            Color &color = values[i] == 38 ? m_fore : m_back;
            ASSERT_TRUE(i + 2 < values.size());
            if (values[i + 1] == 5)
            {
                ASSERT_TRUE(values[i + 2] >= 16 && values[i + 2] < 256); // the lower ones are the user's
                color = FIXED | values[i + 2];
                i += 2;
                break;
            }
            ASSERT_EQ(values[i + 1], 2u);
            ASSERT_TRUE(i + 4 < values.size());
            ASSERT_TRUE(values[i + 2] < 256 && values[i + 3] < 256 && values[i + 4] < 256);
            color = values[i + 2] | (values[i + 3] << 8U) | (values[i + 4] << 16U);
            i += 4;
            break;
        }
        default:
            ASSERT_FAIL("SGR " + std::to_string(values[i]));
        }
    }
}

void CellScreen::put(uint32_t character)
{
    ASSERT_FALSE(m_margin); // it would wrap or be lost
    Cell &cell = m_cells[(static_cast<size_t>(m_row) * m_columns) + m_column];
    cell = { .covered = covered_by(character), .fore = m_fore, .back = m_back };
    if (m_inverted)
    {
        std::swap(cell.fore, cell.back);
    }
    if (character >= 0x2580)
    {
        m_drawn |= 1U << (character - 0x2580);
    }
    if (m_column + 1 < m_columns)
    {
        m_column++;
    }
    else
    {
        m_margin = true;
    }
}

void CellScreen::move(int64_t columns, int64_t rows)
{
    const int64_t column = int64_t{ m_column } + (m_margin && m_options.margin == Margin::Beyond ? 1 : 0) + columns;
    const int64_t row = int64_t{ m_row } + rows;
    ASSERT_TRUE(column >= 0 && column < int64_t{ m_columns } && row >= 0 && row < int64_t{ m_rows });
    m_column = static_cast<uint32_t>(column);
    m_row = static_cast<uint32_t>(row);
    m_margin = false;
}

double CellScreen::error(const TestImage &image, uint32_t column, uint32_t row) const
{
    double sum = 0.0;
    for (uint32_t y = 0; y < image.height; y++)
    {
        for (uint32_t x = 0; x < image.width; x++)
        {
            const std::array<int, 3> shown = channels_of(cell(column + (x / 4), row + (y / 8)).at(x % 4, y % 8));
            for (size_t channel = 0; channel < 3; channel++)
            {
                const double apart = shown[channel] - image.at(x, y)[channel];
                sum += apart * apart;
            }
        }
    }
    return sum / (3.0 * image.width * image.height);
}
