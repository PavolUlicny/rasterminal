#include "tests/test.h"
#include "src/terminal/color.h"
#include "src/ui/cells.h"
#include "src/ui/terminal_cells.h"

#include <cstddef>
#include <string>
#include <vector>

namespace
{
    void expect_bytes(const std::string &actual, const std::string &expected)
    {
        if (actual != expected)
        {
            std::string shown;
            for (const char c : actual)
            {
                shown += c == '\033' ? std::string("\\e") : std::string(1, c);
            }
            ASSERT_FAIL("got " + shown);
        }
    }

    ui::CellLayout two_spans()
    {
        return { 12, 1, { { 0, 0, "ab", ui::Role::Accent }, { 0, 5, "cd", ui::Role::Warning } } };
    }

    // Applies cursor moves and printable ASCII to a grid and skips SGR, enough to see which
    // cells a draw leaves alone.
    void paint(std::vector<std::string> &screen, const std::string &bytes)
    {
        size_t row = 0;
        size_t col = 0;
        size_t i = 0;
        while (i < bytes.size())
        {
            if (bytes[i] != '\033')
            {
                screen[row][col++] = bytes[i++];
                continue;
            }
            const size_t end = bytes.find_first_of("Hm", i);
            ASSERT_TRUE(end != std::string::npos);
            if (bytes[end] == 'H')
            {
                const std::string params = bytes.substr(i + 2, end - i - 2);
                const size_t semicolon = params.find(';');
                row = std::stoul(params.substr(0, semicolon)) - 1;
                col = std::stoul(params.substr(semicolon + 1)) - 1;
            }
            i = end + 1;
        }
    }
} // namespace

TEST(ui_terminal_cells, two_spans_in_truecolor)
{
    const ui::TerminalCells cells(ColorMode::TrueColor);
    std::string out = "kept";
    cells.draw(two_spans(), 3, 7, out);
    expect_bytes(out, "kept\033[8;4H\033[38;2;95;175;215mab\033[0m   \033[38;2;215;175;0mcd\033[0m     \033[0m");
}

TEST(ui_terminal_cells, two_spans_in_256_colors)
{
    const ui::TerminalCells cells(ColorMode::Palette256);
    std::string out;
    cells.draw(two_spans(), 0, 0, out);
    expect_bytes(out, "\033[1;1H\033[38;5;74mab\033[0m   \033[38;5;178mcd\033[0m     \033[0m");
}

TEST(ui_terminal_cells, the_other_roles)
{
    const ui::TerminalCells cells(ColorMode::TrueColor);
    const ui::CellLayout layout = {
        3, 2, { { 0, 0, "a", ui::Role::Normal }, { 0, 1, "b", ui::Role::Dim }, { 1, 2, "c", ui::Role::Error } }
    };
    std::string out;
    cells.draw(layout, 0, 0, out);
    expect_bytes(
        out, "\033[1;1H\033[39ma\033[38;2;128;128;128mb\033[0m \033[2;1H\033[0m  \033[38;2;215;95;95mc\033[0m"
    );
}

// The HUD is redrawn in place each time it changes; a shorter text must not leave the end of
// the longer one on screen.
TEST(ui_terminal_cells, a_shorter_layout_overwrites_every_cell)
{
    std::vector<std::string> screen(2, std::string(14, '#'));
    const ui::TerminalCells cells(ColorMode::TrueColor);
    std::string out;
    cells.draw({ 10, 1, { { 0, 0, "0123456789", ui::Role::Normal } } }, 2, 1, out);
    cells.draw({ 10, 1, { { 0, 4, "ab", ui::Role::Accent } } }, 2, 1, out);
    paint(screen, out);
    expect_bytes(screen[0], std::string(14, '#'));
    expect_bytes(screen[1], "##    ab    ##");
}
