#include "tests/test.h"
#include "src/terminal/viewport.h"

namespace
{
    terminal::Size grid(uint32_t cols, uint32_t rows)
    {
        terminal::Size size;
        size.cols = cols;
        size.rows = rows;
        return size;
    }

    void expect_rect(const terminal::CellRect &rect, uint32_t cols, uint32_t rows)
    {
        ASSERT_EQ(rect.col, 0U);
        ASSERT_EQ(rect.row, 0U);
        ASSERT_EQ(rect.cols, cols);
        ASSERT_EQ(rect.rows, rows);
    }
} // namespace

TEST(viewport, hud_rows_come_off_the_bottom)
{
    expect_rect(terminal::image_viewport(grid(80, 24), 0, false), 80, 24);
    expect_rect(terminal::image_viewport(grid(80, 24), 1, false), 80, 23);
    expect_rect(terminal::image_viewport(grid(80, 24), 2, false), 80, 22);
}

TEST(viewport, sixel_reserves_the_last_row_even_without_a_hud)
{
    expect_rect(terminal::image_viewport(grid(80, 24), 0, true), 80, 23);
    // The HUD already holds the last row, so sixel takes nothing more.
    expect_rect(terminal::image_viewport(grid(80, 24), 1, true), 80, 23);
    expect_rect(terminal::image_viewport(grid(80, 24), 2, true), 80, 22);
}

TEST(viewport, a_terminal_no_taller_than_the_hud_has_no_image)
{
    expect_rect(terminal::image_viewport(grid(80, 2), 2, false), 0, 0);
    expect_rect(terminal::image_viewport(grid(80, 1), 2, false), 0, 0);
    expect_rect(terminal::image_viewport(grid(80, 1), 0, true), 0, 0);
    expect_rect(terminal::image_viewport(grid(80, 3), 2, false), 80, 1);
    expect_rect(terminal::image_viewport(grid(0, 24), 0, false), 0, 0);
}
