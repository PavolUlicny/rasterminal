#include "tests/test.h"
#include "src/frame/look.h"
#include "src/terminal/text.h"
#include "src/ui/cells.h"
#include "src/ui/hud.h"
#include "src/viewer/hud_content.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace
{
    uint32_t width_of(const std::string &text)
    {
        return static_cast<uint32_t>(display_width(text));
    }

    // The row as text with blanks as spaces, after checking that every span stays inside the
    // row and that none overlaps the one before it.
    std::string checked_row(const ui::CellLayout &layout)
    {
        ASSERT_EQ(layout.rows, 1u);
        std::string row;
        uint32_t cell = 0;
        for (const ui::Span &span : layout.spans)
        {
            ASSERT_EQ(span.row, 0u);
            ASSERT_TRUE(span.col >= cell);
            ASSERT_TRUE(span.col + width_of(span.text) <= layout.cols);
            row.append(span.col - cell, ' ');
            row += span.text;
            cell = span.col + width_of(span.text);
        }
        row.append(layout.cols - cell, ' ');
        return row;
    }

    void expect_row(const std::vector<ui::Field> &fields, uint32_t cols, const std::string &expected)
    {
        const std::string row = checked_row(ui::layout_hud(fields, cols));
        if (row != expected)
        {
            ASSERT_FAIL("at " + std::to_string(cols) + " columns got\n[" + row + "]\nexpected\n[" + expected + "]");
        }
    }

    ui::Field field(std::string text, std::string short_text, uint32_t priority, uint32_t min_width)
    {
        return { std::move(text), std::move(short_text), priority, min_width, ui::Role::Normal, ui::Column::Left };
    }

    ui::Field fps_field()
    {
        return { "60 fps", "60", 110, 0, ui::Role::Dim, ui::Column::Right };
    }

    // Every field kind but the message: first person, a slowed animation, a scene camera, a
    // variant, an inspection view, the style, three tags, the help hint and fps.
    std::vector<ui::Field> full_bar()
    {
        viewer::HudState state;
        state.first_person_speed = 1.5;
        state.animation = viewer::HudAnimation{ "run", 0, true, 1.2, 3.4, 0.5 };
        state.scene_camera = "Lobby";
        state.variant = "Red";
        state.look.inspect = frame::Inspect::Normals;
        state.look.edges = true;
        state.look.shadows = true;
        state.headlight = true;
        state.fps = 60.0;
        return viewer::hud_fields(state);
    }
} // namespace

// The widths PLAN 7.4 names; these rows are what the phase 3 check-in shows.
TEST(ui_hud, full_state_at_each_breakpoint)
{
    const std::vector<ui::Field> bar = full_bar();
    expect_row(bar, 80, "Walk 1.5x  > run 1.2/3.4s 0.5x  Cam Lobby  Var Red  Normals  PBR  ? help  60 fps");
    expect_row(bar, 30, "Walk 1.5x  > 1.2s  Cam  60 fps");
    expect_row(bar, 28, "Walk 1.5x  > 1.2s  ?  60 fps");
    expect_row(bar, 24, "Walk 1.5x  Cam    60 fps");
    expect_row(bar, 20, "Walk 1.5x  ?  60 fps");
    expect_row(bar, 16, "Walk   ?  60 fps");
    expect_row(bar, 12, "Walk  60 fps");
}

TEST(ui_hud, a_long_message_is_cut_and_fps_stays)
{
    viewer::HudState state;
    state.message = viewer::HudMessage{ "Saved screenshot to /home/user/renders/sponza.png" };
    state.fps = 60.0;
    expect_row(viewer::hud_fields(state), 30, "Saved screenshot to...  60 fps");
}

TEST(ui_hud, on_equal_priority_the_later_field_gives_up_first)
{
    expect_row({ field("alpha", "a", 5, 0), field("bravo", "b", 5, 0) }, 8, "alpha  b");
    expect_row({ field("alpha", "a", 5, 0), field("bravo", "b", 5, 0) }, 7, "alpha  ");
    // Bar order runs through the left column, then the right, whatever order the fields come in.
    const std::vector<ui::Field> columns = {
        { "right", "r", 5, 0, ui::Role::Normal, ui::Column::Right },
        field("left", "l", 5, 0),
    };
    expect_row(columns, 9, "left    r");
}

// Byte counts would drop the camera here, and a cut could end inside a double-width character.
TEST(ui_hud, a_cjk_camera_name_counts_display_cells)
{
    viewer::HudState state;
    state.scene_camera = "\xe6\x9d\xb1\xe4\xba\xac\xe9\xa7\x85"; // three double-width characters
    state.fps = 60.0;
    expect_row(viewer::hud_fields(state), 20, "Cam \xe6\x9d\xb1\xe4\xba\xac\xe9\xa7\x85    60 fps");

    // Cut to 12 cells, nine are left before the dots, and the third character would need the
    // ninth and tenth: the cut keeps two.
    const std::vector<ui::Field> cut = {
        field("Cam \xe6\x9d\xb1\xe4\xba\xac\xe4\xb8\xad\xe5\xa4\xae\xe9\xa7\x85", "", 70, 8),
        fps_field(),
    };
    expect_row(cut, 20, "Cam \xe6\x9d\xb1\xe4\xba\xac...   60 fps");
}

TEST(ui_hud, degenerate_widths_do_not_overflow)
{
    const ui::CellLayout empty = ui::layout_hud(full_bar(), 0);
    ASSERT_EQ(empty.cols, 0u);
    ASSERT_TRUE(empty.spans.empty());
    expect_row(full_bar(), 1, "6");
    expect_row(full_bar(), 3, " 60");
    expect_row(full_bar(), 4, "  60");

    // The last field left is cut to the row, with "..." from four cells.
    const std::vector<ui::Field> one = { field("abcdefgh", "", 5, 0) };
    expect_row(one, 4, "a...");
    expect_row(one, 3, "abc");
    expect_row(one, 1, "a");
}
