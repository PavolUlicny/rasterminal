#include "src/output/blocks/blocks.h"

#include "src/output/presenter.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "tests/output_test_util.h"
#include "tests/test.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

namespace
{
    using output::Presenter;
    using terminal::CellRect;

    std::unique_ptr<Presenter> blocks(ColorMode mode = ColorMode::TrueColor)
    {
        return output::make_blocks_presenter(mode, nullptr);
    }

    std::string encode(Presenter &p, const TestImage &img, CellRect area)
    {
        std::string out;
        p.encode(img.view(), area, {}, out);
        return out;
    }

    // The area an image fills from the top-left cell.
    CellRect home(const TestImage &img)
    {
        return { 0, 0, img.width, img.height / 2 };
    }

    // Counts cursor advances of both forms, bare \033[C and counted \033[NC. Searching for the
    // literal "\033[C" would miss "\033[3C", so an "emitted no advance" assertion must count.
    size_t count_cursor_advances(const std::string &s)
    {
        size_t n = 0;
        for (size_t i = 0; i + 2 < s.size(); i++)
        {
            if (s[i] != '\033' || s[i + 1] != '[')
            {
                continue;
            }
            size_t j = i + 2;
            while (j < s.size() && s[j] >= '0' && s[j] <= '9')
            {
                j++;
            }
            if (j < s.size() && s[j] == 'C')
            {
                n++;
            }
        }
        return n;
    }

    // Two cells by two, every color exact in the xterm palette so both modes have known escapes.
    // The rows carry padding, which must never be read as pixels.
    TestImage two_by_four()
    {
        TestImage img(2, 4, 8);
        img.set(0, 0, 255, 0, 0);
        img.set(1, 0, 0, 255, 0);
        img.set(0, 1, 255, 0, 0);
        img.set(1, 1, 0, 0, 255);
        img.set(0, 2, 255, 255, 255);
        img.set(1, 2, 255, 255, 255);
        img.set(0, 3, 255, 255, 255);
        img.set(1, 3, 95, 135, 175);
        return img;
    }

    constexpr CellRect TWO_BY_TWO_AREA = { 3, 2, 2, 2 };

    const std::string TRUECOLOR_TWO_BY_FOUR = "\033[3;4H\033[48;2;255;0;0m \033[38;2;0;255;0;48;2;0;0;255m\xe2\x96\x80"
                                              "\033[4;4H\033[48;2;255;255;255m "
                                              "\033[38;2;255;255;255;48;2;95;135;175m\xe2\x96\x80\033[0m";

    const std::string PALETTE_TWO_BY_FOUR = "\033[3;4H\033[48;5;196m \033[38;5;46;48;5;21m\xe2\x96\x80"
                                            "\033[4;4H\033[48;5;231m \033[38;5;231;48;5;67m\xe2\x96\x80\033[0m";
} // namespace

TEST(blocks, render_size_is_two_pixels_per_cell_vertically)
{
    const auto p = blocks();
    const output::PixelSize size = p->render_size({ 4, 1, 80, 23 }, { 9, 18 });
    ASSERT_EQ(size.width, 80u);
    ASSERT_EQ(size.height, 46u);
    // Blocks needs no cell metrics, so a terminal that reports none still gets an image.
    const output::PixelSize unreported = p->render_size({ 0, 0, 10, 5 }, {});
    ASSERT_EQ(unreported.width, 10u);
    ASSERT_EQ(unreported.height, 10u);
}

TEST(blocks, truecolor_bytes_for_a_two_by_four_image)
{
    const auto p = blocks();
    ASSERT_TRUE(encode(*p, two_by_four(), TWO_BY_TWO_AREA) == TRUECOLOR_TWO_BY_FOUR);
    ASSERT_EQ(p->stats().bytes, TRUECOLOR_TWO_BY_FOUR.size());
    ASSERT_TRUE(p->stats().encode_ms >= 0.0);
}

TEST(blocks, palette_bytes_for_a_two_by_four_image)
{
    const auto p = blocks(ColorMode::Palette256);
    ASSERT_TRUE(encode(*p, two_by_four(), TWO_BY_TWO_AREA) == PALETTE_TWO_BY_FOUR);
}

TEST(blocks, encode_appends_after_existing_bytes)
{
    const auto p = blocks();
    std::string out = "HEAD";
    p->encode(two_by_four().view(), TWO_BY_TWO_AREA, {}, out);
    ASSERT_TRUE(out == "HEAD" + TRUECOLOR_TWO_BY_FOUR);
    ASSERT_EQ(p->stats().bytes, TRUECOLOR_TWO_BY_FOUR.size());
}

TEST(blocks, unchanged_image_encodes_nothing)
{
    for (const ColorMode mode : { ColorMode::TrueColor, ColorMode::Palette256 })
    {
        const auto p = blocks(mode);
        const TestImage img = two_by_four();
        (void)encode(*p, img, TWO_BY_TWO_AREA);
        ASSERT_TRUE(encode(*p, img, TWO_BY_TWO_AREA).empty());
        ASSERT_EQ(p->stats().bytes, size_t{ 0 });
    }
}

TEST(blocks, one_changed_pixel_repaints_one_cell)
{
    const auto p = blocks();
    TestImage img = two_by_four();
    (void)encode(*p, img, TWO_BY_TWO_AREA);
    img.set(1, 3, 0, 0, 0);
    // The colors are unknown after the last encode's SGR reset, so both are set again.
    ASSERT_TRUE(encode(*p, img, TWO_BY_TWO_AREA) == "\033[4;5H\033[38;2;255;255;255;48;2;0;0;0m\xe2\x96\x80\033[0m");
}

TEST(blocks, forget_repaints_every_cell)
{
    for (const ColorMode mode : { ColorMode::TrueColor, ColorMode::Palette256 })
    {
        const auto p = blocks(mode);
        const TestImage img = two_by_four();
        const std::string first = encode(*p, img, TWO_BY_TWO_AREA);
        p->forget(false);
        ASSERT_TRUE(encode(*p, img, TWO_BY_TWO_AREA) == first);
    }
}

TEST(blocks, a_moved_area_repaints_every_cell)
{
    const auto p = blocks();
    const TestImage img = two_by_four();
    (void)encode(*p, img, TWO_BY_TWO_AREA);
    const std::string moved = encode(*p, img, { 0, 0, 2, 2 });
    ASSERT_TRUE(moved.rfind("\033[1;1H", 0) == 0);
    ASSERT_TRUE(moved.find("\033[2;1H") != std::string::npos);
}

TEST(blocks, a_resized_area_repaints_every_cell)
{
    // One cell row, then two: the second encode is a full repaint of both rows.
    const auto p = blocks();
    TestImage small(4, 2);
    (void)encode(*p, small, home(small));
    ASSERT_TRUE(encode(*p, small, home(small)).empty());
    TestImage tall(4, 4);
    const std::string out = encode(*p, tall, home(tall));
    ASSERT_TRUE(out.find("\033[1;1H") != std::string::npos);
    ASSERT_TRUE(out.find("\033[2;1H") != std::string::npos);
}

TEST(blocks, incremental_single_skip_emits_cursor_advance)
{
    // A dirty cell starts the row and exactly one unchanged cell follows before the next dirty
    // one: the skip is the bare \033[C, not \033[1C.
    const auto p = blocks();
    TestImage img(4, 2);
    (void)encode(*p, img, home(img));
    img.set(0, 0, 100, 0, 0);
    img.set(2, 0, 0, 100, 0);
    const std::string inc = encode(*p, img, home(img));
    ASSERT_EQ(count_cursor_advances(inc), size_t{ 1 }); // column 1 only; column 3's tail is dropped
    ASSERT_TRUE(inc.find("\033[C") != std::string::npos);
}

TEST(blocks, incremental_multi_skip_emits_counted_cursor_advance)
{
    // The clean run has to end at a dirty cell: a run reaching the row's end emits nothing.
    const auto p = blocks();
    TestImage img(6, 2);
    (void)encode(*p, img, home(img));
    img.set(0, 0, 100, 0, 0);
    img.set(5, 0, 0, 100, 0);
    const std::string inc = encode(*p, img, home(img));
    ASSERT_EQ(count_cursor_advances(inc), size_t{ 1 });
    ASSERT_TRUE(inc.find("\033[4C") != std::string::npos);
}

TEST(blocks, no_cursor_advance_for_a_clean_run_to_the_row_end)
{
    // Nothing after a row's clean tail relies on the cursor, since every row positions itself.
    const auto p = blocks();
    TestImage img(4, 2);
    (void)encode(*p, img, home(img));
    img.set(0, 0, 200, 0, 0);
    ASSERT_EQ(count_cursor_advances(encode(*p, img, home(img))), size_t{ 0 });
}

TEST(blocks, next_dirty_row_repositions_after_a_dropped_advance)
{
    // Row 0 ends in a dropped clean run, so row 1 must still position absolutely.
    const auto p = blocks();
    TestImage img(4, 4);
    (void)encode(*p, img, home(img));
    img.set(0, 0, 200, 0, 0);
    img.set(0, 2, 0, 200, 0);
    const std::string inc = encode(*p, img, home(img));
    ASSERT_EQ(count_cursor_advances(inc), size_t{ 0 });
    ASSERT_TRUE(inc.find("\033[1;1H") != std::string::npos);
    ASSERT_TRUE(inc.find("\033[2;1H") != std::string::npos);
}

TEST(blocks, dirty_last_column_positions_there_directly)
{
    const auto p = blocks();
    TestImage img(4, 2);
    (void)encode(*p, img, home(img));
    img.set(3, 0, 200, 0, 0);
    const std::string out = encode(*p, img, home(img));
    ASSERT_TRUE(out.find("\033[1;4H") != std::string::npos);
    ASSERT_EQ(count_cursor_advances(out), size_t{ 0 });
}

TEST(blocks, every_cell_dirty_never_skips)
{
    const auto p = blocks();
    TestImage img(4, 4);
    (void)encode(*p, img, home(img));
    img.fill(200, 100, 50);
    const std::string out = encode(*p, img, home(img));
    ASSERT_TRUE(out.find("\033[48;2;200;100;50m") != std::string::npos);
    ASSERT_EQ(count_cursor_advances(out), size_t{ 0 });
}

TEST(blocks, equal_halves_share_one_background_sgr)
{
    // Two adjacent cells whose halves match: the first sets the background, the second prints
    // only a space.
    for (const ColorMode mode : { ColorMode::TrueColor, ColorMode::Palette256 })
    {
        const auto p = blocks(mode);
        TestImage img(2, 2);
        img.fill(100, 150, 200);
        const std::string out = encode(*p, img, home(img));
        char sgr[32];
        if (mode == ColorMode::TrueColor)
        {
            std::snprintf(sgr, sizeof sgr, "\033[48;2;100;150;200m");
        }
        else
        {
            std::snprintf(sgr, sizeof sgr, "\033[48;5;%dm", static_cast<int>(quantize_256({ 100, 150, 200 })));
        }
        const size_t first = out.find(sgr);
        ASSERT_TRUE(first != std::string::npos);
        ASSERT_TRUE(out.find(sgr, first + 1) == std::string::npos);
        ASSERT_TRUE(out.find("\xe2\x96\x80") == std::string::npos);
        ASSERT_TRUE(out.find(mode == ColorMode::TrueColor ? "38;2;" : "38;5;") == std::string::npos);
    }
}

TEST(blocks, byte_values_at_digit_boundaries)
{
    // One-, two- and three-digit channel values through the red channel of a foreground SGR.
    for (const int v : { 0, 9, 10, 99, 100, 255 })
    {
        const auto p = blocks();
        TestImage img(1, 2);
        img.set(0, 0, static_cast<uint8_t>(v), 1, 2);
        char expected[32];
        std::snprintf(expected, sizeof expected, "\033[38;2;%d;1;2;", v);
        ASSERT_TRUE(encode(*p, img, home(img)).find(expected) != std::string::npos);
    }
}

TEST(blocks, each_mode_uses_only_its_own_sgr)
{
    TestImage img(1, 2);
    img.set(0, 0, 200, 40, 40);
    const std::string truecolor = encode(*blocks(ColorMode::TrueColor), img, home(img));
    ASSERT_TRUE(truecolor.find("38;2;") != std::string::npos);
    ASSERT_TRUE(truecolor.find("48;2;") != std::string::npos);
    ASSERT_TRUE(truecolor.find(";5;") == std::string::npos);
    const std::string palette = encode(*blocks(ColorMode::Palette256), img, home(img));
    ASSERT_TRUE(palette.find("38;5;") != std::string::npos);
    ASSERT_TRUE(palette.find("48;5;") != std::string::npos);
    ASSERT_TRUE(palette.find(";2;") == std::string::npos);
}

TEST(blocks, palette_colors_sharing_an_index_read_as_unchanged)
{
    // The diff compares palette indices in 256 colors, so a change the palette cannot show
    // sends nothing.
    ASSERT_EQ(static_cast<int>(quantize_256({ 16, 16, 16 })), 233);
    ASSERT_EQ(static_cast<int>(quantize_256({ 20, 20, 20 })), 233);
    const auto p = blocks(ColorMode::Palette256);
    TestImage img(4, 2);
    img.fill(16, 16, 16);
    (void)encode(*p, img, home(img));
    img.fill(20, 20, 20);
    ASSERT_TRUE(encode(*p, img, home(img)).empty());
}

TEST(blocks, palette_single_skip_emits_cursor_advance)
{
    const auto p = blocks(ColorMode::Palette256);
    TestImage img(4, 2);
    (void)encode(*p, img, home(img));
    img.set(0, 0, 200, 0, 0);
    img.set(2, 0, 0, 200, 0);
    const std::string inc = encode(*p, img, home(img));
    ASSERT_EQ(count_cursor_advances(inc), size_t{ 1 });
    ASSERT_TRUE(inc.find("\033[C") != std::string::npos);
}

TEST(blocks, degenerate_sizes_encode_nothing)
{
    for (const ColorMode mode : { ColorMode::TrueColor, ColorMode::Palette256 })
    {
        const auto p = blocks(mode);
        const TestImage empty(0, 0);
        ASSERT_TRUE(encode(*p, empty, { 0, 0, 0, 0 }).empty());
        // A single pixel row fills no cell row.
        TestImage one_row(4, 1);
        one_row.fill(50, 50, 50);
        ASSERT_TRUE(encode(*p, one_row, { 0, 0, 4, 1 }).empty());
        // An odd height drops its last pixel row, which has no cell to share.
        TestImage odd(2, 3);
        odd.set(0, 2, 100, 150, 200);
        const std::string out = encode(*p, odd, { 0, 0, 2, 1 });
        ASSERT_FALSE(out.empty());
        ASSERT_TRUE(out.find("150") == std::string::npos);
    }
}

TEST(blocks, an_image_larger_than_the_area_is_clipped_to_it)
{
    const auto p = blocks();
    TestImage img(4, 4);
    img.fill(9, 9, 9);
    const std::string out = encode(*p, img, { 0, 0, 2, 1 });
    ASSERT_TRUE(out.find("\033[2;1H") == std::string::npos);
    ASSERT_TRUE(out == "\033[1;1H\033[48;2;9;9;9m  \033[0m");
}
