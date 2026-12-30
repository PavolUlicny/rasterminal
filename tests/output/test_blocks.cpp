#include "src/output/blocks/blocks.h"

#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/terminal/terminals.h"
#include "tests/output/cell_screen.h"
#include "tests/output_test_util.h"
#include "tests/test.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

// The text itself, for images that leave no choice of characters and colors.
namespace
{
    using output::Presenter;
    using terminal::BlockGlyphs;
    using terminal::CellRect;

    std::unique_ptr<Presenter> blocks(ColorMode color = ColorMode::TrueColor, bool erases = false)
    {
        return output::make_blocks_presenter(
            { .color = color, .glyphs = BlockGlyphs::Full, .erases_in_color = erases }, nullptr
        );
    }

    std::string encode(Presenter &presenter, const TestImage &image, CellRect area)
    {
        std::string out;
        presenter.encode(image.view(), area, {}, out);
        return out;
    }

    // Fills samples of a cell of 4x8.
    void paint(TestImage &image, uint32_t column, uint32_t row, uint32_t rows, ::Color color, uint32_t first = 0)
    {
        for (uint32_t y = first; y < first + rows; y++)
        {
            for (uint32_t x = 0; x < 4; x++)
            {
                image.set((column * 4) + x, (row * 8) + y, color.r, color.g, color.b);
            }
        }
    }

    // Two cells by two: one color, the lower half, one color, the lower quarter. Every color is one of the
    // fixed ones. The rows carry padding, which must never be read as pixels.
    TestImage two_by_two()
    {
        TestImage image(8, 16, 8);
        paint(image, 0, 0, 8, { 255, 0, 0 });
        paint(image, 1, 0, 4, { 0, 255, 0 });
        paint(image, 1, 0, 4, { 0, 0, 255 }, 4);
        paint(image, 0, 1, 8, { 255, 255, 255 });
        paint(image, 1, 1, 6, { 255, 255, 255 });
        paint(image, 1, 1, 2, { 95, 135, 175 }, 6);
        return image;
    }

    constexpr CellRect TWO_BY_TWO = { 3, 2, 2, 2 };
    const std::string TRUECOLOR_TWO_BY_TWO = "\033[3;4H\033[48;2;255;0;0m "
                                             "\033[38;2;0;0;255;48;2;0;255;0m\xe2\x96\x84"
                                             "\033[4;4H\033[48;2;255;255;255m "
                                             "\033[38;2;95;135;175m\xe2\x96\x82\033[0m";
    const std::string FIXED_TWO_BY_TWO = "\033[3;4H\033[48;5;196m \033[38;5;21;48;5;46m\xe2\x96\x84"
                                         "\033[4;4H\033[48;5;231m \033[38;5;67m\xe2\x96\x82\033[0m";

    TestImage plain(uint32_t columns, uint32_t rows)
    {
        return { columns * 4, rows * 8 };
    }
} // namespace

TEST(blocks, an_image_has_eight_pixels_a_cell_and_up_to_four_times_as_many)
{
    const auto presenter = blocks();
    // Blocks needs no cell metrics, so a terminal that reports none still gets an image.
    const output::PixelSize size = presenter->render_size({ 4, 1, 80, 23 }, {});
    ASSERT_EQ(size.width, 160u);
    ASSERT_EQ(size.height, 92u);
    ASSERT_EQ(presenter->traits().averages_up_to, 2u);
    // Every rung has them all: only bytes are saved.
    for (int rung = 0; rung < static_cast<int>(presenter->rungs({}).size()); rung++)
    {
        ASSERT_EQ(presenter->motion_size(rung, { 4, 1, 80, 23 }, {}).width, 160u);
        ASSERT_EQ(presenter->rungs({})[static_cast<size_t>(rung)].pixels, 1.0);
    }
}

TEST(blocks, text_for_two_by_two_cells)
{
    const auto truecolor = blocks();
    ASSERT_EQ(encode(*truecolor, two_by_two(), TWO_BY_TWO), TRUECOLOR_TWO_BY_TWO);
    ASSERT_EQ(truecolor->stats().bytes, TRUECOLOR_TWO_BY_TWO.size());
    ASSERT_EQ(truecolor->stats().extra_load, size_t{ 0 });
    ASSERT_TRUE(truecolor->stats().encode_ms >= 0.0);
    ASSERT_EQ(encode(*blocks(ColorMode::Palette256), two_by_two(), TWO_BY_TWO), FIXED_TWO_BY_TWO);
}

TEST(blocks, encode_appends_after_existing_bytes)
{
    const auto presenter = blocks();
    std::string out = "HEAD";
    presenter->encode(two_by_two().view(), TWO_BY_TWO, {}, out);
    ASSERT_EQ(out, "HEAD" + TRUECOLOR_TWO_BY_TWO);
    ASSERT_EQ(presenter->stats().bytes, TRUECOLOR_TWO_BY_TWO.size());
}

TEST(blocks, an_unchanged_image_sends_nothing)
{
    for (const ColorMode color : { ColorMode::TrueColor, ColorMode::Palette256 })
    {
        const auto presenter = blocks(color);
        (void)encode(*presenter, two_by_two(), TWO_BY_TWO);
        ASSERT_TRUE(encode(*presenter, two_by_two(), TWO_BY_TWO).empty());
        ASSERT_EQ(presenter->stats().bytes, size_t{ 0 });
    }
}

TEST(blocks, alpha_is_ignored)
{
    TestImage image = two_by_two();
    for (size_t i = 3; i < image.bytes.size(); i += 4)
    {
        image.bytes[i] = static_cast<uint8_t>(i);
    }
    ASSERT_EQ(encode(*blocks(), image, TWO_BY_TWO), TRUECOLOR_TWO_BY_TWO);
}

TEST(blocks, only_a_changed_cell_is_drawn)
{
    const auto presenter = blocks();
    TestImage image = two_by_two();
    (void)encode(*presenter, image, TWO_BY_TWO);
    paint(image, 1, 1, 2, { 0, 0, 0 }, 6);
    // The last text ended with a reset, so both colors are set again.
    ASSERT_EQ(encode(*presenter, image, TWO_BY_TWO), "\033[4;5H\033[38;2;0;0;0;48;2;255;255;255m\xe2\x96\x82\033[0m");
}

TEST(blocks, a_forgotten_screen_is_drawn_whole)
{
    const auto presenter = blocks();
    const std::string first = encode(*presenter, two_by_two(), TWO_BY_TWO);
    presenter->forget(false);
    ASSERT_EQ(encode(*presenter, two_by_two(), TWO_BY_TWO), first);
}

TEST(blocks, a_moved_or_resized_area_is_drawn_whole)
{
    const auto presenter = blocks();
    const TestImage image = two_by_two();
    (void)encode(*presenter, image, TWO_BY_TWO);
    const std::string moved = encode(*presenter, image, { 0, 0, 2, 2 });
    ASSERT_TRUE(moved.starts_with("\033[1;1H"));
    ASSERT_TRUE(moved.find("\033[2;1H") != std::string::npos);
    ASSERT_EQ(encode(*presenter, plain(3, 1), { 0, 0, 3, 1 }), "\033[1;1H\033[48;2;0;0;0m   \033[0m");
}

TEST(blocks, the_cursor_skips_cells_that_stay)
{
    const auto presenter = blocks();
    TestImage image = plain(8, 2);
    const CellRect area = { 0, 0, 8, 2 };
    (void)encode(*presenter, image, area);
    for (const uint32_t column : { 0U, 2U, 6U })
    {
        paint(image, column, 0, 8, { 200, 0, 0 });
    }
    paint(image, 7, 1, 8, { 200, 0, 0 });
    ASSERT_EQ(encode(*presenter, image, area), "\033[1;1H\033[48;2;200;0;0m \033[C \033[3C \033[B \033[0m");
}

// Terminals keep the cursor on the last column or put it behind.
TEST(blocks, after_the_last_column_the_cursor_is_placed_anew)
{
    const auto presenter = blocks();
    TestImage image = plain(4, 3);
    (void)encode(*presenter, image, { 0, 0, 4, 3 });
    paint(image, 3, 0, 8, { 200, 0, 0 });
    paint(image, 3, 1, 8, { 200, 0, 0 });
    ASSERT_EQ(encode(*presenter, image, { 0, 0, 4, 3 }), "\033[1;4H\033[48;2;200;0;0m \033[2;4H \033[0m");
}

TEST(blocks, every_number_of_digits)
{
    for (const int value : { 0, 9, 10, 99, 100, 255 })
    {
        TestImage image = plain(1, 1);
        image.fill(static_cast<uint8_t>(value), 1, 2);
        ASSERT_EQ(
            encode(*blocks(), image, { 0, 0, 1, 1 }), "\033[1;1H\033[48;2;" + std::to_string(value) + ";1;2m \033[0m"
        );
    }
}

TEST(blocks, colors_that_share_a_fixed_one_read_as_unchanged)
{
    ASSERT_EQ(static_cast<int>(quantize_256({ 16, 16, 16 })), static_cast<int>(quantize_256({ 20, 20, 20 })));
    const auto presenter = blocks(ColorMode::Palette256);
    TestImage image = plain(4, 1);
    image.fill(16, 16, 16);
    (void)encode(*presenter, image, { 0, 0, 4, 1 });
    image.fill(20, 20, 20);
    ASSERT_TRUE(encode(*presenter, image, { 0, 0, 4, 1 }).empty());
}

TEST(blocks, an_image_smaller_or_larger_than_the_area)
{
    const auto presenter = blocks();
    ASSERT_TRUE(encode(*presenter, TestImage(0, 0), { 0, 0, 0, 0 }).empty());
    ASSERT_TRUE(encode(*presenter, TestImage(4, 7), { 0, 0, 1, 1 }).empty());
    ASSERT_TRUE(encode(*presenter, TestImage(8, 0), { 0, 0, 2, 1 }).empty());
    TestImage image = plain(4, 2);
    image.fill(9, 9, 9);
    ASSERT_EQ(encode(*presenter, image, { 0, 0, 2, 1 }), "\033[1;1H\033[48;2;9;9;9m  \033[0m");
    ASSERT_EQ(encode(*presenter, image, { 0, 0, 4, 9 }), "\033[1;1H\033[48;2;9;9;9m    \033[2;1H    \033[0m");
}

TEST(blocks, only_a_terminal_that_fills_erased_cells_gets_erasures)
{
    TestImage image = plain(16, 8);
    image.fill(9, 9, 9);
    const CellRect area = { 0, 0, 16, 8 };
    for (const bool erases : { false, true })
    {
        const auto presenter = blocks(ColorMode::TrueColor, erases);
        presenter->set_rung(0, false);
        const std::string out = encode(*presenter, image, area);
        ASSERT_EQ(out.find("\033[16X") != std::string::npos, erases);
        CellScreen screen(16, 8, { .erases_in_color = erases });
        screen.write(out);
        ASSERT_EQ(screen.error(image), 0.0);
    }
}

TEST(blocks, rungs_get_dearer_and_better)
{
    for (const bool slow : { false, true })
    {
        for (const ColorMode color : { ColorMode::TrueColor, ColorMode::Palette256 })
        {
            const auto presenter = output::make_blocks_presenter({ .color = color, .slow_new_cells = slow }, nullptr);
            const std::span<const output::Rung> rungs = presenter->rungs({});
            ASSERT_EQ(rungs.size(), color == ColorMode::TrueColor ? 12u : 10u);
            for (size_t i = 1; i < rungs.size(); i++)
            {
                ASSERT_TRUE(rungs[i].cost > rungs[i - 1].cost);
                ASSERT_TRUE(rungs[i].look > rungs[i - 1].look);
            }
            ASSERT_EQ(rungs.back().cost, 1.0);
            ASSERT_EQ(rungs.back().look, 1.0);
            ASSERT_EQ(presenter->traits().first_rung, 5);
        }
    }
}
