#include "src/output/protocol.h"

#include "src/output/kitty/kitty.h"
#include "src/output/presenter.h"
#include "src/terminal/cells.h"
#include "src/terminal/capabilities.h"
#include "tests/output_test_util.h"
#include "tests/test.h"

#include <memory>
#include <string>

namespace
{
    std::unique_ptr<output::Presenter> presenter(output::Protocol protocol, bool shared_memory = false)
    {
        terminal::Capabilities caps;
        caps.kitty_shared_memory = shared_memory;
        return output::make_presenter(protocol, caps, {}, nullptr);
    }

    std::string encode(output::Presenter &p, const TestImage &img, terminal::CellMetrics cell)
    {
        std::string out;
        p.encode(img.view(), { 0, 0, 4, 2 }, cell, out);
        return out;
    }

    std::string withdrawn(output::Presenter &p)
    {
        std::string out;
        p.withdraw(out);
        return out;
    }
} // namespace

TEST(protocol, names_are_the_graphics_option_words)
{
    ASSERT_TRUE(output::protocol_name(output::Protocol::Blocks) == "blocks");
    ASSERT_TRUE(output::protocol_name(output::Protocol::Kitty) == "kitty");
    ASSERT_TRUE(output::protocol_name(output::Protocol::Sixel) == "sixel");
}

TEST(protocol, auto_takes_kitty_then_sixel_only_with_the_cell_size)
{
    terminal::Capabilities both;
    both.kitty_graphics = true;
    both.sixel = true;
    terminal::Capabilities sixel;
    sixel.sixel = true;
    const terminal::CellMetrics cell{ 8, 16 };
    ASSERT_TRUE(output::auto_protocol(both, cell) == output::Protocol::Kitty);
    ASSERT_TRUE(output::auto_protocol(sixel, cell) == output::Protocol::Sixel);
    ASSERT_TRUE(output::auto_protocol({}, cell) == output::Protocol::Blocks);
    ASSERT_TRUE(output::auto_protocol(both, { 8, 0 }) == output::Protocol::Blocks);
    // tmux answers DA1 for itself, with sixel, whatever the terminal outside can show.
    terminal::Capabilities multiplexed = sixel;
    multiplexed.multiplexer = terminal::Multiplexer::TmuxOrScreen;
    ASSERT_TRUE(output::auto_protocol(multiplexed, cell) == output::Protocol::Blocks);
}

// Blocks and sixel composite over nothing, so the app must give them an opaque image; only
// kitty over shared memory sends pixels uncompressed, where dithering costs no bytes.
TEST(protocol, traits_follow_each_presenter)
{
    const output::Traits blocks = presenter(output::Protocol::Blocks)->traits();
    ASSERT_FALSE(blocks.keeps_alpha);
    ASSERT_FALSE(blocks.needs_cell_size);
    ASSERT_FALSE(blocks.dithers);
    ASSERT_FALSE(blocks.pixel_limit);
    ASSERT_EQ(blocks.reserved_rows, 0u);

    const output::Traits sixel = presenter(output::Protocol::Sixel)->traits();
    ASSERT_FALSE(sixel.keeps_alpha);
    ASSERT_TRUE(sixel.needs_cell_size);
    ASSERT_FALSE(sixel.dithers);
    ASSERT_TRUE(sixel.pixel_limit);
    ASSERT_EQ(sixel.reserved_rows, 1u);

    const output::Traits direct = presenter(output::Protocol::Kitty)->traits();
    ASSERT_TRUE(direct.keeps_alpha);
    ASSERT_TRUE(direct.needs_cell_size);
    ASSERT_FALSE(direct.dithers);
    ASSERT_FALSE(direct.pixel_limit);
    ASSERT_EQ(direct.reserved_rows, 0u);
    ASSERT_TRUE(presenter(output::Protocol::Kitty, true)->traits().dithers);
}

TEST(protocol, pixels_per_cell_is_what_render_size_gives_a_cell)
{
    const terminal::CellMetrics cell{ 9, 18 };
    for (const output::Protocol protocol : { output::Protocol::Blocks, output::Protocol::Kitty })
    {
        const auto p = presenter(protocol);
        const output::PixelSize one = p->render_size({ 0, 0, 1, 1 }, cell);
        const output::PixelSize per_cell = p->pixels_per_cell(cell);
        ASSERT_EQ(per_cell.width, one.width);
        ASSERT_EQ(per_cell.height, one.height);
    }
    // Sixel cuts its height to whole six-pixel bands, so only its cell is the measure.
    const output::PixelSize sixel = presenter(output::Protocol::Sixel)->pixels_per_cell(cell);
    ASSERT_EQ(sixel.width, 9u);
    ASSERT_EQ(sixel.height, 18u);
}

// A kitty image sits above the text, so a screen clear leaves it; blocks and sixel draw into
// the cells the clear erases.
TEST(protocol, only_kitty_withdraws_a_shown_image)
{
    const terminal::CellMetrics cell{ 6, 6 };
    const auto kitty = presenter(output::Protocol::Kitty);
    ASSERT_TRUE(withdrawn(*kitty).empty());
    (void)encode(*kitty, TestImage(24, 12), cell);
    ASSERT_TRUE(withdrawn(*kitty) == "\033_Gq=2,a=d,d=I,i=1\033\\");
    ASSERT_TRUE(withdrawn(*kitty).empty());

    for (const output::Protocol protocol : { output::Protocol::Blocks, output::Protocol::Sixel })
    {
        const auto p = presenter(protocol);
        const output::PixelSize size = p->render_size({ 0, 0, 4, 2 }, cell);
        (void)encode(*p, TestImage(size.width, size.height), cell);
        ASSERT_TRUE(withdrawn(*p).empty());
    }
}
