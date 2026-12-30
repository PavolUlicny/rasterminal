#include "src/output/sixel/sixel_presenter.h"

#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "tests/output/sixel_scene.h"
#include "tests/output_test_util.h"
#include "tests/sixel_test_util.h"
#include "tests/test.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace
{
    using output::Presenter;
    using terminal::CellMetrics;
    using terminal::CellRect;

    std::unique_ptr<Presenter> sixel_presenter(uint32_t registers = 0, uint32_t max_w = 0, uint32_t max_h = 0)
    {
        terminal::Capabilities caps;
        caps.sixel = true;
        caps.sixel_registers = registers;
        caps.sixel_max_width = max_w;
        caps.sixel_max_height = max_h;
        return output::make_sixel_presenter(caps, nullptr);
    }

    std::string encode(Presenter &p, const TestImage &img, CellRect area = { 0, 0, 10, 4 }, CellMetrics cell = {})
    {
        std::string out;
        p.encode(img.view(), area, cell, out);
        return out;
    }

    // A picture of the most rows the smaller list is for, or of more.
    SixelStage::Setup setup_of(bool tall)
    {
        SixelStage::Setup setup;
        setup.area = tall ? CellRect{ .col = 1, .row = 2, .cols = 60, .rows = 102 }
                          : CellRect{ .col = 1, .row = 2, .cols = 60, .rows = 30 };
        return setup;
    }
} // namespace

TEST(sixel_presenter, render_size_follows_the_sixel_geometry)
{
    const auto p = sixel_presenter();
    const output::PixelSize zero = p->render_size({ 0, 0, 80, 24 }, {});
    ASSERT_EQ(zero.width, 0u);
    ASSERT_EQ(zero.height, 0u);
    const output::PixelSize half = p->render_size({ 0, 0, 80, 24 }, { 8, 0 });
    ASSERT_EQ(half.width, 0u);

    // 23 rows of 16 px is 368, cut to whole six-pixel bands.
    const output::PixelSize full = p->render_size({ 0, 0, 80, 23 }, { 8, 16 });
    ASSERT_EQ(full.width, 640u);
    ASSERT_EQ(full.height, 366u);

    // xterm discards an image past its reported limits.
    const auto limited = sixel_presenter(0, 300, 200);
    const output::PixelSize capped = limited->render_size({ 0, 0, 80, 23 }, { 8, 16 });
    ASSERT_EQ(capped.width, 300u);
    ASSERT_EQ(capped.height, 198u);

    // The longest side stays within 8192 pixels, keeping the aspect ratio.
    const output::PixelSize huge = p->render_size({ 0, 0, 2000, 10 }, { 10, 20 });
    ASSERT_EQ(huge.width, 8192u);
    ASSERT_EQ(huge.height, 78u);
    // A short side that scales below one pixel keeps one; 8192 rows end in a partial band.
    const output::PixelSize thin = p->render_size({ 0, 0, 1, 2000 }, { 1, 10 });
    ASSERT_EQ(thin.width, 1u);
    ASSERT_EQ(thin.height, 8190u);
}

// WezTerm reports the window's size as the limit, so it changes when the window does. The same
// answer again must not cost a relayout.
TEST(sixel_presenter, a_new_pixel_limit_refits_the_image)
{
    const auto p = sixel_presenter(0, 300, 200);
    ASSERT_FALSE(p->set_pixel_limit({ 300, 200 }));
    ASSERT_TRUE(p->set_pixel_limit({ 600, 400 }));
    const output::PixelSize grown = p->render_size({ 0, 0, 80, 23 }, { 8, 16 });
    ASSERT_EQ(grown.width, 600u);
    ASSERT_EQ(grown.height, 366u);
    ASSERT_FALSE(p->set_pixel_limit({ 600, 400 }));
}

// A 120x60 image covers 12 of the area's 20 columns and 3 of its 10 rows, so 4 columns and 3
// rows stay free before it.
TEST(sixel_presenter, image_is_centered_in_the_area)
{
    const CellRect area{ 5, 2, 20, 10 };
    const CellMetrics cell{ 10, 20 };
    const auto p = sixel_presenter(0, 120, 60);
    const output::PixelSize size = p->render_size(area, cell);
    ASSERT_EQ(size.width, 120u);
    ASSERT_EQ(size.height, 60u);
    const std::string out = encode(*p, TestImage(size.width, size.height), area, cell);
    ASSERT_TRUE(out.starts_with("\033[6;10H\033P"));

    // An image filling the area starts at its origin.
    const output::PixelSize whole = p->render_size(area, { 6, 6 });
    ASSERT_EQ(whole.width, 120u);
    ASSERT_EQ(whole.height, 60u);
    ASSERT_TRUE(encode(*p, TestImage(whole.width, whole.height), area, { 6, 6 }).starts_with("\033[3;6H\033P"));
}

TEST(sixel_presenter, unknown_cell_size_places_the_image_at_the_area_origin)
{
    const auto p = sixel_presenter();
    ASSERT_TRUE(encode(*p, TestImage(8, 12), { 3, 1, 40, 20 }).starts_with("\033[2;4H\033P"));
}

TEST(sixel_presenter, empty_area_or_image_emits_nothing)
{
    const auto p = sixel_presenter();
    ASSERT_TRUE(encode(*p, TestImage(8, 12), { 0, 0, 10, 0 }).empty());
    ASSERT_TRUE(encode(*p, TestImage(8, 12), { 0, 0, 0, 4 }).empty());
    ASSERT_TRUE(encode(*p, TestImage(8, 0)).empty());
    ASSERT_EQ(p->stats().bytes, 0u);
    const std::string out = encode(*p, TestImage(8, 12));
    ASSERT_EQ(p->stats().bytes, out.size());
}

TEST(sixel_presenter, tells_the_app_what_to_expect)
{
    const auto p = sixel_presenter();
    const output::Traits traits = p->traits();
    // The best moving frame has fewer colors than the picture that stays.
    ASSERT_FALSE(traits.moving_is_exact);
    ASSERT_EQ(traits.reserved_rows, 1u);
    for (const uint32_t height : { 600u, 1602u })
    {
        const std::span<const output::Rung> rungs = p->rungs({ 800, height });
        ASSERT_EQ(rungs.size(), 12u);
        ASSERT_EQ(rungs[static_cast<size_t>(traits.first_rung)].look, 0.06);
    }
}

TEST(sixel_presenter, rungs_grow_and_equal_ones_disappear)
{
    size_t before = 0;
    for (const uint32_t registers : { 2u, 8u, 16u, 32u, 64u, 100u, 256u })
    {
        const auto p = sixel_presenter(registers);
        for (const uint32_t height : { 600u, 1602u })
        {
            const std::span<const output::Rung> rungs = p->rungs({ 800, height });
            ASSERT_TRUE(static_cast<size_t>(p->traits().first_rung) < rungs.size());
            for (size_t i = 1; i < rungs.size(); i++)
            {
                ASSERT_TRUE(rungs[i].cost > rungs[i - 1].cost && rungs[i].look > rungs[i - 1].look);
                ASSERT_TRUE(rungs[i].pixels >= rungs[i - 1].pixels);
            }
            ASSERT_EQ(rungs.back().cost, 1.0);
            ASSERT_EQ(rungs.back().look, 1.0);
            ASSERT_EQ(rungs.back().pixels, 1.0);
        }
        const size_t count = p->rungs({ 800, 600 }).size();
        ASSERT_TRUE(count >= before);
        before = count;
    }
    // 48, 64, 96 and 128 colors are the same with 32 registers, and 64 and 128 of larger pixels.
    ASSERT_EQ(sixel_presenter(32)->rungs({ 800, 600 }).size(), 8u);
    ASSERT_EQ(before, 12u);
}

TEST(sixel_presenter, motion_size_rounds_up)
{
    const auto p = sixel_presenter();
    // 325x198 pixels.
    const CellRect area{ 0, 0, 25, 10 };
    const CellMetrics cell{ 13, 20 };
    const auto check = [&](int rung, uint32_t width, uint32_t height)
    {
        const output::PixelSize size = p->motion_size(rung, area, cell);
        ASSERT_EQ(size.width, width);
        ASSERT_EQ(size.height, height);
    };
    check(0, 14, 9);
    check(1, 28, 17);
    check(2, 55, 33);
    check(3, 163, 99);
    check(11, 325, 198);
}

TEST(sixel_presenter, colors_far_apart_come_back_as_they_were)
{
    TestImage img(8, 12);
    img.fill(10, 20, 30);
    img.set(3, 2, 200, 100, 50);
    for (uint32_t x = 0; x < 8; x++)
    {
        img.set(x, 9, 40, 200, 60);
    }
    for (const bool resting : { false, true })
    {
        const auto p = sixel_presenter();
        p->set_rung(11, resting);
        SixelScreen screen(8, 12, 1, 1);
        screen.take(encode(*p, img));
        for (uint32_t y = 0; y < 12; y++)
        {
            for (uint32_t x = 0; x < 8; x++)
            {
                const uint8_t *want = img.at(x, y);
                ASSERT_TRUE(screen.at(x, y) == sixel::register_color(cielab_from_srgb8({ want[0], want[1], want[2] })));
            }
        }
    }
}

// The first picture of a window and the first after a resize, with the rung the governor has then.
TEST(sixel_presenter, every_rung_shows_the_picture_at_its_place)
{
    for (const uint32_t registers : { 16u, 256u, 1024u })
    {
        for (const bool tall : { false, true })
        {
            SixelStage::Setup setup = setup_of(tall);
            setup.registers = registers;
            const SixelStage list(setup);
            for (int rung = 0; rung <= list.best(); rung++)
            {
                for (const bool resting : { false, true })
                {
                    SixelStage stage(setup);
                    const TestImage image = stage.show({}, rung, resting);
                    uint32_t bottom = stage.top();
                    for (const SixelScreen::Image &shown : stage.screen().images())
                    {
                        ASSERT_EQ(shown.x, stage.left());
                        ASSERT_EQ(shown.y, bottom);
                        ASSERT_EQ(shown.frame.w, static_cast<int>(stage.full().width));
                        ASSERT_EQ(shown.frame.h % 6, 0);
                        bottom += static_cast<uint32_t>(shown.frame.h);
                        for (size_t reg = registers; reg < shown.frame.defined.size(); reg++)
                        {
                            ASSERT_FALSE(shown.frame.defined[reg]);
                        }
                    }
                    ASSERT_EQ(bottom, stage.top() + stage.full().height);
                    const double error = stage.error(image, rung);
                    if (error > (registers == 16 ? 2.0 : 1.2))
                    {
                        ASSERT_FAIL(
                            std::to_string(registers) + " registers, rung " + std::to_string(rung) + ": " +
                            std::to_string(error) + " dE"
                        );
                    }
                }
            }
        }
    }
}

// The bytes and errors to compare with are those of a palette of 24 to 64 colors fitted to each frame,
// without dithering, on the same pictures.
TEST(sixel_presenter, finer_colors_or_fewer_bytes_than_a_plain_palette)
{
    struct Case
    {
        SixelBall ball;
        double bytes = 0;
        double error = 0;
    };
    SixelBall light;
    light.color = { 60, 130, 220 };
    light.background = { 240, 240, 236 };
    SixelBall close;
    close.color = { 150, 170, 90 };
    close.radius = 1.6f;
    const std::array<Case, 3> cases{ {
        { .ball = {}, .bytes = 13285, .error = 0.750 },
        { .ball = light, .bytes = 14406, .error = 0.783 },
        { .ball = close, .bytes = 23170, .error = 1.311 },
    } };
    for (const Case &c : cases)
    {
        const auto check = [&](int rung, bool resting, double most_bytes, double most_error)
        {
            SixelStage stage({});
            const std::string out = stage.encode(stage.draw(c.ball, rung), rung, resting);
            stage.screen().take(out);
            const double error = stage.error(stage.draw(c.ball, stage.best()), stage.best());
            ASSERT_TRUE(static_cast<double>(out.size()) < most_bytes * c.bytes);
            ASSERT_TRUE(error < most_error * c.error);
        };
        check(5, false, 0.85, 1.6);
        check(8, false, 2.0, 0.85);
        check(11, true, 3.7, 0.8);
    }
}

// The windows on both sides of the size where the list changes.
TEST(sixel_presenter, a_resize_across_the_lists_keeps_place_and_size)
{
    const auto p = sixel_presenter(256);
    const CellMetrics cell{ 8, 16 };
    int count = 0;
    for (const uint32_t rows : { 99u, 101u, 100u, 102u })
    {
        const CellRect area{ 0, 0, 20, rows };
        p->forget(false);
        const output::PixelSize full = p->render_size(area, cell);
        for (int rung = 0; rung < static_cast<int>(p->rungs(full).size()); rung++)
        {
            const output::PixelSize size = p->motion_size(rung, area, cell);
            SixelScreen screen(full.width, (rows + 1) * cell.height, cell.width, cell.height);
            p->set_rung(rung, false);
            p->forget(false);
            screen.take(encode(*p, draw_ball(size, full, {}), area, cell));
            ASSERT_EQ(screen.images().size(), 1u);
            ASSERT_EQ(screen.images()[0].x + screen.images()[0].y, 0u);
            ASSERT_EQ(screen.images()[0].frame.w, static_cast<int>(full.width));
            ASSERT_EQ(screen.images()[0].frame.h, static_cast<int>(full.height));
            count++;
        }
    }
    ASSERT_EQ(count, 48);
}

// What no character covers, which includes rows a terminal adds below, has the background's color.
TEST(sixel_presenter, register_zero_is_the_background)
{
    // It covers the lower rows, so some strips have no background in them.
    SixelBall ball;
    ball.x = 0.75f;
    ball.y = 1.6f;
    ball.radius = 1.3f;
    SixelStage stage({});
    for (const bool resting : { false, true })
    {
        for (int rung = 0; rung <= stage.best(); rung++)
        {
            (void)stage.show(ball, rung, resting);
            for (const SixelScreen::Image &image : stage.screen().images())
            {
                const SixelRgb zero = image.frame.palette[0];
                const Color want = sixel::register_color(cielab_from_srgb8(SIXEL_BACKGROUND));
                ASSERT_EQ(zero.r, static_cast<int>(sixel::channel_pct(want.r)));
                ASSERT_EQ(zero.g, static_cast<int>(sixel::channel_pct(want.g)));
                ASSERT_EQ(zero.b, static_cast<int>(sixel::channel_pct(want.b)));
            }
        }
    }
}

// The rows of a pixel that is two rows high take turns between two colors in a smooth area.
TEST(sixel_presenter, larger_pixels_mix_colors_too)
{
    SixelStage stage({});
    const int rung = 7;
    ASSERT_EQ(stage.pixel(rung), 2u);
    SixelBall slow; // few codes from pixel to pixel
    slow.radius = 3.0f;
    (void)stage.show(slow, rung, false);
    size_t mixed = 0;
    for (uint32_t y = 0; y < stage.full().height; y += 2)
    {
        for (uint32_t x = 0; x < stage.full().width; x += 2)
        {
            ASSERT_TRUE(stage.shown(x, y) == stage.shown(x + 1, y));
            mixed += static_cast<size_t>(!(stage.shown(x, y) == stage.shown(x, y + 1)));
        }
    }
    ASSERT_TRUE(mixed > 500);
}

TEST(sixel_presenter, bytes_do_not_depend_on_the_pool)
{
    platform::ThreadPool one(1);
    platform::ThreadPool four(4);
    platform::ThreadPool sixteen(16);
    std::vector<std::string> want;
    for (platform::ThreadPool *pool : { static_cast<platform::ThreadPool *>(nullptr), &one, &four, &sixteen })
    {
        SixelStage::Setup setup;
        setup.pool = pool;
        SixelStage stage(setup);
        std::vector<std::string> got;
        for (int frame = 0; frame < 30; frame++)
        {
            SixelBall ball;
            ball.x += 0.02f * static_cast<float>(frame);
            if (frame > 20)
            {
                ball.color = { 40, 90, 220 };
            }
            const int rung = frame % (stage.best() + 1);
            got.push_back(stage.encode(stage.draw(ball, rung), rung, frame % 7 == 6));
        }
        if (want.empty())
        {
            want = got;
        }
        ASSERT_TRUE(got == want);
    }
}

TEST(sixel_presenter, neither_padding_nor_alpha_is_read)
{
    const output::PixelSize size{ 100, 60 };
    const TestImage plain = draw_ball(size, size, {});
    TestImage other(size.width, size.height, 7);
    for (uint32_t y = 0; y < size.height; y++)
    {
        for (uint32_t x = 0; x < size.width; x++)
        {
            const uint8_t *p = plain.at(x, y);
            other.set(x, y, p[0], p[1], p[2], static_cast<uint8_t>((x * 37) + y));
        }
    }
    other.alpha = true;
    for (const bool resting : { false, true })
    {
        const auto a = sixel_presenter();
        const auto b = sixel_presenter();
        a->set_rung(11, resting);
        b->set_rung(11, resting);
        ASSERT_TRUE(encode(*a, plain) == encode(*b, other));
    }
}

// A palette that changed from frame to frame would make a still scene shimmer.
TEST(sixel_presenter, a_scene_that_stands_still_stops_changing)
{
    SixelStage::Setup setup;
    setup.over = false;
    for (const int rung : { 2, 7, 11 })
    {
        SixelStage stage(setup);
        const TestImage image = stage.draw({}, rung);
        std::string last;
        int changes = 0;
        for (int frame = 0; frame < 12; frame++)
        {
            const std::string out = stage.encode(image, rung, false);
            changes += out == last ? 0 : 1;
            last = out;
        }
        ASSERT_TRUE(changes <= 6);
        ASSERT_TRUE(stage.encode(image, rung, false) == last);
    }
}

TEST(sixel_presenter, a_scene_cut_gets_its_own_colors_at_once)
{
    SixelBall other;
    other.color = { 40, 90, 220 };
    for (const Color background : { SIXEL_BACKGROUND, Color{ 240, 240, 236 } })
    {
        other.background = background;
        for (const int rung : { 2, 8, 11 })
        {
            SixelStage stage({});
            SixelBall moving;
            for (int frame = 0; frame < 4; frame++)
            {
                moving.x += 0.01f;
                (void)stage.show(moving, rung, false);
            }
            const TestImage image = stage.show(other, rung, false);
            SixelStage fresh({});
            (void)fresh.show(other, rung, false);
            ASSERT_NEAR(stage.error(image, rung), fresh.error(image, rung), 0.02);
        }
    }
}

// A moving frame has the palette of the one before it, and colors only follow what is visibly off, so
// it is not as close as a palette of its own.
TEST(sixel_presenter, a_moving_palette_follows_the_scene)
{
    for (const int rung : { 2, 8, 11 })
    {
        SixelStage stage({});
        SixelBall ball;
        for (int frame = 0; frame < 40; frame++)
        {
            ball.x += 0.01f;
            ball.color.r = static_cast<uint8_t>(214 - (4 * frame));
            ball.color.b = static_cast<uint8_t>(52 + (4 * frame));
            const TestImage image = stage.show(ball, rung, false);
            SixelStage fresh({});
            (void)fresh.show(ball, rung, false);
            ASSERT_TRUE(stage.error(image, rung) < fresh.error(image, rung) * 1.6);
        }
    }
}
