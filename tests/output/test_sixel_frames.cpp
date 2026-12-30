// Frames that build on what the terminal already shows, and pictures split into several images.

#include "src/output/presenter.h"
#include "src/output/sixel/sixel.h"
#include "src/output/sixel/sixel_presenter.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/cielab.h"
#include "src/terminal/color.h"
#include "tests/output/sixel_scene.h"
#include "tests/output_test_util.h"
#include "tests/sixel_test_util.h"
#include "tests/test.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace
{
    Color shown_background(Color background = SIXEL_BACKGROUND)
    {
        return sixel::register_color(cielab_from_srgb8(background));
    }

    // Every part of the ball was painted by the last output, and nothing of an earlier one is left.
    void expect_nothing_stale(const SixelStage &stage, const SixelScreen &screen, const TestImage &image, int rung)
    {
        const uint32_t size = stage.pixel(rung);
        const Color background = shown_background();
        // These rungs give flat squares of this side larger pixels, which can mix the ball's edge
        // with the background or lose a small ball.
        const bool flat = rung >= 3 && rung <= 5;
        const uint32_t square = flat ? 6 : 1;
        const auto is_ball = [&](uint32_t x, uint32_t y)
        {
            const uint8_t *p = image.at(x, y);
            return !(Color{ p[0], p[1], p[2] } == SIXEL_BACKGROUND);
        };
        for (uint32_t top = 0; top < image.height; top += square)
        {
            for (uint32_t left = 0; left < image.width; left += square)
            {
                const uint32_t right = std::min(image.width, left + square);
                const uint32_t bottom = std::min(image.height, top + square);
                bool any = false;
                for (uint32_t y = top; y < bottom; y++)
                {
                    for (uint32_t x = left; x < right; x++)
                    {
                        any = any || is_ball(x, y);
                    }
                }
                // The corners of the square on the screen, which is enough as images are rectangles.
                const uint32_t x0 = left * size;
                const uint32_t y0 = top * size;
                const uint32_t x1 = std::min(stage.full().width, right * size) - 1;
                const uint32_t y1 = std::min(stage.full().height, bottom * size) - 1;
                for (const uint32_t y : { y0, y1 })
                {
                    for (const uint32_t x : { x0, x1 })
                    {
                        if (any)
                        {
                            const bool lost = flat && stage.shown(x, y) == background;
                            ASSERT_TRUE(lost || screen.painted_now(stage.left() + x, stage.top() + y));
                        }
                        else
                        {
                            ASSERT_TRUE(stage.shown(x, y) == background);
                        }
                    }
                }
            }
        }
    }

    SixelBall ball_at(float x, float y, float radius)
    {
        SixelBall ball;
        ball.x = x;
        ball.y = y;
        ball.radius = radius;
        return ball;
    }

    size_t painted_pixels(const SixelScreen &screen)
    {
        size_t count = 0;
        for (const SixelScreen::Image &image : screen.images())
        {
            count += static_cast<size_t>(image.frame.w) * static_cast<size_t>(image.frame.h);
        }
        return count;
    }

    // Pixels that hardly compress.
    TestImage noise(output::PixelSize size)
    {
        TestImage image(size.width, size.height);
        std::mt19937_64 random(7); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp) repeatable
        for (uint32_t y = 0; y < size.height; y++)
        {
            for (uint32_t x = 0; x < size.width; x++)
            {
                const auto bits = static_cast<uint32_t>(random());
                image.set(
                    x, y, static_cast<uint8_t>(bits), static_cast<uint8_t>(bits >> 8u),
                    static_cast<uint8_t>(bits >> 16u)
                );
            }
        }
        return image;
    }
} // namespace

TEST(sixel_frames, a_frame_draws_only_what_changed)
{
    SixelStage stage({});
    const auto whole = size_t{ stage.full().width } * stage.full().height;
    (void)stage.show(ball_at(0.4f, 0.4f, 0.12f), stage.best(), false);
    ASSERT_EQ(painted_pixels(stage.screen()), whole);

    // Inside the box around both balls, moved out to cells and whole bands.
    (void)stage.show(ball_at(0.5f, 0.4f, 0.12f), stage.best(), false);
    ASSERT_EQ(stage.screen().images().size(), 1u);
    const SixelScreen::Image &image = stage.screen().images()[0];
    ASSERT_TRUE(painted_pixels(stage.screen()) < whole / 4);
    ASSERT_EQ(image.x % 8, 0u);
    ASSERT_EQ(image.y % 16, 0u);
    ASSERT_EQ(image.frame.h % 6, 0);

    // A picture at rest and one after a lost screen are whole.
    (void)stage.show(ball_at(0.5f, 0.4f, 0.12f), stage.best(), true);
    ASSERT_EQ(painted_pixels(stage.screen()), whole);
    (void)stage.show(ball_at(0.52f, 0.4f, 0.12f), stage.best(), false);
    ASSERT_TRUE(painted_pixels(stage.screen()) < whole / 4);
    stage.presenter().forget(false);
    (void)stage.show(ball_at(0.52f, 0.4f, 0.12f), stage.best(), false);
    ASSERT_EQ(painted_pixels(stage.screen()), whole);

    // Another background shows everywhere.
    SixelBall bright = ball_at(0.52f, 0.4f, 0.12f);
    bright.background = { 200, 210, 220 };
    (void)stage.show(bright, stage.best(), false);
    ASSERT_EQ(painted_pixels(stage.screen()), whole);
    ASSERT_TRUE(stage.shown(0, 0) == shown_background(bright.background));
}

TEST(sixel_frames, a_picture_at_another_place_or_size_is_whole)
{
    terminal::Capabilities caps;
    caps.quirks.sixel_over_sixel = true;
    const auto p = output::make_sixel_presenter(caps, nullptr);
    const terminal::CellMetrics cell{ 8, 16 };
    const auto pixels = [&](terminal::CellRect area)
    {
        const output::PixelSize full = p->render_size(area, cell);
        std::string out;
        p->encode(draw_ball(full, full, ball_at(0.5f, 0.4f, 0.1f)).view(), area, cell, out);
        SixelScreen screen(800, 600, cell.width, cell.height);
        screen.take(out);
        return painted_pixels(screen);
    };
    const size_t whole = pixels({ 0, 0, 40, 15 });
    ASSERT_EQ(whole, size_t{ 320 } * 240);
    ASSERT_TRUE(pixels({ 0, 0, 40, 15 }) < whole / 4);
    ASSERT_EQ(pixels({ 1, 0, 40, 15 }), whole);
    ASSERT_EQ(pixels({ 1, 2, 40, 15 }), whole);
    ASSERT_EQ(pixels({ 1, 2, 50, 15 }), size_t{ 400 } * 240);
    ASSERT_TRUE(pixels({ 1, 2, 50, 15 }) < whole / 4);
}

// xterm frees an image only for one of the same place and size.
TEST(sixel_frames, every_image_has_the_same_place_without_images_over_others)
{
    SixelStage::Setup setup;
    setup.over = false;
    SixelStage stage(setup);
    for (int frame = 0; frame < 2 * (stage.best() + 1); frame++)
    {
        (void)stage.show(ball_at(0.3f + (0.03f * static_cast<float>(frame)), 0.4f, 0.1f), frame / 2, false);
        ASSERT_EQ(stage.screen().images().size(), 1u);
        const SixelScreen::Image &image = stage.screen().images()[0];
        ASSERT_EQ(image.x, stage.left());
        ASSERT_EQ(image.y, stage.top());
        ASSERT_EQ(image.frame.w, static_cast<int>(stage.full().width));
        ASSERT_EQ(image.frame.h, static_cast<int>(stage.full().height));
    }
}

TEST(sixel_frames, nothing_stale_remains_after_any_sequence)
{
    for (const uint32_t cell_height : { 16u, 19u })
    {
        SixelStage::Setup setup;
        setup.area = { .col = 3, .row = 1, .cols = 40, .rows = 14 };
        setup.cell = { .width = 9, .height = cell_height };
        SixelStage stage(setup);
        std::mt19937_64 random(3); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp) repeatable
        const auto share = [&random] { return static_cast<float>(random() % 1000) / 1000.0f; };
        SixelBall ball = ball_at(0.6f, 0.5f, 0.2f);
        int rung = stage.best();
        for (int frame = 0; frame < 150; frame++)
        {
            const auto what = static_cast<uint32_t>(random() % 16);
            if (what < 8)
            {
                ball.x += (share() - 0.5f) * 0.2f;
                ball.y += (share() - 0.5f) * 0.2f;
            }
            else if (what < 11)
            {
                ball = ball_at(0.2f + share(), share(), 0.02f + (0.3f * share()));
                ball.color = { static_cast<uint8_t>(random()), static_cast<uint8_t>(random()), 90 };
            }
            else if (what < 14)
            {
                rung = static_cast<int>(random() % (static_cast<uint32_t>(stage.best()) + 1));
            }
            const bool resting = random() % 5 == 0;
            const TestImage image = stage.draw(ball, rung);
            std::string out = stage.encode(image, rung, resting);
            if (resting && random() % 2 == 0)
            {
                // Given up after some of its images.
                std::uniform_int_distribution<size_t> anywhere(0, out.size() - 1);
                const size_t end = stage.presenter().cut(out, anywhere(random));
                stage.screen().take(out.substr(0, end));
                std::string rest;
                stage.presenter().abandon(rest);
                ASSERT_TRUE(rest.empty());
                continue;
            }
            stage.screen().take(out);
            expect_nothing_stale(stage, stage.screen(), image, rung);
        }
    }
}

TEST(sixel_frames, a_resting_picture_is_strips_with_room_between_them)
{
    struct Case
    {
        uint32_t most;
        uint32_t cell_height;
    };
    for (const Case &c : { Case{ 12, 16 }, Case{ 40, 20 }, Case{ 12, 37 } })
    {
        SixelStage::Setup setup;
        setup.area = { .col = 2, .row = 1, .cols = 80, .rows = 40 };
        setup.cell = { .width = 8, .height = c.cell_height };
        setup.most_images = c.most;
        SixelStage stage(setup);
        const TestImage picture = noise(stage.full());
        std::string out = stage.encode(picture, stage.best(), true);

        size_t begin = 0;
        uint32_t top = stage.top();
        size_t strips = 0;
        size_t largest = 0;
        bool between_bands = false;
        while (begin < out.size())
        {
            const size_t end = stage.presenter().cut(out, begin + 1);
            // From anywhere inside it is the same place, and from there on the next one.
            ASSERT_EQ(stage.presenter().cut(out, end - 1), end);
            ASSERT_EQ(stage.presenter().cut(out, end), end);
            stage.screen().take(out.substr(begin, end - begin));
            ASSERT_EQ(stage.screen().images().size(), 1u);
            const SixelScreen::Image &image = stage.screen().images()[0];
            ASSERT_EQ(image.y, top);
            ASSERT_EQ(top % setup.cell.height, 0u);
            between_bands = between_bands || image.frame.h % 6 != 0;
            top += static_cast<uint32_t>(image.frame.h);
            largest = std::max(largest, end - begin);
            begin = end;
            strips++;
            // A terminal may fill the last band, so only a strip with another one behind it can end inside.
            ASSERT_TRUE(begin < out.size() || image.frame.h % 6 == 0);
        }
        ASSERT_EQ(top, stage.top() + stage.full().height);
        ASSERT_TRUE(between_bands);
        // The last one can take in a few before it to start between two bands.
        ASSERT_TRUE(strips <= c.most && strips >= c.most * 3 / 4);
        ASSERT_TRUE(largest < out.size() / strips * 5 / 2);
    }
}

TEST(sixel_frames, a_frame_after_a_given_up_picture_is_whole)
{
    SixelStage stage({});
    const SixelBall ball = ball_at(0.4f, 0.4f, 0.12f);
    (void)stage.show(ball, stage.best(), false);
    std::string out = stage.encode(stage.draw(ball, stage.best()), stage.best(), true);
    stage.screen().take(out.substr(0, stage.presenter().cut(out, 1)));
    std::string rest;
    stage.presenter().abandon(rest);
    (void)stage.show(ball, stage.best(), false);
    ASSERT_EQ(painted_pixels(stage.screen()), size_t{ stage.full().width } * stage.full().height);
}

TEST(sixel_frames, every_image_stays_below_the_byte_limit)
{
    // What xterm 386 to 392 take, on a picture that needs more in one image.
    SixelStage::Setup setup;
    setup.area = { .col = 0, .row = 0, .cols = 90, .rows = 40 };
    setup.over = false;
    setup.max_bytes = 590000;
    SixelStage stage(setup);
    const TestImage image = noise(stage.full());
    for (const bool resting : { false, true })
    {
        const std::string out = stage.encode(image, stage.best(), resting);
        ASSERT_TRUE(out.size() > setup.max_bytes);
        stage.screen().take(out);
        ASSERT_TRUE(stage.screen().images().size() > 1 && stage.screen().images().size() <= 12);
        size_t colors = 0;
        for (const SixelScreen::Image &shown : stage.screen().images())
        {
            ASSERT_TRUE(shown.bytes <= setup.max_bytes);
            colors = std::max(colors, static_cast<size_t>(std::ranges::count(shown.frame.defined, true)));
        }
        ASSERT_TRUE(colors > (resting ? 240u : 120u));
        ASSERT_EQ(painted_pixels(stage.screen()), size_t{ stage.full().width } * stage.full().height);
    }
}

TEST(sixel_frames, a_picture_too_large_for_every_split_loses_colors)
{
    SixelStage::Setup setup;
    setup.area = { .col = 0, .row = 0, .cols = 40, .rows = 6 };
    setup.over = false;
    SixelStage free(setup);
    const TestImage image = noise(free.full());
    for (const bool resting : { false, true })
    {
        free.screen().take(free.encode(image, free.best(), resting));
        size_t bytes = 0;
        for (const SixelScreen::Image &shown : free.screen().images())
        {
            bytes += shown.bytes;
        }
        // Two images fit into the height, and half the picture does not fit into this.
        setup.max_bytes = static_cast<uint32_t>(bytes / 3);
        SixelStage stage(setup);
        stage.screen().take(stage.encode(image, stage.best(), resting));
        ASSERT_EQ(stage.screen().images().size(), resting ? 3u : 2u);
        for (const SixelScreen::Image &shown : stage.screen().images())
        {
            ASSERT_TRUE(shown.bytes <= setup.max_bytes);
            ASSERT_TRUE(std::ranges::count(shown.frame.defined, true) <= (resting ? 125 : 64));
        }
        // A cleared screen starts over with all colors.
        stage.presenter().forget(false);
        const SixelBall ball = ball_at(0.5f, 0.5f, 0.2f);
        const TestImage simple = stage.draw(ball, stage.best());
        ASSERT_TRUE(
            stage.encode(simple, stage.best(), resting) == SixelStage(setup).encode(simple, stage.best(), resting)
        );
    }
}

TEST(sixel_frames, a_busy_frame_does_not_take_the_colors_of_a_picture_at_rest)
{
    SixelStage::Setup setup;
    setup.over = false;
    setup.max_bytes = 25000;
    SixelStage stage(setup);
    const TestImage simple = stage.draw(ball_at(0.4f, 0.4f, 0.3f), stage.best());
    const auto colors = [&](const TestImage &image, bool resting)
    {
        stage.screen().take(stage.encode(image, stage.best(), resting));
        size_t most = 0;
        for (const SixelScreen::Image &shown : stage.screen().images())
        {
            most = std::max(most, static_cast<size_t>(std::ranges::count(shown.frame.defined, true)));
        }
        return most;
    };
    const size_t exact = colors(simple, true);
    const size_t moving = colors(simple, false);
    ASSERT_TRUE(colors(noise(stage.full()), false) < moving / 2);
    ASSERT_TRUE(colors(simple, false) < moving / 2);
    ASSERT_EQ(colors(simple, true), exact);
    ASSERT_TRUE(colors(simple, false) > moving * 3 / 4);
}

TEST(sixel_frames, a_limit_nothing_meets_ends_at_the_fewest_colors)
{
    SixelStage::Setup setup;
    setup.over = false;
    setup.max_bytes = 100;
    SixelStage stage(setup);
    stage.screen().take(stage.encode(noise(stage.full()), stage.best(), false));
    // 318 rows with a place every 48.
    ASSERT_EQ(stage.screen().images().size(), 7u);
    for (const SixelScreen::Image &shown : stage.screen().images())
    {
        ASSERT_TRUE(std::ranges::count(shown.frame.defined, true) <= 8);
    }
}

// The places have to stay, since xterm frees an image only for one of the same place and size.
TEST(sixel_frames, the_number_of_images_only_grows_until_the_screen_is_lost)
{
    SixelStage::Setup setup;
    setup.over = false;
    setup.max_bytes = 60000;
    SixelStage stage(setup);
    const TestImage simple = stage.draw(ball_at(0.4f, 0.4f, 0.1f), stage.best());
    const TestImage busy = noise(stage.full());
    const auto images = [&](const TestImage &image)
    {
        stage.screen().take(stage.encode(image, stage.best(), false));
        return stage.screen().images().size();
    };
    ASSERT_EQ(images(simple), 1u);
    const size_t grown = images(busy);
    ASSERT_TRUE(grown > 1);
    ASSERT_EQ(images(simple), grown);
    stage.presenter().forget(false);
    ASSERT_EQ(images(simple), 1u);
}

TEST(sixel_frames, clears_the_screen_in_front_of_whole_moving_frames_only)
{
    SixelStage::Setup setup;
    setup.area = { .col = 0, .row = 0, .cols = 20, .rows = 8 };
    setup.clear_every = 3;
    SixelStage stage(setup);
    SixelBall ball = ball_at(0.3f, 0.4f, 0.1f);
    const auto step = [&](bool resting)
    {
        ball.x += 0.01f;
        (void)stage.show(ball, stage.best(), resting);
        const bool cleared = stage.screen().clears() != 0;
        if (cleared)
        {
            ASSERT_EQ(painted_pixels(stage.screen()), size_t{ stage.full().width } * stage.full().height);
        }
        return cleared ? 'C' : '-';
    };
    std::string seen;
    for (const char kind : std::string("mmmmmmrrrrmmmm"))
    {
        seen += step(kind == 'r');
    }
    // The pictures at rest count, but the clear waits for a moving frame.
    ASSERT_EQ(seen, "---C------C--C");
    stage.presenter().forget(false);
    seen.clear();
    for (int i = 0; i < 4; i++)
    {
        seen += step(false);
    }
    ASSERT_EQ(seen, "---C");
}
