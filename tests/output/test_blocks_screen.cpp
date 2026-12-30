#include "src/output/blocks/blocks.h"

#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"
#include "src/output/blocks/cell_fit.h"
#include "src/output/presenter.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/terminal/terminals.h"
#include "tests/output/cell_screen.h"
#include "tests/output_test_util.h"
#include "tests/random.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

// What the text leaves on a terminal, over pictures that move.
namespace
{
    using output::BlocksOptions;
    using output::Presenter;
    using terminal::BlockGlyphs;
    using terminal::CellRect;

    // A shaded disc that moves over a gradient, stripes that stand still, and noise that changes
    // every other frame.
    TestImage scene(uint32_t columns, uint32_t rows, bool coarse, int frame)
    {
        const uint32_t shrink = coarse ? 2 : 1;
        TestImage image(columns * 4 / shrink, rows * 8 / shrink, 12);
        const auto width = static_cast<int>(columns * 4);
        const auto height = static_cast<int>(rows * 8);
        std::mt19937 random(static_cast<uint32_t>(frame / 2));
        for (uint32_t row = 0; row < image.height; row++)
        {
            for (uint32_t column = 0; column < image.width; column++)
            {
                const auto x = static_cast<int>(column * shrink);
                const auto y = static_cast<int>(row * shrink);
                const int dx = x - (width / 4) - (frame * 3);
                const int dy = y - (height / 2) + frame;
                const int radius = (height / 3) + 1;
                int red = 40 + (y * 20 / height);
                int green = red + 2;
                int blue = red + 8;
                if ((dx * dx) + (dy * dy) < radius * radius)
                {
                    red = 220 - (dy * 60 / radius);
                    green = 120 + (dx * 90 / radius);
                    blue = 60;
                }
                else if (x > width * 3 / 4 && (x + y) % 11 < 4)
                {
                    red = green = blue = 200;
                }
                else if (x < width / 8)
                {
                    red = green = blue = static_cast<int>(random_below(random, 256));
                }
                image.set(
                    column, row, static_cast<uint8_t>(red), static_cast<uint8_t>(green), static_cast<uint8_t>(blue)
                );
            }
        }
        return image;
    }

    int best_rung(const Presenter &presenter)
    {
        return static_cast<int>(presenter.rungs({}).size()) - 1;
    }

    // Of the background and of the foreground.
    using Colors = std::array<std::array<int, 3>, 2>;

    uint32_t covered_by(int shape)
    {
        uint32_t covered = 0;
        for (int sample = 31; sample >= 0; sample--)
        {
            covered = (covered << 1U) | (blocks::covers(shape, sample % 4, sample / 4) ? 1U : 0U);
        }
        return covered;
    }

    // The mean of each region, as the terminal shows it.
    Colors means(const uint8_t *samples, size_t stride, uint32_t covered, const blocks::ColorCodes &codes)
    {
        Colors sums{};
        std::array<int, 2> counts{};
        for (size_t sample = 0; sample < 32; sample++)
        {
            const size_t region = (covered >> sample) & 1U;
            counts[region]++;
            for (size_t channel = 0; channel < 3; channel++)
            {
                sums[region][channel] += samples[((sample / 4) * stride) + ((sample % 4) * 4) + channel];
            }
        }
        Colors colors{};
        for (size_t region = 0; region < 2 && counts[region] > 0; region++)
        {
            const auto mean = [&](size_t channel)
            { return static_cast<int16_t>((sums[region][channel] + (counts[region] / 2)) / counts[region]); };
            const blocks::Channels nearest = codes.channels(codes.code({ mean(0), mean(1), mean(2), 0 }));
            colors[region] = { nearest[0], nearest[1], nearest[2] };
        }
        return colors;
    }

    int error_in(const uint8_t *samples, size_t stride, uint32_t covered, const Colors &colors)
    {
        int error = 0;
        for (size_t sample = 0; sample < 32; sample++)
        {
            const std::array<int, 3> &color = colors[(covered >> sample) & 1U];
            for (size_t channel = 0; channel < 3; channel++)
            {
                const int apart = samples[((sample / 4) * stride) + ((sample % 4) * 4) + channel] - color[channel];
                error += apart * apart;
            }
        }
        return error;
    }

    // One presenter and both kinds of terminals, with a row below the picture for other text.
    class Shown
    {
      public:
        Shown(const BlocksOptions &options, CellRect area, bool coarse, platform::ThreadPool *pool = nullptr)
            : m_options(options), m_area(area), m_coarse(coarse),
              presenter(output::make_blocks_presenter(options, pool)), m_stays(make_screen(CellScreen::Margin::Stays)),
              m_beyond(make_screen(CellScreen::Margin::Beyond))
        {
        }

        void write(std::string_view text)
        {
            m_stays.write(text);
            m_beyond.write(text);
            if (m_stays.cells() != m_beyond.cells())
            {
                ASSERT_FAIL("the margin makes a difference");
            }
            ASSERT_TRUE(m_stays.resets_colors());
        }

        // The text of a moving frame, which is on both screens then.
        std::string move(int rung, int frame)
        {
            std::string out;
            presenter->set_rung(rung, false);
            presenter->encode(image(frame).view(), m_area, {}, out);
            ASSERT_EQ(presenter->stats().bytes, out.size());
            write(out);
            return out;
        }

        // The text of a resting picture, which is on no screen yet.
        std::string rest(int rung, int frame)
        {
            std::string out;
            presenter->set_rung(rung, true);
            presenter->encode(image(frame).view(), m_area, {}, out);
            return out;
        }

        // Puts out parts of about `size` bytes until `count` went out, with other text in between.
        // Returns where it stopped.
        size_t send(std::string &picture, size_t size, size_t count = SIZE_MAX)
        {
            size_t sent = 0;
            for (size_t i = 0; i < count && sent < picture.size(); i++)
            {
                const size_t end = presenter->cut(picture, std::min(picture.size(), sent + size));
                ASSERT_TRUE(end > sent && end <= picture.size());
                std::string part;
                presenter->append_part(part, std::string_view(picture).substr(sent, end - sent), end == picture.size());
                write(part);
                write("\033[" + std::to_string(m_area.row + m_area.rows + 1) + ";1H\033[38;2;1;2;3;48;5;99m \033[0m");
                sent = end;
            }
            return sent;
        }

        void rest_whole(int rung, int frame)
        {
            std::string picture = rest(rung, frame);
            if (picture.empty())
            {
                presenter->append_part(picture, {}, true);
                ASSERT_TRUE(picture.empty());
                return;
            }
            ASSERT_EQ(send(picture, SIZE_MAX / 2), picture.size());
        }

        // Every cell is what a first frame of that picture draws.
        void expect_exact(int frame)
        {
            Shown fresh(m_options, m_area, m_coarse);
            fresh.rest_whole(best_rung(*fresh.presenter), frame);
            for (uint32_t row = m_area.row; row < m_area.row + m_area.rows; row++)
            {
                for (uint32_t column = m_area.col; column < m_area.col + m_area.cols; column++)
                {
                    if (!(m_stays.cell(column, row) == fresh.m_stays.cell(column, row)))
                    {
                        ASSERT_FAIL("cell " + std::to_string(column) + "," + std::to_string(row) + " is stale");
                    }
                }
            }
        }

        // The largest difference of a channel between a region of a cell and the mean of the image there.
        [[nodiscard]] int farthest_off(int frame) const
        {
            const TestImage picture = scene(m_area.cols, m_area.rows, false, frame);
            const blocks::ColorCodes codes(ColorMode::TrueColor);
            int farthest = 0;
            for (uint32_t i = 0; i < m_area.cols * m_area.rows; i++)
            {
                const uint32_t column = i % m_area.cols;
                const uint32_t row = i / m_area.cols;
                const CellScreen::Cell &cell = m_stays.cell(m_area.col + column, m_area.row + row);
                const Colors wanted = means(picture.at(column * 4, row * 8), picture.stride, cell.covered, codes);
                const Colors shown = { channels_of(cell.back), channels_of(cell.fore) };
                for (size_t region = 0; region < (cell.covered == 0 ? 1 : 2); region++)
                {
                    for (size_t channel = 0; channel < 3; channel++)
                    {
                        farthest = std::max(farthest, std::abs(wanted[region][channel] - shown[region][channel]));
                    }
                }
            }
            return farthest;
        }

        [[nodiscard]] TestImage image(int frame) const { return scene(m_area.cols, m_area.rows, m_coarse, frame); }
        [[nodiscard]] const CellScreen &screen() const { return m_stays; }
        void set_area(CellRect area)
        {
            m_area = area;
            m_stays = make_screen(CellScreen::Margin::Stays);
            m_beyond = make_screen(CellScreen::Margin::Beyond);
        }

      private:
        [[nodiscard]] CellScreen make_screen(CellScreen::Margin margin) const
        {
            return { m_area.col + m_area.cols,
                     m_area.row + m_area.rows + 1,
                     { .margin = margin, .erases_in_color = m_options.erases_in_color } };
        }

        BlocksOptions m_options;
        CellRect m_area;
        bool m_coarse;

      public:
        std::unique_ptr<Presenter> presenter;

      private:
        CellScreen m_stays;
        CellScreen m_beyond;
    };

    struct Setup
    {
        BlocksOptions options;
        bool coarse = false;
    };

    // Both character sets, both kinds of color, both sizes of image, with and without erasing.
    std::vector<Setup> setups()
    {
        std::vector<Setup> all;
        for (const BlockGlyphs glyphs : { BlockGlyphs::Full, BlockGlyphs::Reduced })
        {
            for (const ColorMode color : { ColorMode::TrueColor, ColorMode::Palette256 })
            {
                for (const bool coarse : { false, true })
                {
                    all.push_back({ .options = { .color = color, .glyphs = glyphs, .erases_in_color = coarse },
                                    .coarse = coarse });
                }
            }
        }
        all.push_back({ .options = { .glyphs = BlockGlyphs::Full, .erases_in_color = true, .slow_new_cells = true } });
        all.push_back({ .options = { .glyphs = BlockGlyphs::Reduced, .slow_new_cells = true }, .coarse = true });
        return all;
    }

    // Not a multiple of any area, and at the right edge of the terminal.
    constexpr CellRect AREA = { 3, 2, 37, 13 };
} // namespace

TEST(blocks_screen, a_resting_picture_is_exact_after_every_rung)
{
    for (const Setup &setup : setups())
    {
        Shown shown(setup.options, AREA, setup.coarse);
        int frame = 0;
        for (int rung = 0; rung <= best_rung(*shown.presenter); rung++)
        {
            for (int i = 0; i < 4; i++)
            {
                (void)shown.move(rung, frame++);
            }
            shown.rest_whole(best_rung(*shown.presenter), frame);
            shown.expect_exact(frame);
        }
        const uint32_t allowed = setup.options.glyphs == BlockGlyphs::Full ? 0xFFF1FEFFU & ~0x000E0100U : 0x00001010U;
        ASSERT_EQ(shown.screen().drawn() & ~allowed, 0u);
    }
}

TEST(blocks_screen, an_exact_picture_has_the_characters_with_the_least_error)
{
    constexpr uint32_t SIDE = 24;
    for (const Setup &setup : setups())
    {
        if (setup.coarse || setup.options.slow_new_cells)
        {
            continue;
        }
        Shown shown(setup.options, { 0, 0, SIDE, SIDE }, false);
        shown.rest_whole(best_rung(*shown.presenter), 0);
        const TestImage image = shown.image(0);
        const blocks::Characters &set = blocks::characters(setup.options.glyphs);
        const blocks::ColorCodes codes(setup.options.color);
        for (uint32_t i = 0; i < SIDE * SIDE; i++)
        {
            const uint8_t *samples = image.at((i % SIDE) * 4, (i / SIDE) * 8);
            const CellScreen::Cell &cell = shown.screen().cell(i % SIDE, i / SIDE);
            const int error =
                error_in(samples, image.stride, cell.covered, { channels_of(cell.back), channels_of(cell.fore) });
            const Colors blank = means(samples, image.stride, 0, codes);
            int least = error_in(samples, image.stride, 0, blank);
            for (int shape = 1; shape < blocks::SHAPES; shape++)
            {
                const uint32_t covered = covered_by(shape);
                const Colors colors = means(samples, image.stride, covered, codes);
                // One color for both regions is a blank, which gets the color nearest to the whole cell.
                if (set[static_cast<size_t>(shape)] != 0 && colors[0] != colors[1])
                {
                    least = std::min(least, error_in(samples, image.stride, covered, colors));
                }
            }
            // Truecolor picks by the means before they are rounded, by half a level at most.
            constexpr int ROUNDED = 32 * 3 / 4;
            ASSERT_TRUE(error <= least + (setup.options.color == ColorMode::TrueColor ? ROUNDED : 0));
        }
    }
}

TEST(blocks_screen, a_resting_picture_gets_better_step_by_step)
{
    for (const Setup &setup : setups())
    {
        Shown shown(setup.options, AREA, setup.coarse);
        (void)shown.move(0, 0);
        double last = shown.screen().error(scene(AREA.cols, AREA.rows, false, 1), AREA.col, AREA.row);
        const double first = last;
        for (int rung = 2; rung <= best_rung(*shown.presenter); rung += 3)
        {
            shown.rest_whole(rung, 1);
            const double error = shown.screen().error(scene(AREA.cols, AREA.rows, false, 1), AREA.col, AREA.row);
            ASSERT_TRUE(error < last * 1.02);
            last = error;
        }
        ASSERT_TRUE(last < first);
        shown.rest_whole(best_rung(*shown.presenter), 1);
        shown.expect_exact(1);
    }
}

TEST(blocks_screen, rungs_can_change_from_frame_to_frame)
{
    std::mt19937 random(5); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp) repeatable
    for (const Setup &setup : setups())
    {
        Shown shown(setup.options, AREA, setup.coarse);
        const int best = best_rung(*shown.presenter);
        for (int frame = 0; frame < 24; frame++)
        {
            (void)shown.move(static_cast<int>(random_below(random, static_cast<uint32_t>(best) + 1)), frame);
        }
        shown.rest_whole(best, 23);
        shown.expect_exact(23);
    }
}

TEST(blocks_screen, a_resting_picture_goes_out_in_parts_between_other_text)
{
    for (const Setup &setup : setups())
    {
        for (const int rung : { 1, 6, best_rung(*output::make_blocks_presenter(setup.options, nullptr)) })
        {
            Shown shown(setup.options, AREA, setup.coarse);
            (void)shown.move(4, 0);
            std::string picture = shown.rest(rung, 5);
            ASSERT_EQ(shown.send(picture, 50), picture.size());
            shown.rest_whole(best_rung(*shown.presenter), 5);
            shown.expect_exact(5);
        }
    }
}

// Part of whole rows, so each is as exact as it will be once its last part came.
TEST(blocks_screen, each_part_holds_whole_rows)
{
    Shown shown({ .glyphs = BlockGlyphs::Full }, AREA, false);
    (void)shown.move(2, 0);
    std::string picture = shown.rest(best_rung(*shown.presenter), 3);
    Shown whole({ .glyphs = BlockGlyphs::Full }, AREA, false);
    whole.rest_whole(best_rung(*whole.presenter), 3);
    size_t sent = 0;
    uint32_t rows = 0;
    while (sent < picture.size())
    {
        const size_t end = shown.presenter->cut(picture, sent + 1);
        std::string part;
        shown.presenter->append_part(part, std::string_view(picture).substr(sent, end - sent), end == picture.size());
        shown.write(part);
        sent = end;
        const auto exact = [&](uint32_t row)
        {
            for (uint32_t column = AREA.col; column < AREA.col + AREA.cols; column++)
            {
                if (!(shown.screen().cell(column, row) == whole.screen().cell(column, row)))
                {
                    return false;
                }
            }
            return true;
        };
        const uint32_t before = rows;
        while (rows < AREA.rows && exact(AREA.row + rows))
        {
            rows++;
        }
        ASSERT_TRUE(rows > before);
    }
    ASSERT_EQ(rows, AREA.rows);
}

TEST(blocks_screen, a_picture_given_up_midway_leaves_no_wrong_cells)
{
    for (const Setup &setup : setups())
    {
        const int best = best_rung(*output::make_blocks_presenter(setup.options, nullptr));
        for (const int rung : { 1, 6, best })
        {
            for (const size_t parts : { size_t{ 0 }, size_t{ 1 }, size_t{ 3 } })
            {
                Shown shown(setup.options, AREA, setup.coarse);
                (void)shown.move(3, 0);
                std::string picture = shown.rest(rung, 5);
                (void)shown.send(picture, 1, parts);
                std::string end;
                shown.presenter->abandon(end);
                shown.write(end);
                (void)shown.move(best - 1, 6);
                (void)shown.move(2, 7);
                shown.rest_whole(best, 7);
                shown.expect_exact(7);
            }
        }
    }
}

// What arrived is not sent again.
TEST(blocks_screen, a_given_up_picture_goes_on_as_a_difference)
{
    Shown shown({ .glyphs = BlockGlyphs::Full }, AREA, false);
    const int best = best_rung(*shown.presenter);
    std::string picture = shown.rest(best, 0);
    const size_t sent = shown.send(picture, picture.size() / 2, 1);
    std::string end;
    shown.presenter->abandon(end);
    ASSERT_TRUE(end.empty());
    std::string rest = shown.rest(best, 0);
    ASSERT_EQ(rest.size(), picture.size() - sent);
    (void)shown.send(rest, 100);
    shown.expect_exact(0);
}

TEST(blocks_screen, a_forgotten_screen_and_a_changed_area_start_over)
{
    for (const Setup &setup : setups())
    {
        for (const int rung : { 2, 6, 9 })
        {
            Shown shown(setup.options, AREA, setup.coarse);
            (void)shown.move(rung, 0);
            shown.set_area(AREA); // the terminal lost everything
            shown.presenter->forget(true);
            (void)shown.move(rung, 0);
            for (uint32_t column = AREA.col; column < AREA.col + AREA.cols; column++)
            {
                ASSERT_TRUE(shown.screen().cell(column, AREA.row + AREA.rows - 1).back != CellScreen::DEFAULT);
            }
            shown.set_area({ 0, 0, 21, 9 });
            (void)shown.move(rung, 1);
            shown.rest_whole(best_rung(*shown.presenter), 1);
            shown.expect_exact(1);
        }
    }
}

TEST(blocks_screen, one_column_one_row_and_one_cell)
{
    for (const Setup &setup : setups())
    {
        for (const CellRect area : { CellRect{ 0, 0, 1, 1 }, CellRect{ 5, 1, 1, 20 }, CellRect{ 0, 4, 45, 1 } })
        {
            Shown shown(setup.options, area, setup.coarse);
            for (int frame = 0; frame < 24; frame++)
            {
                (void)shown.move(frame % (best_rung(*shown.presenter) + 1), frame);
            }
            shown.rest_whole(best_rung(*shown.presenter), 24);
            shown.expect_exact(24);
        }
    }
}

// Enough cells for several bands of rows.
TEST(blocks_screen, threads_change_no_byte)
{
    platform::ThreadPool pool(3);
    constexpr CellRect WIDE = { 0, 0, 150, 40 };
    for (const Setup &setup : setups())
    {
        Shown alone(setup.options, WIDE, setup.coarse);
        Shown together(setup.options, WIDE, setup.coarse, &pool);
        const int best = best_rung(*alone.presenter);
        for (const int rung : { 0, 5, 7, 8, best })
        {
            if (alone.move(rung, rung) != together.move(rung, rung) || alone.rest(rung, 1) != together.rest(rung, 1))
            {
                ASSERT_FAIL("rung " + std::to_string(rung) + " depends on the threads");
            }
        }
    }
}

// The best rung for motion keeps colors that are off by a little, the resting picture does not.
TEST(blocks_screen, a_small_change_waits_for_the_resting_picture)
{
    const auto presenter = output::make_blocks_presenter({}, nullptr);
    ASSERT_FALSE(presenter->traits().moving_is_exact);
    const int best = best_rung(*presenter);
    TestImage image(16, 16);
    image.fill(100, 100, 100);
    const auto encode = [&](bool resting)
    {
        std::string out;
        presenter->set_rung(best, resting);
        presenter->encode(image.view(), { 0, 0, 4, 2 }, {}, out);
        return out;
    };
    ASSERT_FALSE(encode(false).empty());
    image.fill(101, 101, 101);
    ASSERT_TRUE(encode(false).empty());
    const std::string rest = encode(true);
    ASSERT_TRUE(rest.find("48;2;101;101;101") != std::string::npos);
    std::string part;
    presenter->append_part(part, rest, true);
    ASSERT_TRUE(encode(true).empty());
}

// The rungs without areas trade bytes for error, and no color may be off by more than their cap.
TEST(blocks_screen, no_color_is_farther_off_than_the_cap)
{
    constexpr std::array<int, 4> CAPS = { 16, 8, 5, 3 }; // of rungs 8 to 11
    for (const BlockGlyphs glyphs : { BlockGlyphs::Full, BlockGlyphs::Reduced })
    {
        for (int rung = 8; rung < 12; rung++)
        {
            Shown shown({ .glyphs = glyphs }, AREA, false);
            int farthest = 0;
            for (int frame = 0; frame < 6; frame++)
            {
                (void)shown.move(rung, frame);
                farthest = std::max(farthest, shown.farthest_off(frame));
            }
            const int cap = CAPS[static_cast<size_t>(rung) - 8];
            ASSERT_TRUE(farthest <= cap && farthest > cap / 2);
        }
    }
}

// Else the errors of a rough frame would stay on whatever stands still beside something that moves.
TEST(blocks_screen, what_stands_still_becomes_exact)
{
    for (const Setup &setup : setups())
    {
        Shown shown(setup.options, AREA, setup.coarse);
        for (int i = 0; i < 400; i++)
        {
            (void)shown.move(8, 0);
        }
        if (!setup.options.slow_new_cells)
        {
            shown.expect_exact(0);
        }
    }
}

TEST(blocks_screen, what_stands_still_stops_taking_bytes)
{
    for (const Setup &setup : setups())
    {
        const int best = best_rung(*output::make_blocks_presenter(setup.options, nullptr));
        for (int rung = 0; rung <= best; rung++)
        {
            Shown shown(setup.options, AREA, setup.coarse);
            const size_t first = shown.move(rung, 0).size();
            const double rough = shown.screen().error(shown.image(0), AREA.col, AREA.row);
            for (int i = 0; i < 60; i++)
            {
                (void)shown.move(rung, 0);
            }
            size_t late = 0;
            for (int i = 0; i < 10; i++)
            {
                late += shown.move(rung, 0).size();
            }
            // A few cells are off by more than the limit and take turns between two ways to draw them.
            ASSERT_TRUE(late / 10 <= first / 50);
            // A coarse image is not what the presenter aims for.
            ASSERT_TRUE(setup.coarse || shown.screen().error(shown.image(0), AREA.col, AREA.row) <= rough * 1.03);
        }
    }
}

namespace
{
    // Mean bytes of a moving frame after the first, and the mean error.
    struct Measured
    {
        double bytes = 0.0;
        double error = 0.0;
        double load = 0.0;
    };

    constexpr CellRect WINDOW = { 0, 0, 80, 24 };

    Measured measure(const BlocksOptions &options, int rung, int step)
    {
        constexpr int FRAMES = 8;
        Shown shown(options, WINDOW, false);
        (void)shown.move(rung, 0);
        Measured sum;
        for (int i = 1; i <= FRAMES; i++)
        {
            sum.bytes += static_cast<double>(shown.move(rung, i * step).size()) / FRAMES;
            sum.error += shown.screen().error(shown.image(i * step)) / FRAMES;
            sum.load += static_cast<double>(shown.presenter->stats().extra_load) / FRAMES;
        }
        return sum;
    }
} // namespace

// The governor counts on it. The scene has a noisy part, in which two rungs can come out nearly the same.
TEST(blocks_screen, each_rung_takes_less_than_the_next)
{
    for (const Setup &setup : setups())
    {
        const int best = best_rung(*output::make_blocks_presenter(setup.options, nullptr));
        const Measured first = measure(setup.options, 0, 1);
        double last = first.bytes + first.load;
        for (int rung = 1; rung <= best; rung++)
        {
            const Measured measured = measure(setup.options, rung, 1);
            ASSERT_TRUE(measured.bytes + measured.load > last * 0.9);
            last = measured.bytes + measured.load;
        }
        ASSERT_TRUE(last > 10 * (first.bytes + first.load));
    }
}

TEST(blocks_screen, new_pairs_count_as_load)
{
    const BlocksOptions slow = { .glyphs = BlockGlyphs::Full, .slow_new_cells = true };
    const Measured best = measure(slow, 11, 1);
    ASSERT_TRUE(best.load > best.bytes);
    // A price for new pairs takes many of them away and few of the bytes.
    const Measured priced = measure(slow, 8, 1);
    ASSERT_TRUE(priced.load < best.load / 3 && priced.bytes > best.bytes / 2);
    ASSERT_TRUE(priced.error > best.error);
    ASSERT_EQ(measure({ .glyphs = BlockGlyphs::Full }, 11, 1).load, 0.0);
    ASSERT_EQ(measure({ .color = ColorMode::Palette256, .slow_new_cells = true }, 9, 1).load, 0.0);
}

TEST(blocks_screen, a_pair_is_new_once)
{
    const auto presenter = output::make_blocks_presenter({ .slow_new_cells = true }, nullptr);
    const auto load_with_lower_half = [&](uint32_t cell)
    {
        TestImage image(16, 8);
        for (uint32_t i = 0; i < 16; i++)
        {
            image.set((cell * 4) + (i % 4), 4 + (i / 4), 250, 250, 250);
        }
        std::string out;
        presenter->encode(image.view(), { 0, 0, 4, 1 }, {}, out);
        ASSERT_FALSE(out.empty());
        return presenter->stats().extra_load;
    };
    ASSERT_EQ(load_with_lower_half(0), size_t{ 650 });
    ASSERT_EQ(load_with_lower_half(2), size_t{ 0 });
}

// Half blocks in the exact colors of their two pixels were drawn before. The numbers are theirs for this
// scene, and the first rung is what a slow link starts with.
TEST(blocks_screen, better_than_half_blocks_in_fewer_bytes)
{
    struct Before
    {
        ColorMode color;
        double bytes;
        double error;
    };
    for (const Before &before :
         { Before{ ColorMode::TrueColor, 23158.0, 1502.2 }, Before{ ColorMode::Palette256, 6105.0, 1717.1 } })
    {
        for (const BlockGlyphs glyphs : { BlockGlyphs::Full, BlockGlyphs::Reduced })
        {
            const BlocksOptions options = { .color = before.color, .glyphs = glyphs };
            const auto presenter = output::make_blocks_presenter(options, nullptr);
            const Measured best = measure(options, best_rung(*presenter), 1);
            ASSERT_TRUE(best.bytes < before.bytes * 0.95);
            ASSERT_TRUE(best.error < before.error * (glyphs == BlockGlyphs::Full ? 0.88 : 0.995));
            const Measured first = measure(options, presenter->traits().first_rung, 1);
            ASSERT_TRUE(first.bytes < before.bytes * (before.color == ColorMode::TrueColor ? 0.15 : 0.5));
            ASSERT_TRUE(first.error < before.error * (glyphs == BlockGlyphs::Full ? 0.97 : 1.1));
        }
    }
}
