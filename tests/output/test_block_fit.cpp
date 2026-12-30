#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"
#include "src/output/blocks/cell_fit.h"
#include "src/simd/levels.h"
#include "src/terminal/terminals.h"
#include "tests/random.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

// The kernels against sums written out sample by sample.
namespace
{
    using blocks::CellSums;
    using blocks::Channels;
    using blocks::SAMPLES;
    using blocks::SHAPES;
    using terminal::BlockGlyphs;

    // The samples of cells side by side, exactly sized so that the address sanitizer sees a read past them.
    struct Row
    {
        Row(size_t cell_count, bool half) : cells(cell_count), coarse(half), bytes(cell_count * (half ? 32 : 128)) {}

        size_t cells;
        bool coarse;
        std::vector<uint8_t> bytes;

        [[nodiscard]] size_t stride() const { return cells * (coarse ? 8 : 16); }
        [[nodiscard]] blocks::Samples view() const
        {
            return { .rgba = bytes.data(), .stride = stride(), .coarse = coarse };
        }
        [[nodiscard]] int at(size_t cell, int column, int row, size_t channel) const
        {
            const auto x = static_cast<size_t>(coarse ? column / 2 : column);
            const auto y = static_cast<size_t>(coarse ? row / 2 : row);
            return bytes[(y * stride()) + (((cell * (coarse ? 2 : 4)) + x) * 4) + channel];
        }
    };

    // Noise, extremes, flat cells and cells of two colors.
    Row make_row(size_t cells, bool coarse, std::mt19937 &random)
    {
        Row row(cells, coarse);
        const uint32_t kind = random_below(random, 4);
        const auto base = static_cast<uint8_t>(random());
        const auto other = static_cast<uint8_t>(random());
        for (uint8_t &byte : row.bytes)
        {
            switch (kind)
            {
            case 0:
                byte = static_cast<uint8_t>(random());
                break;
            case 1:
                byte = random() % 2 == 0 ? 0 : 255;
                break;
            case 2:
                byte = base;
                break;
            default:
                byte = random() % 8 == 0 ? other : base;
            }
        }
        return row;
    }

    CellSums sums_of(const Row &row, size_t cell)
    {
        CellSums sums{};
        for (int y = 0; y < blocks::ROWS; y++)
        {
            for (int x = 0; x < blocks::COLUMNS; x++)
            {
                for (size_t channel = 0; channel < 3; channel++)
                {
                    const int value = row.at(cell, x, y, channel);
                    sums.square += value * value;
                    sums.total[channel] = static_cast<int16_t>(sums.total[channel] + value);
                    for (int shape = 0; shape < SHAPES; shape++)
                    {
                        if (blocks::covers(shape, x, y))
                        {
                            int16_t &sum = sums.fore[static_cast<size_t>(shape)][channel];
                            sum = static_cast<int16_t>(sum + value);
                        }
                    }
                }
            }
        }
        return sums;
    }

    int error_of(const Row &row, size_t cell, int shape, const Channels &fore, const Channels &back)
    {
        int error = 0;
        for (int y = 0; y < blocks::ROWS; y++)
        {
            for (int x = 0; x < blocks::COLUMNS; x++)
            {
                const Channels &color = blocks::covers(shape, x, y) ? fore : back;
                for (size_t channel = 0; channel < 3; channel++)
                {
                    const int apart = row.at(cell, x, y, channel) - color[channel];
                    error += apart * apart;
                }
            }
        }
        return error;
    }

    // The error with the exact mean of each region, times the samples in each.
    double least_squares(const CellSums &sums, int shape)
    {
        const double fore_count = blocks::COVERED[static_cast<size_t>(shape)];
        double error = sums.square;
        for (size_t channel = 0; channel < 3; channel++)
        {
            const double fore = sums.fore[static_cast<size_t>(shape)][channel];
            const double back = sums.total[channel] - fore;
            error -= (fore_count > 0 ? fore * fore / fore_count : 0.0) + (back * back / (SAMPLES - fore_count));
        }
        return error;
    }

    bool same(const CellSums &a, const CellSums &b)
    {
        return a.fore == b.fore && a.total == b.total && a.square == b.square;
    }

    template <class Body> void at_every_level(const Body &body)
    {
        for (const int64_t level : simd::levels())
        {
            body(simd::at(level, blocks::dispatched_kernels), std::string(simd::name(level)));
        }
    }
} // namespace

TEST(block_fit, shapes_are_what_unicode_says)
{
    for (int shape = 0; shape < 2 * SHAPES; shape++)
    {
        int covered = 0;
        for (int i = 0; i < SAMPLES; i++)
        {
            covered += blocks::covers(shape, i % 4, i / 4) ? 1 : 0;
        }
        const int own = blocks::COVERED[static_cast<size_t>(shape % SHAPES)];
        ASSERT_EQ(covered, shape < SHAPES ? own : SAMPLES - own);
    }
    // No full block and no shade in either set, and only what is documented in the reduced one.
    for (const uint16_t character : blocks::characters(BlockGlyphs::Full))
    {
        ASSERT_TRUE(character != 0x2588 && (character < 0x2591 || character > 0x2593));
    }
    for (const uint16_t character : blocks::characters(BlockGlyphs::Reduced))
    {
        ASSERT_TRUE(character == 0 || character == ' ' || character == 0x2584 || character == 0x258C);
    }
}

TEST(block_fit, every_level_sums_each_shape)
{
    std::mt19937 random(1); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp) repeatable
    for (int i = 0; i < 200; i++)
    {
        const Row row = make_row(1 + random_below(random, 5), i % 2 == 1, random);
        at_every_level(
            [&](const blocks::Kernels &kernels, const std::string &level)
            {
                std::vector<CellSums> got(row.cells);
                kernels.sum(row.view(), row.cells, got.data());
                for (size_t cell = 0; cell < row.cells; cell++)
                {
                    if (!same(got[cell], sums_of(row, cell)))
                    {
                        ASSERT_FAIL(level + " sums a cell wrongly");
                    }
                }
                std::vector<CellSums> halves(row.cells);
                kernels.sum_halves(row.view(), row.cells, halves.data());
                for (size_t cell = 0; cell < row.cells; cell++)
                {
                    const CellSums &all = got[cell];
                    const CellSums &some = halves[cell];
                    if (some.total != all.total || some.square != all.square ||
                        some.fore[blocks::LOWER_HALF] != all.fore[blocks::LOWER_HALF] ||
                        some.fore[blocks::LEFT_HALF] != all.fore[blocks::LEFT_HALF])
                    {
                        ASSERT_FAIL(level + " sums the halves of a cell wrongly");
                    }
                }
            }
        );
    }
}

TEST(block_fit, every_level_finds_the_least_squares)
{
    std::mt19937 random(2); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp) repeatable
    for (const BlockGlyphs glyphs : { BlockGlyphs::Full, BlockGlyphs::Reduced })
    {
        const blocks::Characters &set = blocks::characters(glyphs);
        const blocks::ShapeRules rules = blocks::shape_rules(set);
        for (int i = 0; i < 300; i++)
        {
            const Row row = make_row(1, i % 2 == 1, random);
            const CellSums sums = sums_of(row, 0);
            double least = least_squares(sums, blocks::BLANK);
            for (int shape = 1; shape < SHAPES; shape++)
            {
                if (set[static_cast<size_t>(shape)] != 0)
                {
                    least = std::min(least, least_squares(sums, shape));
                }
            }
            at_every_level(
                [&](const blocks::Kernels &kernels, const std::string &level)
                {
                    blocks::Fit fit;
                    kernels.fit(&sums, 1, rules, &fit);
                    // The first of the best, so that every level draws the same character.
                    int best = blocks::BLANK;
                    float most = 0.0F;
                    bool same_gains = true;
                    for (int shape = 1; shape < SHAPES; shape++)
                    {
                        if (set[static_cast<size_t>(shape)] == 0)
                        {
                            continue;
                        }
                        const float gain = blocks::gain(sums, static_cast<uint32_t>(shape), rules);
                        same_gains = same_gains && fit.gains[static_cast<size_t>(shape)] == gain;
                        if (gain > most)
                        {
                            most = gain;
                            best = shape;
                        }
                    }
                    if (fit.shape != best || !same_gains)
                    {
                        ASSERT_FAIL(level + " differs from plain code");
                    }
                    ASSERT_TRUE(set[static_cast<size_t>(fit.shape)] != 0);
                    ASSERT_NEAR(least_squares(sums, fit.shape), least, 1.0);
                    ASSERT_NEAR(least_squares(sums, blocks::BLANK) - static_cast<double>(most), least, 1.0);
                }
            );
        }
    }
}

TEST(block_fit, every_level_finds_the_best_shape_in_two_colors)
{
    std::mt19937 random(3); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp) repeatable
    const auto color = [&random]
    {
        const auto channel = [&random] { return static_cast<int16_t>(random_below(random, 256)); };
        return Channels{ channel(), channel(), channel(), 0 };
    };
    for (const BlockGlyphs glyphs : { BlockGlyphs::Full, BlockGlyphs::Reduced })
    {
        const blocks::Characters &set = blocks::characters(glyphs);
        const blocks::ShapeRules rules = blocks::shape_rules(set);
        for (int i = 0; i < 300; i++)
        {
            const Row row = make_row(3, i % 2 == 1, random);
            const blocks::Pair colors{ .fore = color(), .back = i % 10 == 0 ? Channels{} : color() };
            const auto cost = static_cast<int32_t>(i % 3 == 0 ? 0 : random_below(random, 5000));
            std::vector<CellSums> sums;
            sums.reserve(row.cells);
            for (size_t cell = 0; cell < row.cells; cell++)
            {
                sums.push_back(sums_of(row, cell));
            }
            const auto best = [&](size_t cell, const Channels &fore, const Channels &back)
            {
                blocks::Match match{ .shape = blocks::BLANK, .error = error_of(row, cell, blocks::BLANK, fore, back) };
                int least = match.error - cost;
                for (int shape = 1; shape < 2 * SHAPES; shape++)
                {
                    const int error = error_of(row, cell, shape, fore, back);
                    if (set[static_cast<size_t>(shape)] != 0 && error < least)
                    {
                        least = error;
                        match = { .shape = shape, .error = error };
                    }
                }
                return match;
            };
            at_every_level(
                [&](const blocks::Kernels &kernels, const std::string &level)
                {
                    std::array<blocks::Match, 3> got;
                    std::array<blocks::Match, 3> swapped;
                    kernels.match(sums.data(), sums.size(), rules, colors, cost, got.data(), swapped.data());
                    std::array<blocks::Match, 3> alone;
                    kernels.match(sums.data(), sums.size(), rules, colors, cost, alone.data(), nullptr);
                    for (size_t cell = 0; cell < row.cells; cell++)
                    {
                        const blocks::Match one = best(cell, colors.fore, colors.back);
                        const blocks::Match other = best(cell, colors.back, colors.fore);
                        if (got[cell].shape != one.shape || got[cell].error != one.error ||
                            alone[cell].shape != one.shape || swapped[cell].shape != other.shape ||
                            swapped[cell].error != other.error)
                        {
                            ASSERT_FAIL(level + " misses the best shape");
                        }
                    }
                }
            );
        }
    }
}

// Every sum a region can have, against a division.
TEST(block_fit, means_round_to_the_nearest)
{
    for (uint32_t count = 4; count <= SAMPLES; count += 4)
    {
        for (uint32_t sum = 0; sum <= count * 255; sum++)
        {
            const Channels mean = blocks::mean({ static_cast<int16_t>(sum), 0, 0, 0 }, count);
            if (static_cast<uint32_t>(mean[0]) != (sum + (count / 2)) / count)
            {
                ASSERT_FAIL("the mean of " + std::to_string(sum) + " over " + std::to_string(count));
            }
        }
    }
}
