// Where a picture at rest is cut into strips.

#include "src/output/sixel/sixel.h"
#include "src/output/sixel/strips.h"
#include "tests/output_test_util.h"
#include "tests/test.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

namespace
{
    // Background above and pixels without a pattern below.
    TestImage half_empty(uint32_t width, uint32_t height)
    {
        TestImage image(width, height);
        image.fill(30, 30, 30);
        std::mt19937_64 random(4); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp) repeatable
        for (uint32_t y = height / 2; y < height; y++)
        {
            for (uint32_t x = 0; x < width; x++)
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

TEST(sixel_strips, start_on_cells_and_pixels_and_share_what_there_is_to_draw)
{
    constexpr uint32_t HEIGHT = 1920;
    for (const uint32_t pixel : { 1u, 2u, 12u })
    {
        const TestImage image = half_empty(3000, HEIGHT / pixel);
        for (const uint32_t cell : { 14u, 15u, 16u, 17u, 20u, 34u, 37u })
        {
            for (const uint32_t most : { 1u, 12u, 40u })
            {
                const std::vector<uint32_t> starts =
                    sixel::find_strips(image.view(), { .height = HEIGHT, .pixel = pixel, .cell = cell, .most = most });
                ASSERT_TRUE(!starts.empty() && starts.size() <= most && starts[0] == 0);
                ASSERT_TRUE(std::ranges::is_sorted(starts, std::ranges::less_equal{}));
                // Terminals fill the last band.
                ASSERT_EQ(starts.back() % sixel::BAND_ROWS, 0u);
                uint32_t tallest = 0;
                for (size_t i = 1; i < starts.size(); i++)
                {
                    ASSERT_EQ(starts[i] % cell, 0u);
                    ASSERT_EQ(starts[i] % pixel, 0u);
                    tallest = std::max(tallest, i + 1 < starts.size() ? starts[i + 1] - starts[i] : 0);
                }
                if (pixel == 1 && most > 1)
                {
                    // The empty half is part of the first strip, and the others are about the same.
                    ASSERT_TRUE(starts[1] > (HEIGHT / 2) - cell);
                    ASSERT_TRUE(starts.size() > most / 2);
                    ASSERT_TRUE(tallest <= (HEIGHT / 2 / (most - 1)) + cell);
                }
                if (pixel == 2 && most == 12)
                {
                    ASSERT_TRUE(starts.size() > 6 && starts[1] > (HEIGHT / 2) - (2 * cell));
                }
            }
        }
    }
}

TEST(sixel_strips, a_small_picture_is_one)
{
    const TestImage image = half_empty(60, 60);
    ASSERT_EQ(sixel::find_strips(image.view(), { .height = 60, .pixel = 1, .cell = 10, .most = 40 }).size(), 1u);
    const TestImage row = half_empty(1, 1);
    ASSERT_EQ(sixel::find_strips(row.view(), { .height = 6, .pixel = 6, .cell = 20, .most = 40 }).size(), 1u);
}
