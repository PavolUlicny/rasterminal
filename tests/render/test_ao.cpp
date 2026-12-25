#include "src/render/ao.h"

#include "tests/test.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

// Every value of the pattern once per 4x4 tile, repeating every four pixels. The denoiser's kernel,
// 0.5, 1, 1, 1, 0.5 per axis, weighs each residue mod 4 equally, so on a surface without edges it
// then removes the pattern entirely.
TEST(ao_noise, the_index_is_a_permutation_per_tile)
{
    std::array<bool, render::AO_NOISE_COUNT> seen{};
    for (uint32_t y = 0; y < render::AO_NOISE_SIZE; ++y)
    {
        for (uint32_t x = 0; x < render::AO_NOISE_SIZE; ++x)
        {
            const uint32_t index = render::ao_noise_index(x, y);
            ASSERT_TRUE(index < render::AO_NOISE_COUNT);
            ASSERT_FALSE(seen.at(index));
            seen.at(index) = true;
            ASSERT_EQ(render::ao_noise_index(x + 4, y), index);
            ASSERT_EQ(render::ao_noise_index(x, y + 4), index);
            for (const float v : render::ao_noise(index))
            {
                ASSERT_TRUE(v >= 0.0f && v < 1.0f);
            }
        }
    }
}

TEST(ao_noise, directions_cover_the_half_circle_per_pixel)
{
    constexpr uint32_t slices = 3;
    const std::vector<std::array<float, 2>> table = render::ao_directions(slices);
    ASSERT_EQ(table.size(), size_t{ render::AO_NOISE_COUNT } * slices);
    for (uint32_t index = 0; index < render::AO_NOISE_COUNT; ++index)
    {
        const auto noise = static_cast<double>(render::ao_noise(index)[0]);
        for (uint32_t slice = 0; slice < slices; ++slice)
        {
            const std::array<float, 2> d = table.at((index * slices) + slice);
            const double phi = (slice + noise) / slices * std::numbers::pi;
            ASSERT_NEAR(static_cast<double>(d[0]), std::cos(phi), 1e-7);
            ASSERT_NEAR(static_cast<double>(d[1]), std::sin(phi), 1e-7);
            ASSERT_TRUE(d[1] >= 0.0f);
        }
    }
}
