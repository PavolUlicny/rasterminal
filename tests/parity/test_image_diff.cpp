#include "tests/parity/image_diff.h"

#include "src/terminal/cielab.h"
#include "tests/test.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace
{
    struct Pixels
    {
        uint32_t width;
        uint32_t height;
        std::vector<uint8_t> bytes;

        Pixels(uint32_t w, uint32_t h, std::array<uint8_t, 4> fill) : width(w), height(h)
        {
            bytes.reserve(static_cast<size_t>(w) * h * 4);
            for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i)
            {
                bytes.insert(bytes.end(), fill.begin(), fill.end());
            }
        }

        void set(size_t index, std::array<uint8_t, 4> value)
        {
            for (size_t c = 0; c < 4; ++c)
            {
                bytes[(index * 4) + c] = value[c];
            }
        }

        [[nodiscard]] parity::Rgba8View view() const
        {
            return { .width = width, .height = height, .pixels = bytes.data() };
        }
    };

    constexpr std::array<uint8_t, 4> BLACK = { 0, 0, 0, 255 };
    constexpr std::array<uint8_t, 4> WHITE = { 255, 255, 255, 255 };

    float plain_delta_e(Color p, Color q)
    {
        const Lab lp = cielab_from_srgb8(p);
        const Lab lq = cielab_from_srgb8(q);
        return std::sqrt(
            ((lp.L - lq.L) * (lp.L - lq.L)) + ((lp.a - lq.a) * (lp.a - lq.a)) + ((lp.b - lq.b) * (lp.b - lq.b))
        );
    }

    // `count` white pixels against the same with `changed` of them black.
    parity::DiffStats black_on_white(uint32_t count, size_t changed)
    {
        const Pixels a(count, 1, WHITE);
        Pixels b(count, 1, WHITE);
        for (size_t i = 0; i < changed; ++i)
        {
            b.set((i * 7) % count, BLACK);
        }
        return parity::compare(a.view(), b.view(), nullptr);
    }
} // namespace

TEST(image_diff, identical_images_are_all_zero)
{
    Pixels a(5, 3, { 10, 200, 30, 128 });
    a.set(4, { 1, 2, 3, 4 });
    const Pixels b = a;
    std::vector<float> per_pixel;
    const parity::DiffStats stats = parity::compare(a.view(), b.view(), &per_pixel);
    ASSERT_TRUE(stats.identical);
    ASSERT_EQ(stats.mean, 0.0);
    ASSERT_EQ(stats.p99, 0.0);
    ASSERT_EQ(stats.max, 0.0);
    ASSERT_EQ(stats.share, 0.0);
    ASSERT_EQ(per_pixel.size(), size_t{ 15 });
    for (const float d : per_pixel)
    {
        ASSERT_EQ(d, 0.0f);
    }
}

// L* runs from 0 for black to 100 for white, and a and b are zero for both.
TEST(image_diff, black_against_white_is_100_and_mean_scales_by_pixel_count)
{
    const Pixels one_black(1, 1, BLACK);
    const Pixels one_white(1, 1, WHITE);
    const parity::DiffStats single = parity::compare(one_black.view(), one_white.view(), nullptr);
    ASSERT_FALSE(single.identical);
    ASSERT_NEAR(single.max, 100.0, 1e-3);
    ASSERT_NEAR(single.mean, 100.0, 1e-3);

    const Pixels four_black(4, 1, BLACK);
    Pixels one_of_four(4, 1, BLACK);
    one_of_four.set(2, WHITE);
    std::vector<float> per_pixel;
    const parity::DiffStats spread = parity::compare(four_black.view(), one_of_four.view(), &per_pixel);
    ASSERT_NEAR(spread.max, 100.0, 1e-3);
    ASSERT_NEAR(spread.mean, 25.0, 1e-3);
    ASSERT_NEAR(spread.share, 0.25, 1e-12);
    ASSERT_NEAR(per_pixel[2], 100.0, 1e-3);
    ASSERT_EQ(per_pixel[0], 0.0f);
}

// The 99th percentile is the sorted value at ceil(0.99 n) - 1: index 197 of 200 and 148 of 150.
// Changed pixels sort last, so p99 turns from 0 to 100 once they reach that index.
TEST(image_diff, share_and_p99_follow_the_index_rule)
{
    const parity::DiffStats one = black_on_white(200, 1);
    ASSERT_NEAR(one.share, 0.005, 1e-12);
    ASSERT_EQ(one.p99, 0.0);
    ASSERT_NEAR(one.mean, 0.5, 1e-4);

    ASSERT_EQ(black_on_white(200, 2).p99, 0.0);
    ASSERT_NEAR(black_on_white(200, 3).p99, 100.0, 1e-3);
    ASSERT_EQ(black_on_white(150, 1).p99, 0.0);
    ASSERT_NEAR(black_on_white(150, 2).p99, 100.0, 1e-3);

    // Large enough for several of the chunks the comparison hands to its threads.
    const parity::DiffStats large = black_on_white(150000, 25000);
    ASSERT_NEAR(large.share, 1.0 / 6.0, 1e-12);
    ASSERT_NEAR(large.mean, 100.0 / 6.0, 1e-3);
    ASSERT_NEAR(large.p99, 100.0, 1e-3);
    ASSERT_NEAR(large.max, 100.0, 1e-3);
}

// Red (255, 0, 0) is linear (1, 0, 0). XYZ over the D65 white is (0.433950, 0.212673, 0.017757),
// whose cube roots are (0.757088, 0.596903, 0.260887), so L* = 116 * 0.596903 - 16 = 53.2408,
// a* = 500 * (0.757088 - 0.596903) = 80.0925 and b* = 200 * (0.596903 - 0.260887) = 67.2032.
// Grey 128 is linear 0.215861 in each channel, so X = Y = Z = 0.215861 with cube root 0.599871,
// L* = 53.5850 and a* = b* = 0. The distance is sqrt(0.3442^2 + 80.0925^2 + 67.2032^2) = 104.552.
TEST(image_diff, srgb_pair_matches_hand_computed_cielab)
{
    const Pixels red(1, 1, { 255, 0, 0, 255 });
    const Pixels grey(1, 1, { 128, 128, 128, 255 });
    const parity::DiffStats stats = parity::compare(red.view(), grey.view(), nullptr);
    ASSERT_NEAR(stats.max, 104.552, 0.01);
}

// Over black both pixels are black; over white the transparent one is white, so the pair differs
// by the full L* range.
TEST(image_diff, transparent_against_opaque_black_differs_over_white)
{
    const Pixels transparent(1, 1, { 0, 0, 0, 0 });
    const Pixels black(1, 1, BLACK);
    const parity::DiffStats stats = parity::compare(transparent.view(), black.view(), nullptr);
    ASSERT_FALSE(stats.identical);
    ASSERT_NEAR(stats.max, 100.0, 1e-3);
}

// Over white both pixels are white. Over black the half-transparent one is 128/255 = 0.501961 in linear
// light, L* = 116 * cbrt(0.501961) - 16 = 76.189, against black.
TEST(image_diff, half_transparent_white_differs_over_black)
{
    const Pixels half(1, 1, { 255, 255, 255, 128 });
    const Pixels transparent(1, 1, { 255, 255, 255, 0 });
    const parity::DiffStats stats = parity::compare(half.view(), transparent.view(), nullptr);
    ASSERT_NEAR(stats.max, 76.189, 1e-3);
}

// With full alpha the difference is the plain sRGB-to-CIELAB distance; a nearby pair checks it
// away from the extremes.
TEST(image_diff, opaque_images_compare_color_only)
{
    const Pixels a(2, 1, { 200, 150, 50, 255 });
    const Pixels b(2, 1, { 190, 140, 60, 255 });
    const parity::DiffStats stats = parity::compare(a.view(), b.view(), nullptr);
    const float expected = plain_delta_e({ 200, 150, 50 }, { 190, 140, 60 });
    ASSERT_NEAR(stats.mean, expected, 1e-4);
    ASSERT_NEAR(stats.max, 9.1532, 1e-3);
    ASSERT_EQ(stats.share, 0.0);
}

TEST(image_diff, within_includes_each_limit)
{
    const parity::Limits limits = parity::PARITY_LIMITS;
    const parity::DiffStats at{ .mean = limits.mean, .p99 = limits.p99, .share = limits.share };
    ASSERT_TRUE(parity::within(at, limits));

    parity::DiffStats over = at;
    over.mean = std::nextafter(limits.mean, 2.0);
    ASSERT_FALSE(parity::within(over, limits));
    over = at;
    over.p99 = std::nextafter(limits.p99, 7.0);
    ASSERT_FALSE(parity::within(over, limits));
    over = at;
    over.share = std::nextafter(limits.share, 1.0);
    ASSERT_FALSE(parity::within(over, limits));
    over = at;
    over.max = 1000.0;
    ASSERT_TRUE(parity::within(over, limits));
}
