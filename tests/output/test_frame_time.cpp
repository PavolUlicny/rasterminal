#include "src/output/adapt/frame_time.h"
#include "tests/test.h"

#include <cmath>
#include <random>

using output::FrameTime;

namespace
{
    // Sizes as a drag has them: some pictures of one size, then some of another.
    void teach(FrameTime &time, double fixed, double per_byte, int frames)
    {
        for (int i = 0; i < frames; i++)
        {
            const double bytes = i / 5 % 2 == 0 ? 400000 : 100000;
            time.learn(bytes, fixed + (per_byte * bytes), 0);
        }
    }
} // namespace

TEST(frame_time, two_sizes_tell_the_parts_apart)
{
    FrameTime time;
    ASSERT_FALSE(time.known());
    teach(time, 0.160, 2e-8, 40);
    ASSERT_TRUE(time.known());
    ASSERT_NEAR(time.fixed(), 0.160, 0.008);
    ASSERT_NEAR(time.per_byte(), 2e-8, 8e-9);

    FrameTime bytes_only;
    teach(bytes_only, 0.0, 1e-7, 40);
    ASSERT_NEAR(bytes_only.fixed(), 0.0, 0.002);
    ASSERT_NEAR(bytes_only.per_byte(), 1e-7, 1e-8);
}

// Pictures of one size say nothing about the split, but their time must still be right.
TEST(frame_time, one_size_follows_the_time_it_takes)
{
    FrameTime time;
    for (const double took : { 0.020, 0.060, 0.030 })
    {
        for (int i = 0; i < 40; i++)
        {
            time.learn(200000, took, 0);
        }
        ASSERT_NEAR(time.fixed() + (time.per_byte() * 200000), took, took * 0.05);
    }
}

TEST(frame_time, a_hiccup_changes_little)
{
    FrameTime time;
    teach(time, 0.015, 1.5e-8, 40);
    const double before = time.fixed() + (time.per_byte() * 200000);
    time.learn(200000, 1.0, 0);
    ASSERT_TRUE(time.fixed() + (time.per_byte() * 200000) < before * 1.5);
}

// A negative part would give a frame no time at all, or less than none.
TEST(frame_time, no_part_is_ever_negative)
{
    std::mt19937_64 dice(7); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    // The standard's distributions give other numbers in each library.
    const auto below = [&](double most) { return most * static_cast<double>(dice() >> 11U) * 0x1p-53; };
    FrameTime time;
    for (int i = 0; i < 10000; i++)
    {
        time.learn(below(5e5), below(0.2), 0);
        ASSERT_TRUE(time.fixed() >= 0 && time.per_byte() >= 0);
    }
}

// Another program can make every picture slower, and then only one part is wrong.
TEST(frame_time, a_lasting_change_asks_for_other_sizes_again)
{
    FrameTime sudden;
    teach(sudden, 0.003, 1e-7, 40);
    for (int i = 0; i < 2; i++)
    {
        sudden.learn(100000, 0.1, 0);
        ASSERT_TRUE(sudden.tells_parts());
    }
    sudden.learn(100000, 0.1, 0);
    ASSERT_FALSE(sudden.tells_parts());
    ASSERT_NEAR(sudden.reference(), 100000, 1);

    // No single frame of these stands out.
    FrameTime slow;
    teach(slow, 0.003, 1e-7, 40);
    bool asked = false;
    for (int i = 0; i < 100; i++)
    {
        slow.learn(100000, 0.013 * std::pow(1.02, i), 0);
        asked = asked || !slow.tells_parts();
    }
    ASSERT_TRUE(asked);
}

TEST(frame_time, pictures_that_never_get_smaller_do_not_keep_it_waiting)
{
    FrameTime time;
    for (int i = 0; i < 20; i++)
    {
        time.learn(100000, 0.05, 0);
    }
    ASSERT_TRUE(time.tells_parts());
}
