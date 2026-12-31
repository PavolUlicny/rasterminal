#include "src/output/adapt/terminal_time.h"
#include "tests/test.h"

#include <random>

using output::TerminalTime;

namespace
{
    // Sizes as a drag has them: some pictures of one size, then some of another.
    void teach(TerminalTime &time, double fixed, double per_byte, int frames)
    {
        for (int i = 0; i < frames; i++)
        {
            const double bytes = i / 5 % 2 == 0 ? 400000 : 100000;
            time.learn(bytes, fixed + (per_byte * bytes));
        }
    }
} // namespace

TEST(terminal_time, two_sizes_tell_the_parts_apart)
{
    TerminalTime time;
    ASSERT_FALSE(time.known());
    teach(time, 0.160, 2e-8, 40);
    ASSERT_TRUE(time.known());
    ASSERT_NEAR(time.fixed(), 0.160, 0.008);
    ASSERT_NEAR(time.per_byte(), 2e-8, 8e-9);

    TerminalTime bytes_only;
    teach(bytes_only, 0.0, 1e-7, 40);
    ASSERT_NEAR(bytes_only.fixed(), 0.0, 0.002);
    ASSERT_NEAR(bytes_only.per_byte(), 1e-7, 1e-8);
}

// Pictures of one size say nothing about the split, but their time must still be right.
TEST(terminal_time, one_size_follows_the_time_it_takes)
{
    TerminalTime time;
    for (const double took : { 0.020, 0.060, 0.030 })
    {
        for (int i = 0; i < 40; i++)
        {
            time.learn(200000, took);
        }
        ASSERT_NEAR(time.fixed() + (time.per_byte() * 200000), took, took * 0.05);
    }
}

TEST(terminal_time, a_hiccup_changes_little)
{
    TerminalTime time;
    teach(time, 0.015, 1.5e-8, 40);
    const double before = time.fixed() + (time.per_byte() * 200000);
    time.learn(200000, 1.0);
    ASSERT_TRUE(time.fixed() + (time.per_byte() * 200000) < before * 1.5);
}

// A negative part would give a frame no time at all, or less than none.
TEST(terminal_time, no_part_is_ever_negative)
{
    std::mt19937_64 dice(7); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    // The standard's distributions give other numbers in each library.
    const auto below = [&](double most) { return most * static_cast<double>(dice() >> 11U) * 0x1p-53; };
    TerminalTime time;
    for (int i = 0; i < 10000; i++)
    {
        time.learn(below(5e5), below(0.2));
        ASSERT_TRUE(time.fixed() >= 0 && time.per_byte() >= 0);
    }
}

// Another program can make every picture slower, and then only one part is wrong.
TEST(terminal_time, a_lasting_change_asks_for_other_sizes_again)
{
    TerminalTime time;
    teach(time, 0.003, 1e-7, 40);
    ASSERT_TRUE(time.tells_parts());
    for (int i = 0; i < 5; i++)
    {
        time.learn(100000, 0.1);
    }
    ASSERT_TRUE(time.tells_parts());
    for (int i = 0; i < 30; i++)
    {
        time.learn(100000, 0.1);
    }
    ASSERT_NEAR(time.reference(), 100000, 1);
}

TEST(terminal_time, pictures_that_never_get_smaller_do_not_keep_it_waiting)
{
    TerminalTime time;
    for (int i = 0; i < 20; i++)
    {
        time.learn(100000, 0.05);
    }
    ASSERT_TRUE(time.tells_parts());
}
