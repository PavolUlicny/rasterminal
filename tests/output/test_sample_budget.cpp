#include "src/output/adapt/sample_budget.h"

#include "tests/test.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

namespace
{
    using output::SampleBudget;
    using Clock = SampleBudget::Clock;
    using Seconds = SampleBudget::Seconds;

    constexpr double PIXELS = 2e6;
    constexpr double PERIOD = 1 / 60.0;

    // Three factors of extra samples, then sizes down to a tenth of the side.
    std::vector<double> steps()
    {
        std::vector<double> list = { PIXELS * 9, PIXELS * 4, PIXELS };
        for (int tenths = 9; tenths >= 1; tenths--)
        {
            const double side = tenths / 10.0;
            list.push_back(PIXELS * side * side);
        }
        return list;
    }

    // Frames follow each other for some seconds on a computer that needs `cost` for so many samples.
    class Computer
    {
      public:
        explicit Computer(SampleBudget::Counts counts = SampleBudget::Counts::OwnWork) : budget(counts)
        {
            budget.set_steps(steps(), PIXELS);
        }

        // How often the samples changed.
        int run(double seconds, const std::function<double(double)> &cost)
        {
            int changes = 0;
            const Clock::time_point end = m_now + duration(seconds);
            while (m_now < end)
            {
                const double samples = budget.samples();
                const double drew = std::min(samples, link);
                const double took = cost(drew);
                m_now += duration(std::max(took, PERIOD));
                budget.took(Seconds(took), drew, Seconds(PERIOD), m_now);
                changes += budget.samples() != samples ? 1 : 0;
            }
            return changes;
        }

        // Of the full picture's side, 1 and more with all its pixels.
        [[nodiscard]] double side() const { return std::sqrt(budget.samples() / PIXELS); }

        SampleBudget budget;
        double link = std::numeric_limits<double>::infinity(); // the samples that the link has room for

      private:
        static Clock::duration duration(double seconds)
        {
            return std::chrono::duration_cast<Clock::duration>(Seconds(seconds));
        }

        Clock::time_point m_now;
    };

    std::function<double(double)> per_sample(double cost, double fixed = 0.0)
    {
        return [=](double samples) { return fixed + (samples * cost); };
    }
} // namespace

TEST(sample_budget, a_fast_computer_keeps_every_sample)
{
    Computer fast;
    ASSERT_EQ(fast.run(10, per_sample(0.5e-9)), 0);
    ASSERT_EQ(fast.budget.samples(), PIXELS * 9);
}

TEST(sample_budget, extra_samples_go_before_pixels)
{
    // 9 samples per pixel take 36 ms, 4 take 16, one 4.
    Computer computer;
    computer.run(5, per_sample(2e-9));
    ASSERT_EQ(computer.budget.samples(), PIXELS);
    // 144 ms, where a step in proportion would land below one sample per pixel. That one takes 16.
    Computer slower;
    slower.run(5, per_sample(8e-9));
    ASSERT_EQ(slower.budget.samples(), PIXELS);
}

TEST(sample_budget, a_slow_computer_gets_the_size_that_fits)
{
    // The full size takes 80 ms, half the side 20, the size that fits 17.
    Computer slow;
    slow.run(5, per_sample(40e-9));
    ASSERT_TRUE(slow.side() > 0.3 && slow.side() < 0.5);
    // Never below the smallest step, however slow.
    Computer hopeless;
    hopeless.budget.set_floors(false);
    hopeless.run(300, per_sample(1e-6));
    ASSERT_NEAR(hopeless.side(), 0.1, 0.01);
}

// A GPU clocks down when it has little to do, which makes small frames as slow as large ones.
TEST(sample_budget, fewer_samples_that_buy_no_speed_are_taken_back)
{
    Computer computer;
    const auto constant = [](double) { return 0.025; };
    const int changes = computer.run(60, constant);
    ASSERT_EQ(computer.budget.samples(), PIXELS * 9);
    // Down and back each time, with waits of 2, 4, 8, 16 and 32 s.
    ASSERT_TRUE(changes >= 4 && changes <= 12);
}

// Judged together with the small pictures before them, large ones look faster than they are, and the
// smaller size after them as if it had not helped.
TEST(sample_budget, pictures_that_grow_with_the_link_are_judged_by_their_size)
{
    const auto cost = per_sample(2.3 * PERIOD / PIXELS);
    for (int quick = 10; quick < 22; quick++)
    {
        Computer computer;
        computer.link = 0.1 * PIXELS;
        computer.run(1, cost);
        for (const double link : { 0.3, 0.47 })
        {
            computer.link = link * PIXELS;
            computer.run((link < 0.4 ? quick : 5) * PERIOD, cost);
        }
        computer.link = 0.75 * PIXELS;
        computer.run(0.6, cost);
        computer.link = PIXELS;
        for (int i = 0; i < 15; i++)
        {
            computer.run(0.1, cost);
            ASSERT_TRUE(cost(computer.budget.samples()) < 1.02 * PERIOD);
        }
    }
}

TEST(sample_budget, everything_is_back_soon_after_a_load_ends)
{
    Computer computer;
    const auto quick = per_sample(0.5e-9);
    computer.run(3, quick);
    computer.run(10, [&](double samples) { return 12 * quick(samples); });
    ASSERT_TRUE(computer.budget.samples() <= PIXELS * 1.01);
    computer.run(2, quick);
    ASSERT_EQ(computer.budget.samples(), PIXELS * 9);
}

// A step up that turns out too slow goes back, and the next try waits.
TEST(sample_budget, a_step_that_is_just_too_large_is_not_tried_all_the_time)
{
    // Four samples per pixel fit and nine do not, then one does and four do not. A frame takes from 23% to
    // 53% of the period.
    for (const double cost : { 0.95e-9, 1.1e-9, 1.9e-9, 3e-9, 4e-9 })
    {
        for (const auto counts : { SampleBudget::Counts::OwnWork, SampleBudget::Counts::WholeFrame })
        {
            Computer computer(counts);
            ASSERT_TRUE(computer.run(300, per_sample(cost)) <= 20);
        }
    }
}

// However long it lasted.
// As a GPU without memory for the full size, or one that goes to the terminal another way.
TEST(sample_budget, a_step_that_costs_more_than_its_share_is_not_tried_all_the_time)
{
    for (const double whole : { 0.03, 0.045, 0.06 })
    {
        Computer computer;
        ASSERT_TRUE(
            computer.run(300, [=](double samples) { return samples >= PIXELS ? whole * samples / PIXELS : 0.004; }) <=
            25
        );
        ASSERT_TRUE(computer.side() < 1.0);
    }
}

TEST(sample_budget, everything_is_back_soon_after_a_long_load)
{
    for (const auto counts : { SampleBudget::Counts::OwnWork, SampleBudget::Counts::WholeFrame })
    {
        for (int seconds = 30; seconds < 100; seconds += 2)
        {
            Computer computer(counts);
            computer.run(seconds, per_sample(4.5e-9));
            computer.run(2, per_sample(0.5e-9));
            ASSERT_EQ(computer.budget.samples(), PIXELS * 9);
        }
    }
}

// Below 35% of the side a picture is only worth shrinking for more than it buys at 60 a second.
TEST(sample_budget, rougher_pictures_must_buy_more_unless_a_rate_was_asked_for)
{
    Computer free;
    free.run(20, per_sample(100e-9, 0.004));
    Computer asked;
    asked.budget.set_floors(false);
    asked.run(20, per_sample(100e-9, 0.004));
    ASSERT_TRUE(free.side() > asked.side() + 0.05);
}

TEST(sample_budget, a_hiccup_changes_nothing)
{
    Computer computer;
    int frame = 0;
    const int changes = computer.run(
        20,
        [&](double samples)
        {
            frame++;
            return frame % 13 == 0 ? 0.06 : samples * 0.55e-9;
        }
    );
    ASSERT_EQ(changes, 0);
}

// The first third of a second of a movement does not count, while a GPU clocks up.
TEST(sample_budget, a_slow_start_after_a_rest_changes_nothing)
{
    Computer computer;
    const auto quick = per_sample(0.5e-9);
    computer.run(3, quick);
    for (int movement = 0; movement < 5; movement++)
    {
        computer.budget.moving_again();
        ASSERT_EQ(computer.run(0.3, [](double) { return 0.03; }), 0);
        ASSERT_EQ(computer.run(1, quick), 0);
    }
}

// They pay for memory of the new size, on both sides.
TEST(sample_budget, the_first_frames_after_a_change_do_not_count)
{
    Computer computer;
    double size = 0;
    int slow = 0;
    computer.run(
        5,
        [&](double samples)
        {
            if (samples != size)
            {
                size = samples;
                slow = 2;
            }
            return slow-- > 0 ? 0.15 : samples * 2e-9;
        }
    );
    ASSERT_EQ(computer.budget.samples(), PIXELS);
}

TEST(sample_budget, other_steps_start_over_and_the_same_ones_do_not)
{
    Computer slow;
    slow.run(5, per_sample(40e-9));
    const double found = slow.budget.samples();
    slow.budget.set_steps(steps(), PIXELS);
    ASSERT_EQ(slow.budget.samples(), found);
    std::vector<double> fewer = steps();
    fewer.erase(fewer.begin());
    slow.budget.set_steps(fewer, PIXELS);
    ASSERT_EQ(slow.budget.samples(), PIXELS * 4);
}

// With the terminal's work in the count, a frame may take up to a quarter more than the period.
TEST(sample_budget, a_whole_frame_a_little_over_the_period_changes_nothing)
{
    Computer computer(SampleBudget::Counts::WholeFrame);
    ASSERT_EQ(computer.run(20, [](double) { return 1.2 * PERIOD; }), 0);
    Computer slow(SampleBudget::Counts::WholeFrame);
    slow.run(5, per_sample(5e-9));
    ASSERT_EQ(slow.budget.samples(), PIXELS);
    // Leaving the full size costs new memory, so there it may take longer still.
    Computer whole(SampleBudget::Counts::WholeFrame);
    std::vector<double> sizes = steps();
    std::erase_if(sizes, [](double samples) { return samples > PIXELS; });
    whole.budget.set_steps(sizes, PIXELS);
    ASSERT_EQ(whole.run(20, [](double) { return 1.5 * PERIOD; }), 0);
}
