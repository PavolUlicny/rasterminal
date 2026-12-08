#include "tests/test.h"
#include "src/app/terminal/pacing.h"

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>

namespace
{
    using app::Clock;

    // Continuous rendering as the loop does it, with frames that cost nothing: wait for the
    // pacer, start a frame. Returns the frames started within `span`.
    int paced_frames(std::optional<uint32_t> max_fps, Clock::duration span)
    {
        app::FramePacer pacer(max_fps);
        const Clock::time_point end = Clock::now() + span;
        int frames = 0;
        for (;;)
        {
            app::wait_until(pacer.next_start(), [] { return false; });
            const Clock::time_point now = Clock::now();
            if (now >= end)
            {
                return frames;
            }
            pacer.started(now);
            ++frames;
        }
    }
} // namespace

TEST(pacing, max_fps_caps_continuous_frames)
{
    // Real sleeps: a loaded machine oversleeps, so the bound below the target is loose.
    const int frames = paced_frames(30, std::chrono::seconds(1));
    if (frames < 24 || frames > 31)
    {
        ASSERT_FAIL("expected about 30 frames in a second, got " + std::to_string(frames));
    }
}

TEST(pacing, none_is_uncapped)
{
    const int frames = paced_frames(std::nullopt, std::chrono::milliseconds(250));
    ASSERT_TRUE(frames > 1000);
}

TEST(pacing, interval_follows_the_previous_start)
{
    app::FramePacer pacer(50);
    ASSERT_TRUE(pacer.next_start() == Clock::time_point::min());
    const Clock::time_point start = Clock::now();
    pacer.started(start);
    ASSERT_TRUE(pacer.next_start() == start + std::chrono::milliseconds(20));
    app::FramePacer uncapped(std::nullopt);
    uncapped.started(start);
    ASSERT_TRUE(uncapped.next_start() == Clock::time_point::min());
}

// Input arriving during a wait ends it at the next check instead of at the deadline.
TEST(pacing, wait_wakes_early)
{
    int checks = 0;
    const Clock::time_point begin = Clock::now();
    const bool woken = app::wait_until(begin + std::chrono::seconds(5), [&checks] { return ++checks == 3; });
    ASSERT_TRUE(woken);
    ASSERT_EQ(checks, 3);
    ASSERT_TRUE(Clock::now() - begin < std::chrono::seconds(2));
}

TEST(pacing, wait_returns_at_the_deadline)
{
    int checks = 0;
    const Clock::time_point begin = Clock::now();
    ASSERT_FALSE(app::wait_until(begin, [&checks] { return ++checks > 100; }));
    ASSERT_EQ(checks, 1);
    ASSERT_FALSE(app::wait_until(begin + std::chrono::milliseconds(30), [] { return false; }));
    ASSERT_TRUE(Clock::now() >= begin + std::chrono::milliseconds(30));
}
