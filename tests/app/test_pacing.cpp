#include "tests/test.h"
#include "src/app/terminal/pacing.h"

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>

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
            // libc++ sleeps for the start minus now unchecked, so min() would overflow into a
            // sleep of centuries.
            const Clock::time_point start = pacer.next_start();
            if (start > Clock::now())
            {
                std::this_thread::sleep_until(start);
            }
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
    // Real sleeps: the cap is the bound this checks. A loaded machine oversleeps (a macOS CI
    // runner managed 10 of 30), so below it only a stalled loop fails. The interval itself has
    // its own test below.
    const int frames = paced_frames(30, std::chrono::seconds(1));
    if (frames < 2 || frames > 31)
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
