#include "tests/test.h"
#include "src/app/terminal/pacing.h"

#include <chrono>
#include <optional>

using app::Clock;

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

// A coarse timer wakes the loop late. Anchoring each frame at its scheduled start keeps the
// average at the cap; past one interval late the schedule restarts, so no burst of frames
// catches up after a pause.
TEST(pacing, late_starts_keep_the_schedule)
{
    using std::chrono::milliseconds;
    app::FramePacer pacer(50);
    const Clock::time_point start = Clock::now();
    pacer.started(start);
    pacer.started(start + milliseconds(35));
    ASSERT_TRUE(pacer.next_start() == start + milliseconds(40));
    pacer.started(start + milliseconds(30));
    ASSERT_TRUE(pacer.next_start() == start + milliseconds(50));
    pacer.started(start + milliseconds(75));
    ASSERT_TRUE(pacer.next_start() == start + milliseconds(95));
}
