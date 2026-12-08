#include "tests/test.h"
#include "src/app/terminal/fps_counter.h"

#include <chrono>

namespace
{
    using Clock = app::FpsCounter::Clock;
    using std::chrono::milliseconds;

    // Renders a frame every `period` from `from` until before `to`, updating as the loop does.
    Clock::time_point render(app::FpsCounter &fps, Clock::time_point from, Clock::time_point to, milliseconds period)
    {
        Clock::time_point t = from;
        for (; t < to; t += period)
        {
            fps.frame(t);
            fps.update(t);
        }
        return t;
    }
} // namespace

TEST(fps_counter, counts_the_frames_of_the_last_second)
{
    app::FpsCounter fps;
    const Clock::time_point start = Clock::now();
    ASSERT_FALSE(fps.value().has_value());
    ASSERT_FALSE(fps.deadline().has_value());
    render(fps, start, start + std::chrono::seconds(3), milliseconds(40));
    // 25 frames per second, measured over the second before the last update.
    ASSERT_NEAR(fps.value().value_or(0.0), 25.0, 1.0);
}

// PLAN 4.2: twice a second while frames come, so frames in between leave the value alone.
TEST(fps_counter, updates_twice_a_second)
{
    app::FpsCounter fps;
    const Clock::time_point start = Clock::now();
    int updates = 0;
    for (int i = 0; i < 100; ++i)
    {
        const Clock::time_point t = start + milliseconds(20 * i);
        fps.frame(t);
        updates += fps.update(t) ? 1 : 0;
    }
    // Two seconds of frames: one update at the first frame, then one every half second.
    ASSERT_EQ(updates, 4);
}

// An idle viewer renders nothing, so the shown value stays and nothing wakes the loop.
TEST(fps_counter, idle_keeps_the_last_value)
{
    app::FpsCounter fps;
    const Clock::time_point start = Clock::now();
    const Clock::time_point stopped = render(fps, start, start + std::chrono::seconds(2), milliseconds(20));
    // The update after the last frame still counts it.
    while (const auto due = fps.deadline())
    {
        ASSERT_TRUE(fps.update(*due));
    }
    const double last = fps.value().value_or(0.0);
    ASSERT_TRUE(last > 0.0);
    ASSERT_FALSE(fps.update(stopped + std::chrono::seconds(10)));
    ASSERT_EQ(fps.value().value_or(0.0), last);
    ASSERT_FALSE(fps.deadline().has_value());
}

// The first frame after a pause updates at once: the value from before the pause is stale.
TEST(fps_counter, a_frame_after_a_pause_updates_at_once)
{
    app::FpsCounter fps;
    const Clock::time_point start = Clock::now();
    render(fps, start, start + std::chrono::seconds(2), milliseconds(10));
    while (const auto due = fps.deadline())
    {
        fps.update(*due);
    }
    const Clock::time_point later = start + std::chrono::seconds(30);
    fps.frame(later);
    ASSERT_TRUE(fps.deadline() == later);
    ASSERT_TRUE(fps.update(later));
    ASSERT_EQ(fps.value().value_or(0.0), 1.0);
}
