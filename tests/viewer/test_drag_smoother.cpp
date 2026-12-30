#include "src/viewer/drag_smoother.h"

#include "src/viewer/actions.h"
#include "tests/test.h"

#include <algorithm>
#include <chrono>
#include <optional>

namespace
{
    using std::chrono::milliseconds;
    using viewer::Action;
    using viewer::DragSmoother;

    constexpr DragSmoother::Seconds FRAME(1.0 / 120.0);
    constexpr double PIXEL = 0.001;
} // namespace

TEST(drag_smoother, spreads_a_jump_and_loses_nothing)
{
    DragSmoother smoother;
    DragSmoother::Clock::time_point now{ std::chrono::hours(1) };
    ASSERT_FALSE(smoother.step(now, FRAME, PIXEL).has_value());
    double dx = 0;
    double dy = 0;
    double largest = 0;
    // Motion of 0.02 every 20 ms, frames every 10.
    for (int i = 0; i < 20; i++)
    {
        if (i % 2 == 0)
        {
            ASSERT_FALSE(smoother.add(Action::DragOrbit, { .dx = 0.02, .dy = -0.01 }).has_value());
        }
        const std::optional<DragSmoother::Drag> drag = smoother.step(now, FRAME, PIXEL);
        now += milliseconds(10);
        if (i == 1)
        {
            // The first motion went out whole.
            ASSERT_FALSE(drag.has_value());
            continue;
        }
        ASSERT_TRUE(drag && drag->action == Action::DragOrbit);
        dx += drag->pointer.dx;
        dy += drag->pointer.dy;
        if (i > 4)
        {
            // No frame stands still, and none takes a whole step.
            ASSERT_TRUE(drag->pointer.dx > 0.004);
            largest = std::max(largest, drag->pointer.dx);
        }
    }
    ASSERT_TRUE(largest < 0.016);
    while (const std::optional<DragSmoother::Drag> drag = smoother.step(now, FRAME, PIXEL))
    {
        dx += drag->pointer.dx;
        dy += drag->pointer.dy;
        now += milliseconds(10);
        ASSERT_TRUE(now < DragSmoother::Clock::time_point{ std::chrono::hours(1) } + milliseconds(300));
    }
    ASSERT_TRUE(smoother.empty());
    ASSERT_NEAR(dx, 0.2, 1e-12);
    ASSERT_NEAR(dy, -0.1, 1e-12);
}

TEST(drag_smoother, the_first_motion_after_a_pause_is_not_held_back)
{
    DragSmoother smoother;
    const DragSmoother::Clock::time_point now{ std::chrono::hours(1) };
    (void)smoother.add(Action::DragOrbit, { .dx = 0.02 });
    const std::optional<DragSmoother::Drag> drag = smoother.step(now, FRAME, PIXEL);
    ASSERT_TRUE(drag && drag->pointer.dx == 0.02);
    ASSERT_TRUE(smoother.empty());
}

TEST(drag_smoother, another_action_gets_the_rest_first)
{
    DragSmoother smoother;
    const DragSmoother::Clock::time_point now{ std::chrono::hours(1) };
    (void)smoother.add(Action::DragOrbit, { .dx = 1.0 });
    (void)smoother.step(now, FRAME, PIXEL);
    ASSERT_FALSE(smoother.add(Action::DragOrbit, { .dx = 1.0 }).has_value());
    const std::optional<DragSmoother::Drag> before = smoother.add(Action::DragPan, { .dx = 0.5, .x = 0.25 });
    ASSERT_TRUE(before && before->action == Action::DragOrbit && before->pointer.dx >= 1.0);
    const std::optional<DragSmoother::Drag> rest = smoother.rest();
    ASSERT_TRUE(rest && rest->action == Action::DragPan && rest->pointer.dx == 0.5 && rest->pointer.x == 0.25);
    ASSERT_TRUE(smoother.empty());
}
