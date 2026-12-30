#include "src/viewer/drag_smoother.h"

#include "src/viewer/actions.h"
#include "src/viewer/state.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace viewer
{
    namespace
    {
        // Longer made drags feel behind the hand, shorter left the steps visible.
        constexpr DragSmoother::Seconds TIME_CONSTANT(0.012);
        constexpr DragSmoother::Seconds LONGEST_STEP(0.1);
    } // namespace

    std::optional<DragSmoother::Drag> DragSmoother::add(Action action, const Pointer &pointer)
    {
        std::optional<Drag> before;
        if (m_left && m_left->action != action)
        {
            before = rest();
        }
        Drag drag{ .action = action, .pointer = pointer };
        if (m_left)
        {
            drag.pointer.dx += m_left->pointer.dx;
            drag.pointer.dy += m_left->pointer.dy;
        }
        m_left = drag;
        return before;
    }

    std::optional<DragSmoother::Drag> DragSmoother::step(Clock::time_point now, Seconds least_apart, double least)
    {
        if (!m_left)
        {
            return std::nullopt;
        }
        const Seconds apart = std::clamp(Seconds(now - std::exchange(m_stepped, now)), least_apart, LONGEST_STEP);
        const double left = std::exp(-apart / TIME_CONSTANT);
        if (std::hypot(m_left->pointer.dx, m_left->pointer.dy) * left < least)
        {
            return rest();
        }
        Drag drag = *m_left;
        m_left->pointer.dx *= left;
        m_left->pointer.dy *= left;
        drag.pointer.dx -= m_left->pointer.dx;
        drag.pointer.dy -= m_left->pointer.dy;
        return drag;
    }

    std::optional<DragSmoother::Drag> DragSmoother::rest()
    {
        return std::exchange(m_left, std::nullopt);
    }
} // namespace viewer
