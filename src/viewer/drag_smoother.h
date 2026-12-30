#pragma once

#include "src/viewer/actions.h"
#include "src/viewer/state.h"

#include <chrono>
#include <optional>

namespace viewer
{
    // Spreads the motion of a drag over the frames after it. OpenSSH since 9.5 hands input over in
    // steps of 20 ms, so frames in between would otherwise stand still and the next one jump.
    class DragSmoother
    {
      public:
        using Clock = std::chrono::steady_clock;
        using Seconds = std::chrono::duration<double>;

        struct Drag
        {
            Action action{};
            Pointer pointer;
        };

        // Motion of another action comes back whole, to be applied before anything of this one.
        [[nodiscard]] std::optional<Drag> add(Action action, const Pointer &pointer);
        // The part for a frame that starts now, `least_apart` after the last one at least. A rest below
        // `least` goes along.
        [[nodiscard]] std::optional<Drag> step(Clock::time_point now, Seconds least_apart, double least);
        // All that is left, before another action.
        [[nodiscard]] std::optional<Drag> rest();
        [[nodiscard]] bool empty() const noexcept { return !m_left; }

      private:
        std::optional<Drag> m_left;
        Clock::time_point m_stepped;
    };
} // namespace viewer
