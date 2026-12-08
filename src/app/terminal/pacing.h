#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>

namespace app
{
    using Clock = std::chrono::steady_clock;

    // --max-fps while frames render continuously (PLAN 4.2): a frame starts no sooner than
    // 1 / max-fps after the previous one started. Steady-clock ticks are integers, so the wait
    // never goes through a floating-point duration.
    class FramePacer
    {
      public:
        // Unset is `none`: no cap.
        explicit FramePacer(std::optional<uint32_t> max_fps) noexcept;

        // When the next frame may start: the previous start plus the interval, or any time when
        // nothing has rendered or there is no cap.
        [[nodiscard]] Clock::time_point next_start() const noexcept;

        void started(Clock::time_point start) noexcept { m_previous = start; }

      private:
        Clock::duration m_interval{};
        std::optional<Clock::time_point> m_previous;
    };

    // How long the loop sleeps at a time while it waits, checking `wake` between sleeps. The
    // terminal module offers no blocking wait on its input and the platform no resize
    // notification, so the loop looks for input, size changes and control requests this often.
    inline constexpr std::chrono::milliseconds WAKE_CHECK{ 10 };

    // Sleeps until `deadline` (none: until woken), returning early, true, once `wake` returns
    // true. `wake` runs before the first sleep and after each.
    bool wait_until(std::optional<Clock::time_point> deadline, const std::function<bool()> &wake);
} // namespace app
