#pragma once

#include <chrono>
#include <deque>
#include <optional>

namespace app
{
    // PLAN 4.2: frames rendered per second over the last second, updated twice a second. Only
    // rendered frames count, and an update happens only when a frame was rendered since the last
    // one, so an idle viewer keeps showing the last value.
    class FpsCounter
    {
      public:
        using Clock = std::chrono::steady_clock;

        static constexpr std::chrono::milliseconds PERIOD{ 500 };
        static constexpr std::chrono::seconds WINDOW{ 1 };

        // A frame started rendering at `start`. Starts are not earlier than the previous one.
        void frame(Clock::time_point start);

        // Updates the value when an update is due at `now`; true when it did.
        bool update(Clock::time_point now);

        // When the next update is due: none until a frame is rendered after the last update.
        [[nodiscard]] std::optional<Clock::time_point> deadline() const noexcept { return m_due; }

        // Unset until the first update.
        [[nodiscard]] std::optional<double> value() const noexcept { return m_value; }

      private:
        std::deque<Clock::time_point> m_starts; // within WINDOW of the latest
        std::optional<Clock::time_point> m_last_update;
        std::optional<Clock::time_point> m_due;
        std::optional<double> m_value;
    };
} // namespace app
