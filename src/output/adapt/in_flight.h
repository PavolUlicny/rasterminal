#pragma once

// Keeps one frame at a time on its way to a terminal that reads it from this computer's memory. The
// terminal answers a question behind each frame once it is through with it. No I/O and no clock of
// its own.

#include <chrono>
#include <optional>

namespace output
{
    class InFlight
    {
      public:
        using Clock = std::chrono::steady_clock;
        using Seconds = std::chrono::duration<double>;

        // What a frame may take.
        void set_period(Seconds period) noexcept { m_period = period.count(); }

        // When to start drawing the next frame. While both sides keep up, that is before the terminal has
        // finished the last one, so that the next is ready about when it has.
        [[nodiscard]] Clock::time_point draw_at() const;
        // When a finished frame may go out: at once, unless the one before has no answer yet.
        [[nodiscard]] Clock::time_point send_at() const;

        // Drawing and encoding a frame took this long.
        void drew(Seconds took);
        void sent(Clock::time_point now);
        // The answer arrived, which can be before the caller noted that the frame was sent.
        void answered(Clock::time_point at);
        // The answers still open will never come.
        void forget() noexcept;
        // Another picture size: what was slow may not be any more.
        void resized() noexcept;

        [[nodiscard]] bool waiting() const noexcept { return m_open > 0; }
        // What the last frame cost: both parts at the same time, or one after the other. Empty before the
        // first answer.
        [[nodiscard]] std::optional<Seconds> cost() const;

      private:
        static constexpr std::chrono::milliseconds PATIENCE{ 250 };

        void learn(double &average, double took);

        double m_period = 1.0 / 60.0;
        int m_open = 0; // questions without an answer
        int m_missed = 0;
        Clock::time_point m_sent;
        Clock::duration m_patience = PATIENCE;

        // In seconds, for the drawing and for the terminal.
        double m_drew = 0.0;
        double m_answer = 0.0;
        double m_quick_draw = 1.0; // the quickest of late, so that a slow frame starts no later ones early
        double m_usual_answer = 0.0;
        double m_draws = 0.0; // averages
        double m_answers = 0.0;
        bool m_slow = false; // both parts do not fit into one period
    };
} // namespace output
