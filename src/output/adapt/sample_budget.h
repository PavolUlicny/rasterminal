#pragma once

// How many samples a moving frame may have on this computer: all of them until frames take too long
// for a while, fewer only while that makes them faster.

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace output
{
    class SampleBudget
    {
      public:
        using Clock = std::chrono::steady_clock;
        using Seconds = std::chrono::duration<double>;

        // What the time of a frame covers.
        enum class Counts : uint8_t
        {
            OwnWork,    // rendering and encoding
            WholeFrame, // the terminal's work too, on the same computer
        };

        explicit SampleBudget(Counts counts) noexcept : m_counts(counts) {}

        // The sample counts a frame can have, and that of the full picture with one sample per pixel.
        // Other steps, as after a resize or for another look, start over.
        void set_steps(std::vector<double> steps, double pixels);
        [[nodiscard]] double samples() const noexcept { return m_now; }

        // A movement begins after a rest.
        void moving_again() noexcept;
        // Whether rougher pictures must buy a higher rate; not with a rate the user asked for.
        void set_floors(bool on) noexcept { m_floors = on; }
        // A moving frame took `cost` and had `drew` samples, which a slow link can make fewer than
        // samples().
        void took(Seconds cost, double drew, Seconds period, Clock::time_point now);

      private:
        static constexpr size_t JUDGED = 12;

        [[nodiscard]] double verdict();
        void step_down(double took, double period, Clock::time_point now);
        [[nodiscard]] double larger_step() const;
        void step_up(double took, double period, Clock::time_point now);

        Counts m_counts;
        std::vector<double> m_steps;
        double m_pixels = 0.0;
        double m_now = 0.0;
        double m_was = 0.0;
        double m_drew = 0.0;
        bool m_floors = true;

        std::array<double, JUDGED> m_took{}; // seconds
        size_t m_count = 0;
        double m_sum = 0.0;
        int m_skip = 0; // frames that pay for the last change
        bool m_fresh = true;
        Clock::time_point m_quiet_until;
        int m_good = 0; // judgements in a row with room

        // The last step down, until a judgement shows whether it helped.
        bool m_trying = false;
        double m_from = 0.0; // the samples before the last step, either way
        double m_took_before = 0.0;
        double m_drew_before = 1.0;
        Seconds m_hold{ 2.0 };
        Clock::time_point m_hold_until;

        // The last step up, which the next judgement can take back.
        bool m_raised = false;
        double m_ceiling = 0.0;
        double m_took_from = 0.0; // before it
        double m_took_low = 0.0;  // before the last one that was taken back
        Seconds m_wait{ 2.0 };
        Clock::time_point m_ceiling_until;
    };
} // namespace output
