#pragma once

// What a terminal on this computer needs for a picture: a part that any picture takes and a part for
// each byte. Learned from the times of all frames, also when they are uneven.

namespace output
{
    class TerminalTime
    {
      public:
        // A picture of so many bytes took so many seconds.
        void learn(double bytes, double took);

        [[nodiscard]] bool known() const noexcept { return m_known; }
        // Pictures of one size say how long they take, but not which part of it is fixed. False until
        // some differed enough from reference() or some tries were made, and again when the time has
        // changed for good.
        [[nodiscard]] bool tells_parts() const noexcept { return m_told; }
        [[nodiscard]] double reference() const noexcept { return m_reference; } // bytes
        [[nodiscard]] double fixed() const noexcept { return m_fixed; }         // seconds
        [[nodiscard]] double per_byte() const noexcept { return m_per_byte; }   // seconds

      private:
        void start_telling(double size, double took);
        void check_change(double size);

        bool m_known = false;
        double m_fixed = 0.0;
        double m_per_byte = 0.0;
        // How sure the two are, as variances and their covariance.
        double m_fixed_spread = 0.0;
        double m_byte_spread = 0.0;
        double m_shared_spread = 0.0;
        bool m_told = false;
        double m_reference = 0.0;
        int m_tries = 0;  // pictures since the reference
        int m_others = 0; // those of another size
        // The two parts when they were told apart, and for how long pictures have taken another time.
        double m_told_fixed = 0.0;
        double m_told_byte = 0.0;
        double m_changed_for = 0.0;
    };
} // namespace output
