#pragma once

// What a frame takes on its way and in the terminal: a part that any frame takes and a part for each
// byte. Learned from the times of all frames, also when they are uneven.

namespace output
{
    class FrameTime
    {
      public:
        // A frame of so many bytes took so many seconds, which were measured no finer than `coarse`.
        void learn(double bytes, double took, double coarse);
        // Frames of `bytes` and others are to be compared once more.
        void tell_again(double bytes);
        // Something else showed what a byte takes.
        void set_per_byte(double seconds);

        [[nodiscard]] bool known() const noexcept { return m_known; }
        // Frames of one size say how long they take, but not which part of it is fixed. False until some
        // differed enough from reference() or some tries were made, and again when the time has changed
        // for good.
        [[nodiscard]] bool tells_parts() const noexcept { return m_told; }
        [[nodiscard]] double reference() const noexcept { return m_reference; } // bytes
        [[nodiscard]] double noise() const noexcept { return m_noise; } // seconds, how far a frame is off by chance
        [[nodiscard]] double fixed() const noexcept { return m_fixed; } // seconds
        [[nodiscard]] double per_byte() const noexcept { return m_per_byte; } // seconds
        // How far the time expected for a frame of this size may be off, in seconds.
        [[nodiscard]] double spread(double bytes) const noexcept;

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
        double m_noise = 0.0; // seconds, how far a frame is off by chance
        bool m_told = false;
        double m_reference = 0.0;
        int m_tries = 0;  // frames since the reference
        int m_others = 0; // those of another size
        int m_off = 0;    // frames in a row that took far longer, or less than 0: far shorter
        // The two parts when they were told apart, and for how long frames have taken another time.
        double m_told_fixed = 0.0;
        double m_told_byte = 0.0;
        double m_changed_for = 0.0;
    };
} // namespace output
