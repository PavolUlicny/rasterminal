#include "src/output/adapt/terminal_time.h"

#include <algorithm>
#include <cmath>

namespace output
{
    namespace
    {
        // Shares of the time a picture takes. How far one is off by chance:
        constexpr double NOISE = 0.15;
        constexpr double LEAST_NOISE = 0.001; // seconds
        // How far the split into the two parts can be off after the first picture:
        constexpr double UNSURE = 0.3;
        // How fast the whole terminal gets slower or faster, and how fast the split changes, for each
        // picture:
        constexpr double PACE_DRIFT = 0.05;
        constexpr double SPLIT_DRIFT = 0.004;
        // More than this many times the expected error is a hiccup and counts for no more.
        constexpr double MOST_ERROR = 2.0;
        // Pictures this many times smaller or larger tell the parts apart, if there are enough of them.
        constexpr double APART = 1.5;
        constexpr int ENOUGH = 2;
        // Some pictures have the same bytes at any size.
        constexpr int MOST_TRIES = 4;
        // Another program can add to one part only. Then the time is off by this much for so many seconds.
        constexpr double CHANGED = 1.3;
        constexpr double LONG_CHANGED = 1.5;
    } // namespace

    // The sum is known, how it splits is not.
    void TerminalTime::start_telling(double size, double took)
    {
        const double split = UNSURE * took;
        const double sum = (NOISE * took) + LEAST_NOISE;
        m_fixed_spread = (split * split) + (sum * sum / 4);
        m_byte_spread = m_fixed_spread / (size * size);
        m_shared_spread = ((sum * sum / 4) - (split * split)) / size;
        m_told = false;
        m_reference = size;
        m_tries = 0;
        m_others = 0;
        m_changed_for = 0;
    }

    void TerminalTime::check_change(double size)
    {
        const double takes = m_fixed + (m_per_byte * size);
        const double told = m_told_fixed + (m_told_byte * size);
        const bool changed = std::max(told, takes) > (CHANGED * std::min(told, takes)) + (2 * LEAST_NOISE);
        m_changed_for = changed ? m_changed_for + takes : 0;
        if (m_changed_for > LONG_CHANGED)
        {
            start_telling(size, takes);
        }
    }

    // A Kalman filter with the two parts as its state.
    void TerminalTime::learn(double bytes, double took)
    {
        const double size = std::max(bytes, 1.0);
        if (!m_known)
        {
            m_known = true;
            m_fixed = took / 2;
            m_per_byte = took / 2 / size;
            start_telling(size, took);
            return;
        }
        const double expected = m_fixed + (m_per_byte * size);
        const double drift = SPLIT_DRIFT * expected;
        m_fixed_spread += (PACE_DRIFT * PACE_DRIFT * m_fixed * m_fixed) + (drift * drift);
        m_byte_spread += (PACE_DRIFT * PACE_DRIFT * m_per_byte * m_per_byte) + (drift * drift / (size * size));
        m_shared_spread += (PACE_DRIFT * PACE_DRIFT * m_fixed * m_per_byte) - (drift * drift / size);

        const double noise = (NOISE * expected) + LEAST_NOISE;
        const double fixed_part = m_fixed_spread + (m_shared_spread * size);
        const double byte_part = m_shared_spread + (m_byte_spread * size);
        const double spread = fixed_part + (byte_part * size) + (noise * noise);
        const double most = MOST_ERROR * std::sqrt(spread);
        const double error = std::clamp(took - expected, -most, most);
        m_fixed += fixed_part / spread * error;
        m_per_byte += byte_part / spread * error;
        m_fixed_spread -= fixed_part * fixed_part / spread;
        m_shared_spread -= fixed_part * byte_part / spread;
        m_byte_spread -= byte_part * byte_part / spread;
        // What one part cannot give, the other has.
        if (m_per_byte < 0)
        {
            m_fixed += m_per_byte * size;
            m_per_byte = 0;
        }
        if (m_fixed < 0)
        {
            m_per_byte = std::max(0.0, m_per_byte + (m_fixed / size));
            m_fixed = 0;
        }
        if (m_told)
        {
            check_change(size);
            return;
        }
        m_tries++;
        m_others += std::max(size, m_reference) > APART * std::min(size, m_reference) ? 1 : 0;
        if (m_others >= ENOUGH || m_tries >= MOST_TRIES)
        {
            m_told = true;
            m_told_fixed = m_fixed;
            m_told_byte = m_per_byte;
        }
    }
} // namespace output
