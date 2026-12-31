#include "src/output/adapt/frame_time.h"

#include <algorithm>
#include <cmath>

namespace output
{
    namespace
    {
        // Shares of the time a frame takes. How far one is off by chance, until that is measured, and at
        // least:
        constexpr double NOISE = 0.15;
        constexpr double LEAST_NOISE = 0.05;
        constexpr double CLOCK = 0.0005; // seconds
        // How far the split into the two parts can be off after the first picture:
        constexpr double UNSURE = 0.3;
        // How fast the whole terminal gets slower or faster, and how fast the split changes, for each
        // picture:
        constexpr double PACE_DRIFT = 0.05;
        constexpr double SPLIT_DRIFT = 0.01;
        // More than this many times the expected error is a hiccup and counts for no more.
        constexpr double MOST_ERROR = 2.0;
        constexpr int MOST_HICCUPS = 2;
        // Frames this many times smaller or larger tell the parts apart, if there are enough of them and the
        // fixed part is this sure, as a share of the time.
        constexpr double APART = 1.5;
        constexpr int ENOUGH = 2;
        constexpr double SURE = 0.2;
        // Some pictures have the same bytes at any size.
        constexpr int MOST_TRIES = 4;
        // Another program can add to one part only. Then the time is off by this much for so many seconds.
        constexpr double CHANGED = 1.3;
        constexpr double LONG_CHANGED = 1.5;
    } // namespace

    // The sum is known, how it splits is not.
    void FrameTime::start_telling(double size, double took)
    {
        const double split = UNSURE * took;
        const double sum = std::max(m_noise, (LEAST_NOISE * took) + CLOCK);
        m_fixed_spread = (split * split) + (sum * sum / 4);
        m_byte_spread = m_fixed_spread / (size * size);
        m_shared_spread = ((sum * sum / 4) - (split * split)) / size;
        tell_again(size);
        m_changed_for = 0;
        m_off = 0;
    }

    void FrameTime::tell_again(double bytes)
    {
        m_told = false;
        m_reference = bytes;
        m_tries = 0;
        m_others = 0;
    }

    void FrameTime::check_change(double size)
    {
        const double takes = m_fixed + (m_per_byte * size);
        const double told = m_told_fixed + (m_told_byte * size);
        const bool changed = std::max(told, takes) > (CHANGED * std::min(told, takes)) + (2 * m_noise);
        m_changed_for = changed ? m_changed_for + takes : 0;
        if (m_changed_for > LONG_CHANGED)
        {
            start_telling(size, takes);
        }
    }

    // A Kalman filter with the two parts as its state.
    void FrameTime::learn(double bytes, double took, double coarse)
    {
        const double size = std::max(bytes, 1.0);
        if (!m_known)
        {
            m_known = true;
            m_fixed = took / 2;
            m_per_byte = took / 2 / size;
            m_noise = (NOISE * took) + coarse;
            start_telling(size, took);
            return;
        }
        const double expected = m_fixed + (m_per_byte * size);
        const double drift = SPLIT_DRIFT * expected;
        m_fixed_spread += (PACE_DRIFT * PACE_DRIFT * m_fixed * m_fixed) + (drift * drift);
        m_byte_spread += (PACE_DRIFT * PACE_DRIFT * m_per_byte * m_per_byte) + (drift * drift / (size * size));
        m_shared_spread += (PACE_DRIFT * PACE_DRIFT * m_fixed * m_per_byte) - (drift * drift / size);

        const double chance = std::max(m_noise, (LEAST_NOISE * expected) + CLOCK + coarse);
        const double fixed_part = m_fixed_spread + (m_shared_spread * size);
        const double byte_part = m_shared_spread + (m_byte_spread * size);
        const double unsure = fixed_part + (byte_part * size) + (chance * chance);
        const double most = MOST_ERROR * std::sqrt(unsure);
        // A frame that took far longer is a hiccup, more of them in a row show that the time has changed.
        // Nothing makes a frame quicker by chance, so there two are enough. All of the time is then taken
        // to have changed by as much. Only slower frames make another comparison worth its rougher pictures.
        const double off = took - expected;
        m_off = std::abs(off) <= most ? 0 : off > 0 ? std::max(m_off, 0) + 1 : std::min(m_off, 0) - 1;
        if (m_off > MOST_HICCUPS || m_off < -1)
        {
            const bool told = m_told && off < 0;
            const double share = expected > 0 ? m_fixed / expected : 0.5;
            m_fixed = share * took;
            m_per_byte = (1 - share) * took / size;
            start_telling(size, took);
            m_told = told;
            m_told_fixed = m_fixed;
            m_told_byte = m_per_byte;
            return;
        }
        const double error = std::clamp(off, -most, most);
        m_noise += 0.05 * ((1.25 * std::abs(error)) - m_noise);
        m_fixed += fixed_part / unsure * error;
        m_per_byte += byte_part / unsure * error;
        m_fixed_spread -= fixed_part * fixed_part / unsure;
        m_shared_spread -= fixed_part * byte_part / unsure;
        m_byte_spread -= byte_part * byte_part / unsure;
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
        const bool sure = std::sqrt(m_fixed_spread) < SURE * (m_fixed + (m_per_byte * size));
        if ((m_others >= ENOUGH && sure) || m_tries >= MOST_TRIES)
        {
            m_told = true;
            m_told_fixed = m_fixed;
            m_told_byte = m_per_byte;
        }
    }

    double FrameTime::spread(double bytes) const noexcept
    {
        return std::sqrt(std::max(0.0, m_fixed_spread + (2 * m_shared_spread * bytes) + (m_byte_spread * bytes * bytes))
        );
    }

    void FrameTime::set_per_byte(double seconds)
    {
        // The first frame tells both parts.
        if (!m_known)
        {
            return;
        }
        m_per_byte = seconds;
        m_byte_spread = NOISE * NOISE * seconds * seconds;
        m_shared_spread = 0;
        m_told_byte = seconds;
        m_changed_for = 0;
    }
} // namespace output
