#include "src/output/adapt/sample_budget.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace output
{
    namespace
    {
        using Seconds = SampleBudget::Seconds;

        // Shares of the period.
        struct Rule
        {
            double slow;       // too slow, in general
            double slow_extra; // with more than one sample per pixel
            double slow_whole; // at exactly the full size
            double fast;       // room for more, in general
            double fast_extra; // where the next step may add samples per pixel
            double aim;        // where a step down lands
            double step;       // the least a step up adds, a factor
        };

        // The terminal needs its share of the period too, so extra samples go earlier.
        constexpr Rule OWN_WORK = { .slow = 1.02,
                                    .slow_extra = 0.8,
                                    .slow_whole = 1.02,
                                    .fast = 0.75,
                                    .fast_extra = 0.6,
                                    .aim = 0.9,
                                    .step = 1.25 };
        // A new size also means new memory on both sides, so the first step needs more.
        constexpr Rule WHOLE_FRAME = {
            .slow = 1.25, .slow_extra = 1.25, .slow_whole = 1.7, .fast = 1.1, .fast_extra = 1.1, .aim = 1.1, .step = 1.4
        };

        // The wait before a step that did not help is tried again. It doubles each time.
        constexpr Seconds FIRST_HOLD{ 2.0 };
        constexpr Seconds LONGEST_HOLD{ 60.0 };
        // A GPU that rested needs a moment to clock up.
        constexpr Seconds SPIN_UP{ 0.35 };
        // Enough slow frames to judge before there are twelve, in seconds.
        constexpr double SLOW_FRAMES = 0.2;

        std::chrono::steady_clock::time_point after(std::chrono::steady_clock::time_point now, Seconds wait)
        {
            return now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(wait);
        }

        // The period below which a picture of this share of the full side buys nothing.
        double floor_period(double side)
        {
            if (side > 0.36)
            {
                return 0;
            }
            if (side > 0.26)
            {
                return 1 / 40.0;
            }
            return side > 0.14 ? 1 / 30.0 : 1 / 24.0;
        }
    } // namespace

    void SampleBudget::set_steps(std::vector<double> steps, double pixels)
    {
        std::ranges::sort(steps);
        const auto repeated = std::ranges::unique(steps);
        steps.erase(repeated.begin(), repeated.end());
        if (steps.empty() || (steps == m_steps && pixels == m_pixels))
        {
            return;
        }
        const bool floors = m_floors;
        *this = SampleBudget(m_counts);
        m_floors = floors;
        m_steps = std::move(steps);
        m_pixels = pixels;
        m_now = m_steps.back();
    }

    void SampleBudget::moving_again() noexcept
    {
        m_count = 0;
        m_sum = 0;
        m_fresh = true;
    }

    void SampleBudget::took(Seconds cost, double drew, Seconds period_time, Clock::time_point now)
    {
        if (m_steps.empty())
        {
            return;
        }
        double period = period_time.count();
        if (m_now != m_was)
        {
            // The first frames of a new size pay for its memory.
            m_was = m_now;
            m_skip = 2;
        }
        if (m_skip > 0)
        {
            m_skip--;
            return;
        }
        if (m_fresh)
        {
            m_fresh = false;
            m_quiet_until = after(now, SPIN_UP);
        }
        if (now < m_quiet_until && cost.count() < 4 * period)
        {
            return;
        }
        if (drew != m_drew)
        {
            // Times of different sizes say nothing together.
            m_count = 0;
            m_sum = 0;
        }
        m_took.at(m_count++) = cost.count();
        m_sum += cost.count();
        m_drew = drew;
        if (m_count < JUDGED && (m_count < 3 || m_sum <= SLOW_FRAMES))
        {
            return;
        }

        const double time = verdict();
        if (m_floors)
        {
            period = std::max(period, floor_period(std::sqrt(std::min(m_now, drew) / m_pixels)));
        }
        if (std::exchange(m_trying, false) && time > (1 - (0.35 * (1 - (m_now / m_drew_before)))) * m_took_before)
        {
            // Fewer samples made it no faster, as with a GPU that clocks down when it has little to do.
            m_now = m_from;
            m_hold_until = after(now, m_hold);
            m_hold = std::min(LONGEST_HOLD, 2 * m_hold);
            return;
        }
        const Rule &rule = m_counts == Counts::OwnWork ? OWN_WORK : WHOLE_FRAME;
        const bool extra = m_now > 1.01 * m_pixels;
        const bool whole = !extra && m_now > 0.99 * m_pixels;
        if (time > (extra ? rule.slow_extra : whole ? rule.slow_whole : rule.slow) * period)
        {
            if (now >= m_hold_until && std::min(m_now, drew) > m_steps.front() * 1.001)
            {
                step_down(time, period, now);
            }
            return;
        }
        if (time * larger_step() / m_now < 0.75 * period && (m_took_low <= 0 || time < 0.9 * m_took_low))
        {
            // The next step would fit easily, and this one got faster since the next one failed: a load is
            // gone, and so are its lessons. Without the second a step that costs more than its share
            // would be tried all the time.
            m_hold = FIRST_HOLD;
            m_wait = FIRST_HOLD;
            m_ceiling_until = {};
            m_took_low = {};
        }
        const bool adds_extra = m_now * 1.25 > m_pixels;
        if (time > (adds_extra ? rule.fast_extra : rule.fast) * period)
        {
            m_good = 0;
            return;
        }
        step_up(time, period, now);
    }

    // The larger of the median and the mean without the slowest: single hiccups do not count.
    double SampleBudget::verdict()
    {
        const std::span<double> times = std::span(m_took).first(m_count);
        std::ranges::sort(times);
        const size_t kept = times.size() - (times.size() == JUDGED ? 3 : 1);
        const std::span<const double> counted = times.first(kept);
        const double sum = std::accumulate(counted.begin(), counted.end(), 0.0);
        m_count = 0;
        m_sum = 0;
        return std::max(times[times.size() / 2], sum / static_cast<double>(kept));
    }

    void SampleBudget::step_down(double took, double period, Clock::time_point now)
    {
        m_good = 0;
        if (m_raised)
        {
            m_raised = false;
            m_ceiling = m_now;
            m_took_low = m_took_from;
            m_ceiling_until = after(now, m_wait);
            m_wait = std::min(LONGEST_HOLD, 2 * m_wait);
            m_now = m_from;
            return;
        }
        const Rule &rule = m_counts == Counts::OwnWork ? OWN_WORK : WHOLE_FRAME;
        const double drew = std::min(m_now, m_drew);
        m_took_before = took;
        m_drew_before = drew;
        m_from = m_now;
        m_trying = true;
        double wanted = std::max(m_steps.front(), drew * std::clamp(rule.aim * period / took, 0.1, 0.85));
        if (drew > 1.01 * m_pixels)
        {
            // Extra samples go before any pixel does.
            wanted = std::max(wanted, m_pixels);
        }
        if (drew < 0.999 * m_now)
        {
            // The link kept the frames below the budget, so no step need fit exactly.
            m_now = wanted;
            return;
        }
        const auto end =
            std::ranges::find_if(m_steps, [&](double step) { return step >= m_now || step > wanted * 1.001; });
        m_now = end == m_steps.begin() ? m_steps.front() : *std::prev(end);
    }

    double SampleBudget::larger_step() const
    {
        const Rule &rule = m_counts == Counts::OwnWork ? OWN_WORK : WHOLE_FRAME;
        const auto larger = std::ranges::find_if(m_steps, [&](double step) { return step >= m_now * rule.step; });
        return larger != m_steps.end() ? *larger : m_steps.back();
    }

    void SampleBudget::step_up(double took, double period, Clock::time_point now)
    {
        m_raised = false;
        if (m_now >= m_steps.back())
        {
            return;
        }
        const double next = larger_step();
        m_good++;
        if (m_good < (took < 0.7 * period ? 1 : 3) || (next >= m_ceiling && now < m_ceiling_until))
        {
            return;
        }
        m_from = m_now;
        m_took_from = took;
        m_now = next;
        m_raised = true;
        m_good = 0;
    }
} // namespace output
