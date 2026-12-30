#include "src/output/adapt/in_flight.h"

#include <algorithm>
#include <chrono>
#include <optional>

namespace output
{
    namespace
    {
        constexpr std::chrono::seconds MOST_PATIENCE(1);
        // Answers missing in a row after which nothing waits until one comes.
        constexpr int DEAF = 3;

        // Drawing during the terminal's work stays even while an answer takes about one period, measured in
        // kitty, Ghostty and WezTerm. When it takes longer each slows the other down, mostly because both
        // use the GPU, and they take turns.
        constexpr double SLOW_ANSWER = 1.2;
        // Taking turns makes both faster, so the way back needs a clear margin.
        constexpr double QUICK = 0.5;
        constexpr double WEIGHT = 0.1; // of a new value in the averages
        constexpr double MOST = 6.0;   // periods a single value may count as
    } // namespace

    InFlight::Clock::time_point InFlight::send_at() const
    {
        if (m_open == 0 || m_missed >= DEAF)
        {
            return Clock::time_point::min();
        }
        return m_sent + m_patience;
    }

    InFlight::Clock::time_point InFlight::draw_at() const
    {
        const Clock::time_point latest = send_at();
        if (m_slow || latest == Clock::time_point::min())
        {
            return latest;
        }
        const Seconds ahead(std::max(0.0, m_usual_answer - m_quick_draw));
        return std::min(latest, m_sent + std::chrono::duration_cast<Clock::duration>(ahead));
    }

    void InFlight::drew(Seconds took)
    {
        m_drew = took.count();
        m_quick_draw = m_drew < m_quick_draw ? m_drew : ((1 - WEIGHT) * m_quick_draw) + (WEIGHT * m_drew);
        learn(m_draws, m_drew);
    }

    void InFlight::sent(Clock::time_point now)
    {
        if (m_open > 0)
        {
            m_missed++;
            m_patience = std::min<Clock::duration>(2 * m_patience, MOST_PATIENCE);
        }
        m_open++;
        m_sent = now;
    }

    // Any answer lets the next frame go. Were each matched with its own question, one that was lost would
    // be missing for ever.
    void InFlight::answered(Clock::time_point at)
    {
        if (m_open == 0)
        {
            return;
        }
        m_answer = std::max(0.0, Seconds(at - m_sent).count());
        if (m_open == 1)
        {
            m_usual_answer = (0.7 * m_usual_answer) + (0.3 * m_answer);
            m_patience = PATIENCE;
        }
        learn(m_answers, m_answer);
        m_open = 0;
        m_missed = 0;
    }

    void InFlight::forget() noexcept
    {
        m_open = 0;
        m_missed = 0;
        m_patience = PATIENCE;
    }

    void InFlight::resized() noexcept
    {
        m_draws = 0;
        m_answers = 0;
        m_slow = false;
    }

    std::optional<InFlight::Seconds> InFlight::cost() const
    {
        if (m_answer <= 0 || m_drew <= 0)
        {
            return std::nullopt;
        }
        return Seconds(m_slow ? m_drew + m_answer : std::max(m_drew, m_answer));
    }

    void InFlight::learn(double &average, double took)
    {
        average = ((1 - WEIGHT) * average) + (WEIGHT * std::min(took, MOST * m_period));
        m_slow = m_slow ? std::max(m_draws, m_answers) > QUICK * m_period
                        : m_draws > m_period || m_answers > SLOW_ANSWER * m_period;
    }
} // namespace output
