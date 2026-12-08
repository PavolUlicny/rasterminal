#include "src/app/terminal/fps_counter.h"

#include <algorithm>

namespace app
{
    void FpsCounter::frame(Clock::time_point start)
    {
        m_starts.push_back(start);
        while (m_starts.front() <= start - WINDOW)
        {
            m_starts.pop_front();
        }
        if (!m_due)
        {
            // Twice a second while frames keep coming; the first frame after a pause updates at
            // once, since the value it replaces is stale.
            m_due = m_last_update ? std::max(*m_last_update + PERIOD, start) : start;
        }
    }

    bool FpsCounter::update(Clock::time_point now)
    {
        if (!m_due || now < *m_due)
        {
            return false;
        }
        while (!m_starts.empty() && m_starts.front() <= now - WINDOW)
        {
            m_starts.pop_front();
        }
        m_value = static_cast<double>(m_starts.size());
        m_last_update = now;
        m_due.reset();
        return true;
    }
} // namespace app
