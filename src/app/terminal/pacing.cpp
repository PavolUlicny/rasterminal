#include "src/app/terminal/pacing.h"

#include <chrono>
#include <cstdint>
#include <optional>

namespace app
{
    FramePacer::FramePacer(std::optional<uint32_t> max_fps) noexcept
    {
        if (max_fps && *max_fps > 0)
        {
            m_interval = std::chrono::duration_cast<Clock::duration>(std::chrono::seconds(1)) / *max_fps;
        }
    }

    Clock::time_point FramePacer::next_start() const noexcept
    {
        if (!m_previous || m_interval == Clock::duration::zero())
        {
            return Clock::time_point::min();
        }
        return *m_previous + m_interval;
    }

    void FramePacer::started(Clock::time_point start) noexcept
    {
        if (m_previous && m_interval != Clock::duration::zero())
        {
            const Clock::time_point scheduled = *m_previous + m_interval;
            if (start >= scheduled && start - scheduled < m_interval)
            {
                m_previous = scheduled;
                return;
            }
        }
        m_previous = start;
    }
} // namespace app
