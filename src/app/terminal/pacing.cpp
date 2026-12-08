#include "src/app/terminal/pacing.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <thread>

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

    bool wait_until(std::optional<Clock::time_point> deadline, const std::function<bool()> &wake)
    {
        for (;;)
        {
            if (wake())
            {
                return true;
            }
            Clock::duration sleep = WAKE_CHECK;
            if (deadline)
            {
                const Clock::time_point now = Clock::now();
                if (now >= *deadline)
                {
                    return false;
                }
                sleep = std::min(sleep, *deadline - now);
            }
            std::this_thread::sleep_for(sleep);
        }
    }
} // namespace app
