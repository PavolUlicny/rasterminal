#include "src/app/terminal/progress_line.h"

#include "src/platform/progress.h"

#include <chrono>
#include <cstdio>
#include <string>

namespace app
{
    namespace
    {
        constexpr std::chrono::milliseconds INTERVAL{ 100 };
    } // namespace

    void ProgressLine::update(const platform::Progress::Snapshot &snapshot, Clock::time_point now)
    {
        if (!m_enabled || (m_drawn && now - m_last < INTERVAL))
        {
            return;
        }
        std::string text = "rasterminal: ";
        text += snapshot.stage[0] != '\0' ? snapshot.stage : "starting";
        if (snapshot.total != 0)
        {
            text += ' ' + std::to_string(snapshot.done) + " of " + std::to_string(snapshot.total);
        }
        const size_t width = text.size();
        if (width < m_width)
        {
            text.append(m_width - width, ' ');
        }
        std::fputc('\r', m_out);
        std::fputs(text.c_str(), m_out);
        std::fflush(m_out);
        m_width = width;
        m_drawn = true;
        m_last = now;
    }

    void ProgressLine::clear()
    {
        if (!m_drawn)
        {
            return;
        }
        const std::string blank(m_width, ' ');
        std::fputc('\r', m_out);
        std::fputs(blank.c_str(), m_out);
        std::fputc('\r', m_out);
        std::fflush(m_out);
        m_drawn = false;
        m_width = 0;
    }
} // namespace app
