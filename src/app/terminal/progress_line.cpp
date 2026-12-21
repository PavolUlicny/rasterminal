#include "src/app/terminal/progress_line.h"

#include "src/platform/progress.h"

#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>

namespace app
{
    namespace
    {
        constexpr std::chrono::milliseconds INTERVAL{ 100 };
    } // namespace

    void ProgressLine::update(const platform::Progress::Snapshot &snapshot, Clock::time_point now)
    {
        const std::scoped_lock lock(m_mutex);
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
        const std::scoped_lock lock(m_mutex);
        const std::string text = take_line();
        std::fputs(text.c_str(), m_out);
        std::fflush(m_out);
    }

    // One write: stderr is unbuffered, so pieces could interleave with another thread's output.
    void ProgressLine::print(std::string_view text)
    {
        const std::scoped_lock lock(m_mutex);
        std::string out = take_line();
        out += text;
        out += '\n';
        std::fwrite(out.data(), 1, out.size(), m_out);
        std::fflush(m_out);
    }

    std::string ProgressLine::take_line()
    {
        if (!m_drawn)
        {
            return {};
        }
        std::string out = "\r" + std::string(m_width, ' ') + "\r";
        m_drawn = false;
        m_width = 0;
        return out;
    }
} // namespace app
