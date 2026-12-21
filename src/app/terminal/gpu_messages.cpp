#include "src/app/terminal/gpu_messages.h"

#include "src/app/terminal/progress_line.h"
#include "src/platform/terminal_io.h"
#include "src/terminal/text.h"
#include "src/viewer/hud_content.h"

#include <cstdio>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace app
{
    void GpuMessages::add(std::string_view text)
    {
        const std::scoped_lock lock(m_mutex);
        if (m_news.count++ == 0)
        {
            m_news.first = text;
        }
        if (!m_holding)
        {
            print(text);
        }
        else if (m_held.size() < MAX_HELD)
        {
            m_held.emplace_back(text);
        }
        else
        {
            ++m_dropped;
        }
    }

    void GpuMessages::attach_line(ProgressLine &line)
    {
        const std::scoped_lock lock(m_mutex);
        m_line = &line;
    }

    void GpuMessages::detach_line()
    {
        const std::scoped_lock lock(m_mutex);
        m_line = nullptr;
    }

    void GpuMessages::hold()
    {
        const std::scoped_lock lock(m_mutex);
        m_holding = m_terminal;
    }

    void GpuMessages::release()
    {
        const std::scoped_lock lock(m_mutex);
        m_holding = false;
        for (const std::string &text : m_held)
        {
            print(text);
        }
        if (m_dropped > 0)
        {
            print("note: " + std::to_string(m_dropped) + " more GPU messages not shown");
        }
        std::vector<std::string>().swap(m_held);
        m_dropped = 0;
    }

    GpuMessages::News GpuMessages::take_news()
    {
        const std::scoped_lock lock(m_mutex);
        return std::exchange(m_news, News{});
    }

    bool GpuMessages::pending() const
    {
        const std::scoped_lock lock(m_mutex);
        return m_news.count > 0;
    }

    // Drivers write these, so their control characters must not reach the terminal.
    void GpuMessages::print(std::string_view text)
    {
        const std::string clean = sanitize_lines(text);
        if (m_line != nullptr)
        {
            m_line->print(clean);
        }
        else
        {
            std::fprintf(m_err, "%s\n", clean.c_str());
            std::fflush(m_err);
        }
    }

    GpuMessages &gpu_messages()
    {
        static GpuMessages messages(stderr, platform::is_tty(2));
        return messages;
    }

    std::optional<viewer::HudMessage> news_message(const GpuMessages::News &news)
    {
        if (news.count == 0)
        {
            return std::nullopt;
        }
        // The bar has one line, which cuts a long message, so the count goes first.
        std::string text = news.first.substr(0, news.first.find('\n'));
        if (news.count > 1)
        {
            text = std::to_string(news.count) + " GPU messages: " + text;
        }
        return viewer::HudMessage{ .text = std::move(text), .kind = viewer::MessageKind::Warning };
    }
} // namespace app
