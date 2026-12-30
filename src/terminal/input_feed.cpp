#include "src/terminal/input_feed.h"

#include "src/platform/control.h"
#include "src/platform/stack_thread.h"
#include "src/terminal/input_queue.h"

#include <array>
#include <cstddef>
#include <string_view>

namespace terminal
{
    void InputFeed::start()
    {
        if (m_thread)
        {
            return;
        }
        m_queue.clear();
        m_stop.clear();
        m_done = false;
        try
        {
            m_thread.emplace(platform::WORKER_STACK_BYTES, [this] { run(); });
        }
        catch (...)
        {
            m_done = true;
            throw;
        }
    }

    void InputFeed::stop() noexcept
    {
        if (!m_thread)
        {
            return;
        }
        m_stop.set();
        m_queue.stop_waiting();
        platform::end_terminal_read(m_done);
        m_thread.reset();
    }

    void InputFeed::run()
    {
        {
            const platform::TerminalReaderThread reader;
            std::array<char, 4096> bytes{};
            while (platform::wait_for_input(m_fd, m_stop))
            {
                // Without waiting for the loop, since Windows reports Ctrl+C on this wait forever.
                if (platform::interrupt_requested())
                {
                    m_queue.wake();
                    break;
                }
                const int count = platform::read_waiting_input(m_fd, bytes.data(), static_cast<int>(bytes.size()));
                const InputQueue::Clock::time_point now = InputQueue::Clock::now();
                if (count < 0)
                {
                    m_queue.close();
                    break;
                }
                if (count == 0)
                {
                    // A resize of a Windows console brings no byte.
                    m_queue.wake();
                    continue;
                }
                if (!m_queue.push(std::string_view(bytes.data(), static_cast<size_t>(count)), now))
                {
                    break;
                }
            }
        }
        m_done = true;
    }
} // namespace terminal
