#include "src/terminal/input_queue.h"

#include "src/platform/control.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>

namespace terminal
{
    bool InputQueue::push(std::string_view bytes, Clock::time_point at)
    {
        std::unique_lock lock(m_mutex);
        m_room.wait(lock, [this] { return m_stopped || m_waiting < LIMIT; });
        if (m_stopped)
        {
            return false;
        }
        m_chunks.push_back({ .bytes = std::string(bytes), .taken = 0, .at = at });
        m_waiting += bytes.size();
        m_ready.set();
        return true;
    }

    void InputQueue::close()
    {
        const std::scoped_lock lock(m_mutex);
        m_closed = true;
        m_ready.set();
    }

    void InputQueue::wake()
    {
        const std::scoped_lock lock(m_mutex);
        m_ready.set();
    }

    void InputQueue::stop_waiting()
    {
        {
            const std::scoped_lock lock(m_mutex);
            m_stopped = true;
        }
        m_room.notify_all();
    }

    void InputQueue::clear()
    {
        const std::scoped_lock lock(m_mutex);
        m_chunks.clear();
        m_waiting = 0;
        m_closed = false;
        m_stopped = false;
        m_ready.clear();
    }

    int InputQueue::take(char *out, int cap, Clock::time_point &at)
    {
        size_t count = 0;
        {
            const std::scoped_lock lock(m_mutex);
            if (m_chunks.empty())
            {
                m_ready.clear();
                return m_closed ? -1 : 0;
            }
            Chunk &chunk = m_chunks.front();
            count = std::min(chunk.bytes.size() - chunk.taken, static_cast<size_t>(cap));
            std::memcpy(out, chunk.bytes.data() + chunk.taken, count);
            at = chunk.at;
            chunk.taken += count;
            m_waiting -= count;
            if (chunk.taken == chunk.bytes.size())
            {
                m_chunks.pop_front();
            }
        }
        m_room.notify_one();
        return static_cast<int>(count);
    }

    bool InputQueue::wait(int timeout_ms) const
    {
        return platform::wait_for_event(m_ready, timeout_ms);
    }
} // namespace terminal
