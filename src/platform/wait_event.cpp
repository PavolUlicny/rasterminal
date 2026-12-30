#include "src/platform/wait_event.h"

#include "src/platform/control.h"

#include <system_error>

#ifndef _WIN32
#include <cerrno>
#include <unistd.h>
#endif

namespace platform
{
#ifdef _WIN32
    WaitEvent::WaitEvent() : m_native(CreateEventW(nullptr, TRUE, FALSE, nullptr))
    {
        if (m_native == nullptr)
        {
            throw std::system_error(
                static_cast<int>(GetLastError()), std::system_category(), "cannot create an event object"
            );
        }
    }

    WaitEvent::~WaitEvent()
    {
        CloseHandle(m_native);
    }

    void WaitEvent::set() noexcept
    {
        SetEvent(m_native);
    }

    void WaitEvent::clear() noexcept
    {
        ResetEvent(m_native);
    }
#else
    WaitEvent::WaitEvent()
    {
        int fds[2] = { -1, -1 };
        if (!detail::open_nonblocking_pipe(fds))
        {
            throw std::system_error(errno, std::generic_category(), "cannot open a pipe");
        }
        m_native = fds[0];
        m_write = fds[1];
    }

    WaitEvent::~WaitEvent()
    {
        close(m_native);
        close(m_write);
    }

    void WaitEvent::set() noexcept
    {
        if (!m_set)
        {
            const char byte = 0;
            m_set = write(m_write, &byte, 1) == 1;
        }
    }

    void WaitEvent::clear() noexcept
    {
        if (m_set)
        {
            char byte = 0;
            m_set = read(m_native, &byte, 1) != 1;
        }
    }
#endif
} // namespace platform
