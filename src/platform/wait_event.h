#pragma once

namespace platform
{
    // What one thread sets to end another's wait in wait_for_event or wait_for_input: a pipe on
    // POSIX, an event object on Windows. It stays set until it is cleared. set and clear may not
    // run at the same time.
    class WaitEvent
    {
      public:
#ifdef _WIN32
        using Native = void *; // a HANDLE
#else
        using Native = int; // readable while the event is set
#endif

        // Throws std::system_error when the system has no more of them.
        WaitEvent();
        ~WaitEvent();
        WaitEvent(const WaitEvent &) = delete;
        WaitEvent &operator=(const WaitEvent &) = delete;
        WaitEvent(WaitEvent &&) = delete;
        WaitEvent &operator=(WaitEvent &&) = delete;

        void set() noexcept;
        void clear() noexcept;
        [[nodiscard]] Native native() const noexcept { return m_native; }

      private:
        Native m_native{};
#ifndef _WIN32
        int m_write = -1;
        bool m_set = false; // so that setting it again cannot fill the pipe
#endif
    };
} // namespace platform
