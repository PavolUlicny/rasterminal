#pragma once

#include "src/terminal/input_queue.h"

#include "src/platform/stack_thread.h"
#include "src/platform/wait_event.h"

#include <atomic>
#include <optional>

namespace terminal
{
    // Reads the terminal on a thread of its own, so that a terminal's answer carries the time it
    // came and not the time the loop, busy with a frame, got to it. While it runs nothing else may
    // read the terminal.
    class InputFeed
    {
      public:
        // `fd` is the terminal's input, blocking or not. Windows reads the process console instead.
        explicit InputFeed(int fd) noexcept : m_fd(fd) {}
        ~InputFeed() { stop(); }
        InputFeed(const InputFeed &) = delete;
        InputFeed &operator=(const InputFeed &) = delete;
        InputFeed(InputFeed &&) = delete;
        InputFeed &operator=(InputFeed &&) = delete;

        // From one thread. start throws std::system_error when the system has no thread for it.
        void start();
        // Returns once the thread is gone. The queue then holds what it read.
        void stop() noexcept;

        [[nodiscard]] InputQueue &queue() noexcept { return m_queue; }

      private:
        void run();

        int m_fd;
        InputQueue m_queue;
        platform::WaitEvent m_stop;
        std::atomic_bool m_done = true;
        std::optional<platform::StackThread> m_thread; // uses everything above
    };
} // namespace terminal
