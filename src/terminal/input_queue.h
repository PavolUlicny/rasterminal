#pragma once

#include "src/platform/wait_event.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace terminal
{
    // The terminal's bytes with the time they came, on their way from the thread that reads them
    // to the loop.
    class InputQueue
    {
      public:
        using Clock = std::chrono::steady_clock;

        // A program that floods the terminal's input while the loop is busy waits past this.
        static constexpr size_t LIMIT = size_t{ 1 } << 20U;

        // The reading thread's side. Bytes wait for room first; false when stop_waiting ended that,
        // which drops them.
        bool push(std::string_view bytes, Clock::time_point at);
        // The input hung up or failed, after the bytes pushed so far.
        void close();
        // Ends the loop's wait without a byte.
        void wake();

        // Ends a push that waits for room, and lets none wait until `clear`.
        void stop_waiting();
        // Drops everything, for a new start.
        void clear();

        // The loop's side. The next bytes, at most `cap`, all of which came at `at`: the count, 0
        // when none are waiting, -1 once the input is closed and nothing is left.
        int take(char *out, int cap, Clock::time_point &at);
        // Blocks until there is something to take, wake was called since the last take that found
        // nothing, a handler ended platform::wait_for_event, or timeout_ms passed (negative: no
        // limit), which alone gives false.
        [[nodiscard]] bool wait(int timeout_ms) const;

      private:
        struct Chunk
        {
            std::string bytes;
            size_t taken = 0;
            Clock::time_point at;
        };

        std::mutex m_mutex;
        std::condition_variable m_room;
        std::deque<Chunk> m_chunks;
        size_t m_waiting = 0; // bytes in m_chunks not taken
        bool m_closed = false;
        bool m_stopped = false;
        platform::WaitEvent m_ready;
    };
} // namespace terminal
