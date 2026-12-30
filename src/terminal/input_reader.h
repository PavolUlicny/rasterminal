#pragma once

#include "src/terminal/input.h"
#include "src/terminal/input_queue.h"

#include <algorithm>
#include <chrono>
#include <optional>

namespace terminal
{
    namespace detail
    {
        // Longer terminal replies use the skip path.
        constexpr int MAX_PENDING = 1024;

        // Maximum inter-byte gap, not total sequence time. A lone ESC this old is the Esc key.
        constexpr int PARTIAL_TIMEOUT_MS = 50;

        // A stalled prefix beyond this is terminal payload, not a keypress.
        constexpr int MAX_KEY_SEQUENCE = 64;

        // Abandon skipped replies below this arrival rate.
        constexpr int RATE_WINDOW_MS = 500;
        constexpr int RATE_QUOTA = 128;

        // Carry burst credit for at most this many windows.
        constexpr int RATE_MAX_CARRY = 2 * RATE_QUOTA;

        // Cap the charge after a long pause.
        constexpr int RATE_MAX_WINDOWS = 4;

        // Leave room for one maximum charge plus carry.
        constexpr int RATE_MAX_CREDIT = (RATE_MAX_WINDOWS * RATE_QUOTA) + RATE_MAX_CARRY;

        struct ArrivalMeter
        {
            int credit = 0;
            std::chrono::steady_clock::time_point window;

            void record(int bytes) { credit = std::min(credit + bytes, RATE_MAX_CREDIT); }

            // Report starvation only after at least one full window closes.
            bool below_floor(std::chrono::steady_clock::time_point now)
            {
                const auto span = std::chrono::milliseconds(RATE_WINDOW_MS);
                if (window == std::chrono::steady_clock::time_point{})
                {
                    // Start the first window without charging it.
                    window = now;
                }
                if (now - window < span)
                {
                    return false;
                }
                const auto elapsed = (now - window) / span;
                const int windows = static_cast<int>(std::min<decltype(elapsed)>(elapsed, RATE_MAX_WINDOWS));
                const int quota = windows * RATE_QUOTA;
                const bool starved = credit < quota;
                window = now;
                credit = std::clamp(credit - quota, 0, RATE_MAX_CARRY);
                return starved;
            }
        };

        // Reaching this per-pass read limit drops nothing.
        constexpr int MAX_REFILLS_PER_PASS = 1024;

        // Pending bytes persist across calls; last_growth times partial reassembly.
        struct Pending
        {
            char buf[MAX_PENDING] = {};
            int len = 0;
            // When the last of them came to the terminal's input.
            std::chrono::steady_clock::time_point last_growth;
            // Skip mode keeps only the introducer and a possible ST-prefix ESC.
            bool skipping = false;
            // Measure arrivals before skip mode starts.
            ArrivalMeter meter;
            // A drain pass spans poll calls until Type::None.
            int refills = 0;
            bool closed = false;
        };
    } // namespace detail

    // Reassembles split events from the terminal's input and discards stale or unterminated
    // sequences. Only wait() blocks.
    class InputReader
    {
      public:
        // `input` outlives the reader, and nothing else takes from it. pixel_mouse says the session
        // turned on SGR pixel reports (mode 1016), which look the same as cell reports.
        InputReader(InputQueue &input, bool pixel_mouse) noexcept;

        // One event, or Type::None when no complete event is buffered, which ends the drain pass.
        // Type::Closed after EOF or a read error, and on every call after that.
        [[nodiscard]] InputEvent poll();

        // Releases the read budget when a caller stops draining before Type::None.
        void end_input_pass() noexcept;

        // Blocks until input arrives, the input hangs up, a signal or console event ends
        // InputQueue::wait, or `deadline` passes (none: no limit). Buffered bytes that
        // poll() will time out bring the deadline forward to that time. Reads nothing; poll()
        // takes what arrived. May return early, so callers check everything after each return.
        void wait(std::optional<std::chrono::steady_clock::time_point> deadline) const;

        // Tests age the buffered bytes through this instead of sleeping.
        [[nodiscard]] detail::Pending &pending() noexcept { return m_pending; }

      private:
        InputQueue *m_input; // a pointer, so that a reader can be assigned
        bool m_pixel_mouse;
        detail::Pending m_pending;
    };
} // namespace terminal
