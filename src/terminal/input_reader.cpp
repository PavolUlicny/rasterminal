#include "src/terminal/input_reader.h"

#include "src/terminal/input.h"
#include "src/terminal/input_queue.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstring>
#include <optional>

namespace terminal
{
    namespace
    {
        // Retain the introducer and any trailing ST-prefix ESC.
        void enter_skip(detail::Pending &p)
        {
            const bool ends_on_esc = p.buf[p.len - 1] == '\033';
            p.len = 2;
            if (ends_on_esc)
            {
                p.buf[2] = '\033';
                p.len = 3;
            }
            p.skipping = true;
        }

        // Compact the fixed buffer instead of tracking a second offset.
        void consume(detail::Pending &p, int n)
        {
            p.len -= n;
            if (p.len > 0)
            {
                std::memmove(p.buf, p.buf + n, static_cast<size_t>(p.len));
            }
        }

        InputEvent closed_event()
        {
            InputEvent ev;
            ev.type = InputEvent::Type::Closed;
            return ev;
        }
    } // namespace

    InputReader::InputReader(InputQueue &input, bool pixel_mouse) noexcept : m_input(&input), m_pixel_mouse(pixel_mouse)
    {
    }

    void InputReader::end_input_pass() noexcept
    {
        m_pending.refills = 0;
    }

    void InputReader::wait(std::optional<std::chrono::steady_clock::time_point> deadline) const
    {
        using Clock = std::chrono::steady_clock;
        const detail::Pending &p = m_pending;
        if (p.closed)
        {
            return;
        }
        if (p.len > 0)
        {
            // poll() gives up on a stalled skip when a rate window closes, and times out any
            // other prefix once it is older than the partial timeout. Both act only when the age
            // exceeds the limit, hence the extra tick.
            const Clock::time_point due = p.skipping
                                              ? p.meter.window + std::chrono::milliseconds(detail::RATE_WINDOW_MS)
                                              : p.last_growth + std::chrono::milliseconds(detail::PARTIAL_TIMEOUT_MS);
            const Clock::time_point after = due + Clock::duration(1);
            deadline = deadline ? std::min(*deadline, after) : after;
        }
        for (;;)
        {
            int timeout_ms = -1;
            if (deadline)
            {
                const Clock::time_point now = Clock::now();
                if (now >= *deadline)
                {
                    return;
                }
                // Rounded up, so a timeout never returns before the deadline and the caller spins.
                const auto ms = std::chrono::ceil<std::chrono::milliseconds>(*deadline - now).count();
                timeout_ms = static_cast<int>(std::min<decltype(ms)>(ms, INT_MAX));
            }
            if (m_input->wait(timeout_ms))
            {
                return;
            }
        }
    }

    InputEvent InputReader::poll()
    {
        detail::Pending &p = m_pending;
        if (p.closed)
        {
            return closed_event();
        }

        // Prevent staleness checks on a call that just extended the prefix.
        bool read_this_call = false;

        // Each loop consumes buffered bytes or performs one bounded read.
        for (;;)
        {
            if (p.skipping)
            {
                // A skipped sequence has a missing middle and must never be decoded.
                const int end = detail::skip_scan(p.buf, p.len);
                if (end > 0)
                {
                    consume(p, end);
                    p.skipping = false;
                    continue;
                }
                // Handle an unfinished skip like any other partial sequence.
            }
            else
            {
                detail::ParseResult r = detail::parse_input(p.buf, p.len);
                if (r.kind != detail::ParseResult::Kind::Incomplete)
                {
                    consume(p, r.consumed);
                    if (r.kind == detail::ParseResult::Kind::Complete)
                    {
                        r.event.mouse.pixels = r.event.type == InputEvent::Type::Mouse && m_pixel_mouse;
                        // No bytes are taken while an event is still in the buffer, so the last
                        // ones taken completed this one.
                        r.event.at = p.last_growth;
                        return r.event;
                    }
                    continue;
                }
            }

            // Keep the family prefix and scan later bytes for the terminator.
            if (p.len >= detail::MAX_PENDING)
            {
                enter_skip(p);
                continue;
            }

            // Refill within the pass budget. A spent budget is not evidence of staleness.
            if (p.refills >= detail::MAX_REFILLS_PER_PASS)
            {
                end_input_pass();
                return InputEvent{};
            }
            p.refills++;
            std::chrono::steady_clock::time_point arrived;
            const int just_read = m_input->take(p.buf + p.len, detail::MAX_PENDING - p.len, arrived);
            if (just_read < 0)
            {
                p = detail::Pending{};
                p.closed = true;
                return closed_event();
            }
            if (just_read > 0)
            {
                p.len += just_read;
                p.last_growth = arrived;
                read_this_call = true;
                p.meter.record(just_read);
                continue;
            }

            // Share one clock read between the stale-prefix and rate checks.
            const auto now = std::chrono::steady_clock::now();

            // A growing prefix is not stale; long skips use the arrival-rate floor.
            if (!p.skipping && !read_this_call && p.len > 0 &&
                now - p.last_growth > std::chrono::milliseconds(detail::PARTIAL_TIMEOUT_MS))
            {
                // A lone ESC with nothing after it is the Esc key; every other stale prefix
                // could be the start of a reply and is never dispatched.
                if (p.len == 1 && p.buf[0] == '\033')
                {
                    p.len = 0;
                    InputEvent ev;
                    ev.type = InputEvent::Type::Key;
                    ev.key.key = keys::ESC;
                    ev.key.plain = true;
                    ev.at = p.last_growth;
                    return ev;
                }
                // Skip stale payload-sized prefixes; discard stale key-sized prefixes.
                if (p.len >= detail::MAX_KEY_SEQUENCE)
                {
                    enter_skip(p);
                    continue;
                }
                p.len = 0;
                continue;
            }

            // Abandon an unterminated skip once measured arrivals fall below the floor.
            const bool starved = p.meter.below_floor(now);
            if (p.skipping && starved)
            {
                p.len = 0;
                p.skipping = false;
                continue;
            }

            // Type::None ends the caller's drain pass.
            end_input_pass();
            return InputEvent{};
        }
    }
} // namespace terminal
