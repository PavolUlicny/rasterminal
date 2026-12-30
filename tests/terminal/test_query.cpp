#include "src/terminal/query.h"

#include "tests/test.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <string>
#include <thread>

namespace
{
    using Clock = std::chrono::steady_clock;
    using std::chrono::milliseconds;

    // A terminal that sends `reply` after `delay` and then nothing.
    struct Terminal
    {
        std::string reply;
        milliseconds delay{ 0 };
        Clock::time_point start = Clock::now();
        size_t sent = 0;
        // The longest wait asked for after the whole reply arrived.
        int longest_wait_after = 0;

        int operator()(char *out, int capacity, int timeout_ms)
        {
            const Clock::time_point until = Clock::now() + milliseconds(timeout_ms);
            const Clock::time_point due = start + delay;
            if (sent == reply.size())
            {
                longest_wait_after = std::max(longest_wait_after, timeout_ms);
            }
            if (sent == reply.size() || due > until)
            {
                std::this_thread::sleep_until(until);
                return timeout_ms == 0 ? -1 : 0;
            }
            std::this_thread::sleep_until(due);
            const size_t count = std::min(static_cast<size_t>(capacity), reply.size() - sent);
            std::memcpy(out, reply.data() + sent, count);
            sent += count;
            return static_cast<int>(count);
        }
    };

    struct Outcome
    {
        terminal::QueryResult result;
        milliseconds took{ 0 };
        int longest_wait_after = 0;
    };

    Outcome ask(const std::string &reply, milliseconds delay = milliseconds(0))
    {
        Outcome outcome;
        Terminal terminal{ .reply = reply, .delay = delay };
        const Clock::time_point start = terminal.start;
        terminal::read_replies(std::ref(terminal), outcome.result);
        outcome.took = std::chrono::duration_cast<milliseconds>(Clock::now() - start);
        outcome.longest_wait_after = terminal.longest_wait_after;
        return outcome;
    }

    constexpr char STATUS[] = "\033[0n";
    constexpr char DA1[] = "\033[?62;4c";
} // namespace

// The Windows 10 console answers DA1 alone. The lower bounds show that the other marker gets its
// time; the upper ones leave room for a busy machine below the second a silent terminal takes.
TEST(query, one_end_marker_ends_the_wait_early)
{
    for (const char *marker : { DA1, STATUS })
    {
        const Outcome quick = ask(marker);
        ASSERT_FALSE(quick.result.replies.complete());
        ASSERT_TRUE(quick.took >= milliseconds(99));
        ASSERT_TRUE(quick.took < milliseconds(900));
    }
    ASSERT_TRUE(ask(DA1).result.replies.sixel);
    // A slow link: as long again as the first took.
    const Outcome slow = ask(DA1, milliseconds(250));
    ASSERT_TRUE(slow.took >= milliseconds(499));
    ASSERT_TRUE(slow.took < milliseconds(990));
}

TEST(query, both_end_markers_end_the_wait_at_once)
{
    const Outcome outcome = ask(std::string(STATUS) + DA1, milliseconds(20));
    ASSERT_TRUE(outcome.result.replies.complete());
    ASSERT_EQ(outcome.longest_wait_after, 0);
}

TEST(query, replies_past_the_buffer_arrive_in_parts)
{
    std::string keys(5000, 'q');
    const Outcome outcome = ask(keys + STATUS + DA1);
    ASSERT_TRUE(outcome.result.replies.complete());
    ASSERT_TRUE(outcome.result.replies.sixel);
}

// A string that never ends fills the buffer, which must not turn into a busy wait.
TEST(query, an_endless_reply_ends_the_wait)
{
    const Outcome outcome = ask("\033]" + std::string(5000, 'x'));
    ASSERT_FALSE(outcome.result.replies.complete());
    ASSERT_TRUE(outcome.took < milliseconds(900));
}
