#include "tests/test.h"
#include "tests/platform/test_util.h"
#include "src/platform/control.h"
#include "src/terminal/input_reader.h"
#include "src/terminal/input.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

// Leftover sequence bytes become live keybindings.

// Pipes exercise POSIX buffering but cannot emulate Windows console input.

#ifndef _WIN32
namespace
{
    using Type = terminal::InputEvent::Type;

    // A pipe and a reader on its read end.
    struct Feed
    {
        int read_fd = -1;
        int write_fd = -1;
        bool ok = false;
        terminal::InputReader reader;

        explicit Feed(bool pixel_mouse = false) : reader(open_pipe(), pixel_mouse) {}

        // Reject short writes.
        [[nodiscard]] bool push(const std::string &bytes) const
        {
            const ssize_t n = write(write_fd, bytes.data(), bytes.size());
            return n >= 0 && static_cast<size_t>(n) == bytes.size();
        }

        void close_writer()
        {
            test_close(write_fd);
            write_fd = -1;
        }

        ~Feed()
        {
            for (const int fd : { read_fd, write_fd })
            {
                if (fd >= 0)
                {
                    test_close(fd);
                }
            }
        }
        Feed(const Feed &) = delete;
        Feed &operator=(const Feed &) = delete;
        Feed(Feed &&) = delete;
        Feed &operator=(Feed &&) = delete;

      private:
        int open_pipe()
        {
            int fds[2] = { -1, -1 };
            if (pipe(fds) == 0)
            {
                read_fd = fds[0];
                write_fd = fds[1];
                // A push the pipe cannot hold fails instead of blocking the test, which reads only
                // after it returns.
                const int flags = fcntl(write_fd, F_GETFL);
                ok = flags >= 0 &&
                     fcntl(write_fd, F_SETFL, static_cast<int>(static_cast<unsigned>(flags) | O_NONBLOCK)) == 0;
            }
            return read_fd;
        }
    };

    Type next_type(Feed &in)
    {
        return in.reader.poll().type;
    }

    void expect_q(Feed &in)
    {
        const terminal::InputEvent ev = in.reader.poll();
        ASSERT_EQ(ev.type, Type::Key);
        ASSERT_EQ(ev.key.key, static_cast<uint32_t>('q'));
        ASSERT_EQ(next_type(in), Type::None);
    }

    // Keeps the buffered bytes from going stale however long the machine stalls the test.
    void keep_pending_fresh(Feed &in)
    {
        in.reader.pending().last_growth = std::chrono::steady_clock::now() + std::chrono::hours(1);
    }

    // Makes the buffered bytes look older than the partial-sequence timeout.
    void age_pending(Feed &in)
    {
        in.reader.pending().last_growth =
            std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
    }
} // namespace

TEST(input_reader, a_lone_escape_becomes_esc_after_the_timeout_and_not_before)
{
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033"));
    ASSERT_EQ(next_type(in), Type::None);
    keep_pending_fresh(in);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_EQ(in.reader.pending().len, 1);

    age_pending(in);
    const terminal::InputEvent ev = in.reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(ev.key.key, terminal::keys::ESC);
    ASSERT_EQ(ev.key.modifiers, 0);
    ASSERT_EQ(ev.key.kind, terminal::KeyKind::Press);
    ASSERT_EQ(ev.key.text, terminal::NO_CODE_POINT);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_EQ(in.reader.pending().len, 0);
}

TEST(input_reader, escape_then_a_byte_before_the_timeout_is_alt)
{
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("x"));
    const terminal::InputEvent ev = in.reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(ev.key.key, static_cast<uint32_t>('x'));
    ASSERT_EQ(ev.key.modifiers, terminal::modifier_bit(terminal::Modifier::Alt));
    ASSERT_EQ(next_type(in), Type::None);
}

TEST(input_reader, a_stalled_csi_introducer_is_discarded_not_dispatched)
{
    // ESC [ is Alt+[ or a CSI cut short; dispatching either guess could be wrong.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033["));
    ASSERT_EQ(next_type(in), Type::None);
    age_pending(in);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_EQ(in.reader.pending().len, 0);
    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, two_escapes_drop_the_first_and_time_out_the_second)
{
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033\033"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_EQ(in.reader.pending().len, 1);
    age_pending(in);
    ASSERT_EQ(in.reader.poll().key.key, terminal::keys::ESC);
}

TEST(input_reader, mouse_positions_are_pixels_only_in_pixel_mode)
{
    // The bytes are the same in both modes (xterm ctlseqs, "SGR-Pixels (1016)").
    for (const bool pixels : { false, true })
    {
        Feed in(pixels);
        ASSERT_TRUE(in.ok);
        ASSERT_TRUE(in.push("\033[<32;1234;567Mq"));
        const terminal::InputEvent ev = in.reader.poll();
        ASSERT_EQ(ev.type, Type::Mouse);
        ASSERT_EQ(ev.mouse.kind, terminal::MouseKind::Drag);
        ASSERT_EQ(ev.mouse.button, terminal::MouseButton::Left);
        ASSERT_EQ(ev.mouse.x, 1234U);
        ASSERT_EQ(ev.mouse.y, 567U);
        ASSERT_EQ(ev.mouse.pixels, pixels);
        const terminal::InputEvent key = in.reader.poll();
        ASSERT_EQ(key.type, Type::Key);
        ASSERT_FALSE(key.mouse.pixels);
    }
}

TEST(input_reader, a_nonblocking_pipe_with_nothing_to_read_gives_no_event)
{
    Feed in;
    ASSERT_TRUE(in.ok);
    const int flags = fcntl(in.read_fd, F_GETFL);
    ASSERT_TRUE(flags >= 0);
    ASSERT_EQ(fcntl(in.read_fd, F_SETFL, flags | O_NONBLOCK), 0);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, eof_gives_closed_after_the_buffered_events)
{
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("q\033[1"));
    in.close_writer();
    const terminal::InputEvent ev = in.reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(next_type(in), Type::Closed);
    // Closed stays closed, so a caller that missed it still exits.
    ASSERT_EQ(next_type(in), Type::Closed);
}

// Ctrl+Z flushes a terminal's input, which can happen after poll reported it. An empty datagram
// is the same to the reader: poll reports it, read returns 0, and nothing is waiting after it.
TEST(input_reader, input_flushed_before_the_read_does_not_give_closed)
{
    int fds[2] = { -1, -1 };
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_DGRAM, 0, fds), 0);
    const platform_test::ScopedFd in(fds[0]);
    const platform_test::ScopedFd out(fds[1]);
    char bytes[8] = {};
    ASSERT_EQ(send(out.fd, "", 0, 0), 0);
    ASSERT_EQ(platform::read_input_slice(in.fd, bytes, sizeof bytes, 1000), 0);
    terminal::InputReader reader(in.fd, false);
    ASSERT_EQ(send(out.fd, "", 0, 0), 0);
    ASSERT_EQ(reader.poll().type, Type::None);
    ASSERT_EQ(send(out.fd, "", 0, 0), 0);
    ASSERT_EQ(send(out.fd, "q", 1, 0), 1);
    const terminal::InputEvent ev = reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(ev.key.key, static_cast<unsigned>('q'));
}

TEST(input_reader, a_closed_descriptor_gives_closed)
{
    int fds[2] = { -1, -1 };
    ASSERT_EQ(pipe(fds), 0);
    test_close(fds[0]);
    test_close(fds[1]);
    // poll() reports the stale descriptor as POLLNVAL.
    terminal::InputReader reader(fds[0], false);
    ASSERT_EQ(reader.poll().type, Type::Closed);
}

TEST(input_reader, two_readers_keep_separate_state)
{
    Feed first;
    Feed second;
    ASSERT_TRUE(first.ok && second.ok);
    ASSERT_TRUE(first.push("\033["));
    ASSERT_EQ(next_type(first), Type::None);
    // With a shared buffer this would complete the first reader's CSI as an arrow.
    ASSERT_TRUE(second.push("A"));
    const terminal::InputEvent letter = second.reader.poll();
    ASSERT_EQ(letter.type, Type::Key);
    ASSERT_EQ(letter.key.key, static_cast<uint32_t>('a'));
    ASSERT_TRUE(first.push("A"));
    const terminal::InputEvent arrow = first.reader.poll();
    ASSERT_EQ(arrow.type, Type::Key);
    ASSERT_EQ(arrow.key.key, terminal::keys::UP);
}

TEST(input_reader, reassembles_a_sequence_split_across_calls)
{
    // Hold a fragmented sequence until it is complete.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("["));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("A"));
    const terminal::InputEvent ev = in.reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(ev.key.key, terminal::keys::UP);
}

TEST(input_reader, reassembly_survives_a_frame_slower_than_the_timeout)
{
    // A slow poll must not make a growing partial stale.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033"));
    ASSERT_EQ(next_type(in), Type::None);
    age_pending(in);
    ASSERT_TRUE(in.push("[A"));
    const terminal::InputEvent ev = in.reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(ev.key.key, terminal::keys::UP);
    ASSERT_EQ(next_type(in), Type::None);
}

TEST(input_reader, over_length_sequence_is_consumed_to_its_terminator)
{
    // Skip over-length sequences through their family terminator.
    Feed in;
    ASSERT_TRUE(in.ok);
    const int n = terminal::detail::MAX_PENDING;
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(static_cast<size_t>(n) * 3, 'q')));
    for (int frame = 0; frame < 8; frame++)
    {
        ASSERT_EQ(next_type(in), Type::None);
    }

    ASSERT_TRUE(in.push("\a"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, over_length_sequence_survives_any_delivery_pattern)
{
    // Chunking must not change over-length sequence handling.
    for (int chunk : { terminal::detail::MAX_PENDING, 400, 8 })
    {
        Feed in;
        ASSERT_TRUE(in.ok);
        ASSERT_TRUE(in.push("\033]52;c;"));
        const int chunks = (3 * terminal::detail::MAX_PENDING) / chunk;
        for (int i = 0; i < chunks; i++)
        {
            ASSERT_TRUE(in.push(std::string(static_cast<size_t>(chunk), 'q')));
            ASSERT_EQ(next_type(in), Type::None);
        }
        ASSERT_TRUE(in.reader.pending().skipping);
        ASSERT_TRUE(in.push("\a"));
        ASSERT_EQ(next_type(in), Type::None);
        ASSERT_TRUE(in.push("q"));
        expect_q(in);
    }
}

TEST(input_reader, over_length_sequence_survives_gaps_between_chunks)
{
    // Skip mode must survive gaps between payload chunks.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q')));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    for (int chunk = 0; chunk < 6; chunk++)
    {
        in.reader.pending().last_growth =
            std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
        // Isolate the inter-chunk timeout from the rate floor.
        in.reader.pending().meter.window = std::chrono::steady_clock::now();
        ASSERT_EQ(next_type(in), Type::None);
        ASSERT_TRUE(in.push(std::string(400, 'q')));
        ASSERT_EQ(next_type(in), Type::None);
    }

    ASSERT_TRUE(in.push("\a"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, a_stalled_long_partial_becomes_a_skip_not_a_dispatch)
{
    // Promote a payload-sized stale partial to skip mode.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(400, 'q')));
    ASSERT_EQ(next_type(in), Type::None);
    in.reader.pending().last_growth =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    ASSERT_TRUE(in.push("\a"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, a_sequence_arriving_inside_a_skip_does_not_end_it)
{
    // An ESC sequence inside a string reply is payload, not a skip terminator.
    Feed in;
    ASSERT_TRUE(in.ok);
    const int n = terminal::detail::MAX_PENDING;
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(static_cast<size_t>(n) * 2, 'A')));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    ASSERT_TRUE(in.push("\033[<32;40;12M" + std::string("AAqAA")));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    ASSERT_TRUE(in.push("\a"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, a_sequence_arriving_inside_a_skipped_csi_parses_whole)
{
    // ESC ends a skipped CSI and starts the next sequence.
    Feed in;
    ASSERT_TRUE(in.ok);
    const int n = terminal::detail::MAX_PENDING;
    ASSERT_TRUE(in.push("\033[" + std::string(static_cast<size_t>(n) * 2, '1')));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    // The following X10 payload contains a live 'q' binding.
    ASSERT_TRUE(in.push(std::string("\033[M\x20\x71\x21", 6)));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, a_skipped_csi_still_ends_at_its_own_final_byte)
{
    Feed in;
    ASSERT_TRUE(in.ok);
    const int n = terminal::detail::MAX_PENDING;
    ASSERT_TRUE(in.push("\033[" + std::string(static_cast<size_t>(n) * 2, '1')));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    ASSERT_TRUE(in.push("~"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);
}

TEST(input_reader, a_terminator_split_across_the_buffer_boundary_still_ends_the_skip)
{
    // Preserve a trailing ESC that may begin an ST terminator.
    Feed in;
    ASSERT_TRUE(in.ok);
    const auto n = static_cast<size_t>(terminal::detail::MAX_PENDING);
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(n - 8, 'A') + "\033"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("\\"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, an_over_long_csi_does_not_resume_as_a_plain_arrow)
{
    // A skipped CSI final must not decode as an arrow.
    Feed in;
    ASSERT_TRUE(in.ok);
    const auto n = static_cast<size_t>(terminal::detail::MAX_PENDING);
    ASSERT_TRUE(in.push("\033[" + std::string(n - 2, '0')));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("A"));
    ASSERT_EQ(next_type(in), Type::None);

    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, a_backlog_of_unbound_sequences_clears_at_the_rate_it_arrived)
{
    // Drain unbound backlogs in one pass. The backlog spans several reads yet fits a 16 KiB pipe,
    // FreeBSD's size.
    Feed in;
    ASSERT_TRUE(in.ok);
    std::string backlog;
    while (backlog.size() < static_cast<size_t>(4) * terminal::detail::MAX_PENDING)
    {
        backlog += "\033[200~"; // bracketed paste start, consumed and dropped
    }
    ASSERT_TRUE(in.push(backlog));
    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, a_skipped_sequence_never_reports_an_event)
{
    // Never decode a tail after skip mode drops the sequence middle.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033[<0;" + std::string(70, '9'))); // past MAX_KEY_SEQUENCE, then stalls
    ASSERT_EQ(next_type(in), Type::None);
    // The few bytes here are below the rate floor, which would end the skip once a window closed.
    in.reader.pending().meter.window = std::chrono::steady_clock::now() + std::chrono::hours(1);
    in.reader.pending().last_growth =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    // This tail is a valid mouse report by itself.
    ASSERT_TRUE(in.push("32;40;12M"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, the_rate_floor_charges_for_every_window_that_elapsed)
{
    // Charge every elapsed window so the rate floor is frame-rate independent.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'x')));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    // One autorepeat burst cannot cover five elapsed windows.
    const int one_frame_of_typing = 30 * 5; // 30 B/s for 5 s
    ASSERT_TRUE(one_frame_of_typing > terminal::detail::RATE_QUOTA);
    in.reader.pending().meter.credit = one_frame_of_typing;
    in.reader.pending().meter.window =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(5 * terminal::detail::RATE_WINDOW_MS);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);
}

TEST(input_reader, the_arrival_credit_saturates_instead_of_overflowing)
{
    // Saturate credit before signed overflow.
    static_assert(
        terminal::detail::RATE_MAX_CREDIT >= terminal::detail::RATE_MAX_WINDOWS * terminal::detail::RATE_QUOTA,
        "saturated credit must still be able to meet the largest quota a tick charges"
    );
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033]52;c;"));
    for (int i = 0; i < 8; i++)
    {
        ASSERT_TRUE(in.push(std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q')));
        ASSERT_EQ(next_type(in), Type::None);
        ASSERT_TRUE(in.reader.pending().meter.credit <= terminal::detail::RATE_MAX_CREDIT);
        ASSERT_TRUE(in.reader.pending().meter.credit >= 0);
    }
}

TEST(input_reader, end_input_pass_releases_the_read_budget)
{
    // Callers that stop before Type::None must release the per-pass budget.
    Feed in;
    ASSERT_TRUE(in.ok);
    in.reader.pending().refills = terminal::detail::MAX_REFILLS_PER_PASS;
    in.reader.end_input_pass();
    ASSERT_EQ(in.reader.pending().refills, 0);

    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, a_spent_read_budget_does_not_abandon_a_live_partial)
{
    // A spent read budget is not evidence that a partial sequence is stale. Not a lone ESC,
    // which a stale check turns into the Esc key.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033[1"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_EQ(in.reader.pending().len, 3);

    in.reader.pending().refills = terminal::detail::MAX_REFILLS_PER_PASS;
    in.reader.pending().last_growth =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_EQ(in.reader.pending().len, 3); // held, not discarded
    // Reaching the cap ends the pass and releases its budget.
    ASSERT_EQ(in.reader.pending().refills, 0);

    // The next pass can judge the partial stale.
    in.reader.pending().last_growth =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_EQ(in.reader.pending().len, 0);
}

TEST(input_reader, a_skip_promoted_from_a_stalled_partial_inherits_the_measured_rate)
{
    // Seed a promoted skip from the measured arrival rate.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(400, 'q'))); // below MAX_PENDING
    ASSERT_EQ(next_type(in), Type::None);
    in.reader.pending().last_growth =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    // The initial 400 bytes must carry the first rate window.
    in.reader.pending().meter.window =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::RATE_WINDOW_MS + 1);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    ASSERT_TRUE(in.push("\a"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, the_rate_floor_measures_a_rate_not_presence_in_each_window)
{
    // Carry burst credit so the floor measures average rate.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q')));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    // Age two empty windows without sleeping.
    for (int window = 0; window < 2; window++)
    {
        in.reader.pending().meter.window =
            std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::RATE_WINDOW_MS + 1);
        ASSERT_EQ(next_type(in), Type::None);
        ASSERT_TRUE(in.reader.pending().skipping);
    }

    ASSERT_TRUE(in.push("\a"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, an_unterminated_sequence_is_given_up_on_when_it_stops_arriving)
{
    // The rate floor must end an unterminated skip.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q')));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    // Age an empty window without sleeping.
    in.reader.pending().meter.window =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::RATE_WINDOW_MS + 1);
    in.reader.pending().meter.credit = 0;
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, a_skip_advances_at_the_rate_bytes_arrive_not_one_buffer_per_call)
{
    // Consume multiple bufferfuls per drain pass.
    Feed in;
    ASSERT_TRUE(in.ok);
    const auto n = static_cast<size_t>(terminal::detail::MAX_PENDING);
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(n * 8, 'q') + "\a"));
    // One call consumes all eight buffers and the terminator.
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    ASSERT_TRUE(in.push("q"));
    expect_q(in);
}

TEST(input_reader, never_blocks_on_an_incomplete_sequence)
{
    // Many calls, so that a wait of a few milliseconds in each exceeds the limit and the
    // machine's own delays do not.
    constexpr int CALLS = 1000;
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033"));
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_EQ(next_type(in), Type::None);
    keep_pending_fresh(in);
    for (int i = 1; i < CALLS; i++)
    {
        ASSERT_EQ(next_type(in), Type::None);
    }
    ASSERT_TRUE(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
}

namespace
{
    using Clock = std::chrono::steady_clock;
    using std::chrono::milliseconds;

    // Waits with no deadline. A watchdog writes a byte after two seconds, so a wait that misses
    // its cap fails the caller's bound instead of hanging the suite.
    Clock::duration unbounded_wait(Feed &in)
    {
        std::atomic_bool done = false;
        std::thread watchdog(
            [&in, &done]
            {
                for (int i = 0; i < 200 && !done; i++)
                {
                    std::this_thread::sleep_for(milliseconds(10));
                }
                if (!done)
                {
                    (void)in.push("x");
                }
            }
        );
        const Clock::time_point begin = Clock::now();
        in.reader.wait(std::nullopt);
        const Clock::duration waited = Clock::now() - begin;
        done = true;
        watchdog.join();
        return waited;
    }

    constexpr int WATCHED_SIGNALS[] = { SIGINT, SIGTSTP, SIGCONT, SIGWINCH };
    constexpr int WAKING_SIGNALS[] = { SIGINT, SIGTSTP, SIGWINCH };

    // A deadline only a wait that sleeps through its wakeup reaches. A woken wait must end
    // before half of it, which leaves room for sanitizer builds on slow runners.
    constexpr std::chrono::seconds LONG_WAIT{ 10 };

    bool watched_set(sigset_t &signals)
    {
        if (sigemptyset(&signals) != 0)
        {
            return false;
        }
        for (const int signal : WATCHED_SIGNALS)
        {
            if (sigaddset(&signals, signal) != 0)
            {
                return false;
            }
        }
        return true;
    }

    void clear_requests()
    {
        platform::detail::interrupt_flag = 0;
        platform::detail::suspend_flag = 0;
    }

    // Runs `body` in a child with the interactive loop's handlers installed, so they never reach
    // this process. The child's exit status is the result: 0 passes, any other names a step.
    int with_loop_handlers(int (*body)())
    {
        // Buffered output would be written twice.
        std::fflush(stdout);
        std::fflush(stderr);
        const pid_t child = fork();
        if (child < 0)
        {
            return 200;
        }
        if (child == 0)
        {
            sigset_t watched = {};
            for (const int signal : WATCHED_SIGNALS)
            {
                if (std::signal(signal, SIG_DFL) == SIG_ERR)
                {
                    _exit(100);
                }
            }
            if (!watched_set(watched) || pthread_sigmask(SIG_UNBLOCK, &watched, nullptr) != 0 ||
                !platform::install_interrupt_handler() || !platform::install_job_control_handler() ||
                !platform::install_resize_handler())
            {
                _exit(101);
            }
            // Without the handler SIGTSTP would stop the child.
            if (!platform::detail::job_control_installed)
            {
                _exit(102);
            }
            _exit(body());
        }
        int status = 0;
        pid_t waited = 0;
        while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
        {
        }
        if (waited != child)
        {
            return 201;
        }
        return WIFEXITED(status) ? WEXITSTATUS(status) : 202;
    }

    // Each signal comes from another thread while this one waits.
    int signals_end_the_wait()
    {
        Feed in;
        if (!in.ok)
        {
            return 1;
        }
        int step = 10;
        for (const int signal : WAKING_SIGNALS)
        {
            Clock::time_point before_kill;
            std::thread sender(
                [signal, &before_kill]
                {
                    std::this_thread::sleep_for(milliseconds(50));
                    before_kill = Clock::now();
                    kill(getpid(), signal);
                }
            );
            const Clock::time_point begin = Clock::now();
            in.reader.wait(begin + LONG_WAIT);
            const Clock::time_point end = Clock::now();
            sender.join();
            const bool recorded = signal == SIGINT    ? platform::interrupt_requested()
                                  : signal == SIGTSTP ? platform::suspend_requested()
                                                      : true;
            clear_requests();
            // Ending before the signal was sent is as wrong as sleeping through it. The sender's
            // sleep can start before `begin` is read, so the bound is its own clock reading.
            if (!recorded || end < before_kill || end - begin >= LONG_WAIT / 2)
            {
                return step;
            }
            step++;
        }
        return 0;
    }

    // The handler runs on another thread while this one blocks the signal, before the wait
    // starts: the loop has already checked its requests and must not sleep through this one.
    int a_signal_before_the_wait_ends_it()
    {
        Feed in;
        sigset_t watched = {};
        if (!in.ok || !watched_set(watched) || pthread_sigmask(SIG_BLOCK, &watched, nullptr) != 0)
        {
            return 1;
        }
        int step = 10;
        for (const int signal : WAKING_SIGNALS)
        {
            std::thread raiser(
                [signal, &watched]
                {
                    if (pthread_sigmask(SIG_UNBLOCK, &watched, nullptr) == 0)
                    {
                        std::raise(signal);
                    }
                }
            );
            raiser.join();
            Clock::time_point begin = Clock::now();
            in.reader.wait(begin + LONG_WAIT);
            const Clock::duration first = Clock::now() - begin;
            // The wait consumed the wake, so the next one lasts until its deadline.
            begin = Clock::now();
            in.reader.wait(begin + milliseconds(30));
            const Clock::duration second = Clock::now() - begin;
            clear_requests();
            if (first >= LONG_WAIT / 2 || second < milliseconds(30))
            {
                return step;
            }
            step++;
        }
        return 0;
    }
} // namespace

TEST(input_reader, wait_ends_when_input_arrives)
{
    Feed in;
    ASSERT_TRUE(in.ok);
    Clock::time_point before_write;
    Clock::time_point written;
    std::thread writer(
        [&]
        {
            std::this_thread::sleep_for(milliseconds(100));
            before_write = Clock::now();
            if (in.push("q"))
            {
                written = Clock::now();
            }
        }
    );
    const Clock::time_point begin = Clock::now();
    in.reader.wait(begin + LONG_WAIT);
    const Clock::time_point end = Clock::now();
    writer.join();
    ASSERT_TRUE(written != Clock::time_point{});
    ASSERT_TRUE(end >= before_write);
    ASSERT_TRUE(end - begin < LONG_WAIT / 2);
    // The wait read nothing.
    expect_q(in);
}

TEST(input_reader, wait_returns_at_its_deadline_and_not_before)
{
    Feed in;
    ASSERT_TRUE(in.ok);
    const Clock::time_point deadline = Clock::now() + milliseconds(30);
    in.reader.wait(deadline);
    ASSERT_TRUE(Clock::now() >= deadline);
    ASSERT_EQ(next_type(in), Type::None);
}

TEST(input_reader, interrupt_suspend_and_resize_end_the_wait)
{
    ASSERT_EQ(with_loop_handlers(signals_end_the_wait), 0);
}

TEST(input_reader, a_signal_before_the_wait_ends_it_at_once)
{
    ASSERT_EQ(with_loop_handlers(a_signal_before_the_wait_ends_it), 0);
}

TEST(input_reader, a_lone_escape_caps_an_unbounded_wait_at_the_partial_timeout)
{
    Feed in;
    ASSERT_TRUE(in.ok);
    const Clock::time_point before = Clock::now();
    ASSERT_TRUE(in.push("\033"));
    ASSERT_EQ(next_type(in), Type::None);
    const Clock::time_point read_at = in.reader.pending().last_growth;
    ASSERT_TRUE(read_at >= before);
    const Clock::duration waited = unbounded_wait(in);
    ASSERT_TRUE(Clock::now() - read_at > milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS));
    ASSERT_TRUE(waited < std::chrono::seconds(1));
    const terminal::InputEvent ev = in.reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(ev.key.key, terminal::keys::ESC);
}

TEST(input_reader, a_stalled_skip_caps_an_unbounded_wait_at_its_rate_window)
{
    // Unbounded, the wait would hold the skip until the next key arrives and is swallowed by it.
    Feed in;
    ASSERT_TRUE(in.ok);
    ASSERT_TRUE(in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q')));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);
    in.reader.pending().meter.window = Clock::now() - milliseconds(terminal::detail::RATE_WINDOW_MS + 1);
    in.reader.pending().meter.credit = 0;
    ASSERT_TRUE(unbounded_wait(in) < std::chrono::seconds(1));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);
}
#else
namespace
{
    // The process console as standard input, made for the test when the process has none.
    struct ScopedConsoleInput
    {
        HANDLE saved = GetStdHandle(STD_INPUT_HANDLE);
        HANDLE input = INVALID_HANDLE_VALUE;
        bool allocated = false;

        ScopedConsoleInput()
        {
            input = open();
            if (input == INVALID_HANDLE_VALUE && AllocConsole() != 0)
            {
                allocated = true;
                input = open();
            }
            if (input != INVALID_HANDLE_VALUE && SetStdHandle(STD_INPUT_HANDLE, input) == 0)
            {
                CloseHandle(input);
                input = INVALID_HANDLE_VALUE;
            }
        }
        ~ScopedConsoleInput()
        {
            SetStdHandle(STD_INPUT_HANDLE, saved);
            if (input != INVALID_HANDLE_VALUE)
            {
                CloseHandle(input);
            }
            if (allocated)
            {
                FreeConsole();
            }
        }
        ScopedConsoleInput(const ScopedConsoleInput &) = delete;
        ScopedConsoleInput &operator=(const ScopedConsoleInput &) = delete;
        ScopedConsoleInput(ScopedConsoleInput &&) = delete;
        ScopedConsoleInput &operator=(ScopedConsoleInput &&) = delete;

        bool queue(const INPUT_RECORD &record) const
        {
            DWORD written = 0;
            return WriteConsoleInputW(input, &record, 1, &written) != 0 && written == 1;
        }

      private:
        static HANDLE open()
        {
            return CreateFileW(
                L"CONIN$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0,
                nullptr
            );
        }
    };
} // namespace

TEST(input_reader, windows_wait_ends_on_a_console_key_and_on_its_timeout)
{
    using Clock = std::chrono::steady_clock;
    using std::chrono::milliseconds;
    const ScopedConsoleInput console;
    if (console.input == INVALID_HANDLE_VALUE)
    {
        SKIP("no console");
    }
    ASSERT_TRUE(FlushConsoleInputBuffer(console.input) != 0);
    terminal::InputReader reader(0, false);

    // Wine under `script` turns the end of the suite's standard input into a NUL keystroke, key
    // records that _kbhit does not count, queued when the console is first read. They may end
    // one wait early; the next must run to its deadline.
    Clock::time_point begin = Clock::now();
    reader.wait(begin + milliseconds(50));
    if (Clock::now() < begin + milliseconds(50))
    {
        begin = Clock::now();
        reader.wait(begin + milliseconds(50));
    }
    ASSERT_TRUE(Clock::now() >= begin + milliseconds(50));

    // A focus record alone wakes the wait once and is dropped, so the next wait runs to its
    // deadline instead of returning at once forever.
    INPUT_RECORD focus = {};
    focus.EventType = FOCUS_EVENT;
    focus.Event.FocusEvent.bSetFocus = TRUE;
    ASSERT_TRUE(console.queue(focus));
    begin = Clock::now();
    reader.wait(begin + std::chrono::seconds(5));
    ASSERT_TRUE(Clock::now() - begin < std::chrono::seconds(1));
    begin = Clock::now();
    reader.wait(begin + milliseconds(50));
    ASSERT_TRUE(Clock::now() >= begin + milliseconds(50));

    // A press and its release, as a keyboard sends them.
    INPUT_RECORD key = {};
    key.EventType = KEY_EVENT;
    key.Event.KeyEvent.bKeyDown = TRUE;
    key.Event.KeyEvent.wRepeatCount = 1;
    key.Event.KeyEvent.wVirtualKeyCode = static_cast<WORD>('Q');
    key.Event.KeyEvent.uChar.UnicodeChar = L'q';
    ASSERT_TRUE(console.queue(key));
    key.Event.KeyEvent.bKeyDown = FALSE;
    ASSERT_TRUE(console.queue(key));
    begin = Clock::now();
    reader.wait(begin + std::chrono::seconds(5));
    ASSERT_TRUE(Clock::now() - begin < std::chrono::seconds(1));
    // The wait read nothing.
    const terminal::InputEvent ev = reader.poll();
    ASSERT_EQ(ev.type, terminal::InputEvent::Type::Key);
    ASSERT_EQ(ev.key.key, static_cast<uint32_t>('q'));
}
#endif
