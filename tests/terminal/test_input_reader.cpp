#include "tests/test.h"
#include "src/terminal/input.h"
#include "src/terminal/input_queue.h"
#include "src/terminal/input_reader.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>

// Leftover sequence bytes become live keybindings. The bytes go straight into the queue here;
// test_input_feed.cpp has the thread that reads them from a terminal.

namespace
{
    using Type = terminal::InputEvent::Type;

    // A reader and what it reads from, without the thread that fills it.
    struct Feed
    {
        terminal::InputQueue queue;
        terminal::InputReader reader;

        explicit Feed(bool pixel_mouse = false) : reader(queue, pixel_mouse) {}

        void push(const std::string &bytes) { queue.push(bytes, std::chrono::steady_clock::now()); }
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
    in.push("\033");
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
    in.push("\033");
    ASSERT_EQ(next_type(in), Type::None);
    in.push("x");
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
    in.push("\033[");
    ASSERT_EQ(next_type(in), Type::None);
    age_pending(in);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_EQ(in.reader.pending().len, 0);
    in.push("q");
    expect_q(in);
}

TEST(input_reader, two_escapes_drop_the_first_and_time_out_the_second)
{
    Feed in;
    in.push("\033\033");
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
        in.push("\033[<32;1234;567Mq");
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

TEST(input_reader, eof_gives_closed_after_the_buffered_events)
{
    Feed in;
    in.push("q\033[1");
    in.queue.close();
    const terminal::InputEvent ev = in.reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(next_type(in), Type::Closed);
    // Closed stays closed, so a caller that missed it still exits.
    ASSERT_EQ(next_type(in), Type::Closed);
}

TEST(input_reader, two_readers_keep_separate_state)
{
    Feed first;
    Feed second;
    first.push("\033[");
    ASSERT_EQ(next_type(first), Type::None);
    // With a shared buffer this would complete the first reader's CSI as an arrow.
    second.push("A");
    const terminal::InputEvent letter = second.reader.poll();
    ASSERT_EQ(letter.type, Type::Key);
    ASSERT_EQ(letter.key.key, static_cast<uint32_t>('a'));
    first.push("A");
    const terminal::InputEvent arrow = first.reader.poll();
    ASSERT_EQ(arrow.type, Type::Key);
    ASSERT_EQ(arrow.key.key, terminal::keys::UP);
}

TEST(input_reader, reassembles_a_sequence_split_across_calls)
{
    // Hold a fragmented sequence until it is complete.
    Feed in;
    in.push("\033");
    ASSERT_EQ(next_type(in), Type::None);
    in.push("[");
    ASSERT_EQ(next_type(in), Type::None);
    in.push("A");
    const terminal::InputEvent ev = in.reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(ev.key.key, terminal::keys::UP);
}

TEST(input_reader, reassembly_survives_a_frame_slower_than_the_timeout)
{
    // A slow poll must not make a growing partial stale.
    Feed in;
    in.push("\033");
    ASSERT_EQ(next_type(in), Type::None);
    age_pending(in);
    in.push("[A");
    const terminal::InputEvent ev = in.reader.poll();
    ASSERT_EQ(ev.type, Type::Key);
    ASSERT_EQ(ev.key.key, terminal::keys::UP);
    ASSERT_EQ(next_type(in), Type::None);
}

TEST(input_reader, over_length_sequence_is_consumed_to_its_terminator)
{
    // Skip over-length sequences through their family terminator.
    Feed in;
    const int n = terminal::detail::MAX_PENDING;
    in.push("\033]52;c;" + std::string(static_cast<size_t>(n) * 3, 'q'));
    for (int frame = 0; frame < 8; frame++)
    {
        ASSERT_EQ(next_type(in), Type::None);
    }

    in.push("\a");
    ASSERT_EQ(next_type(in), Type::None);
    in.push("q");
    expect_q(in);
}

TEST(input_reader, over_length_sequence_survives_any_delivery_pattern)
{
    // Chunking must not change over-length sequence handling.
    for (int chunk : { terminal::detail::MAX_PENDING, 400, 8 })
    {
        Feed in;
        in.push("\033]52;c;");
        const int chunks = (3 * terminal::detail::MAX_PENDING) / chunk;
        for (int i = 0; i < chunks; i++)
        {
            in.push(std::string(static_cast<size_t>(chunk), 'q'));
            ASSERT_EQ(next_type(in), Type::None);
        }
        ASSERT_TRUE(in.reader.pending().skipping);
        in.push("\a");
        ASSERT_EQ(next_type(in), Type::None);
        in.push("q");
        expect_q(in);
    }
}

TEST(input_reader, over_length_sequence_survives_gaps_between_chunks)
{
    // Skip mode must survive gaps between payload chunks.
    Feed in;
    in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q'));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    for (int chunk = 0; chunk < 6; chunk++)
    {
        in.reader.pending().last_growth =
            std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
        // Isolate the inter-chunk timeout from the rate floor.
        in.reader.pending().meter.window = std::chrono::steady_clock::now();
        ASSERT_EQ(next_type(in), Type::None);
        in.push(std::string(400, 'q'));
        ASSERT_EQ(next_type(in), Type::None);
    }

    in.push("\a");
    ASSERT_EQ(next_type(in), Type::None);
    in.push("q");
    expect_q(in);
}

TEST(input_reader, a_stalled_long_partial_becomes_a_skip_not_a_dispatch)
{
    // Promote a payload-sized stale partial to skip mode.
    Feed in;
    in.push("\033]52;c;" + std::string(400, 'q'));
    ASSERT_EQ(next_type(in), Type::None);
    in.reader.pending().last_growth =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    in.push("\a");
    ASSERT_EQ(next_type(in), Type::None);
    in.push("q");
    expect_q(in);
}

TEST(input_reader, a_sequence_arriving_inside_a_skip_does_not_end_it)
{
    // An ESC sequence inside a string reply is payload, not a skip terminator.
    Feed in;
    const int n = terminal::detail::MAX_PENDING;
    in.push("\033]52;c;" + std::string(static_cast<size_t>(n) * 2, 'A'));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    in.push("\033[<32;40;12M" + std::string("AAqAA"));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    in.push("\a");
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    in.push("q");
    expect_q(in);
}

TEST(input_reader, a_sequence_arriving_inside_a_skipped_csi_parses_whole)
{
    // ESC ends a skipped CSI and starts the next sequence.
    Feed in;
    const int n = terminal::detail::MAX_PENDING;
    in.push("\033[" + std::string(static_cast<size_t>(n) * 2, '1'));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    // The following X10 payload contains a live 'q' binding.
    in.push(std::string("\033[M\x20\x71\x21", 6));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    in.push("q");
    expect_q(in);
}

TEST(input_reader, a_skipped_csi_still_ends_at_its_own_final_byte)
{
    Feed in;
    const int n = terminal::detail::MAX_PENDING;
    in.push("\033[" + std::string(static_cast<size_t>(n) * 2, '1'));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    in.push("~");
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);
}

TEST(input_reader, a_terminator_split_across_the_buffer_boundary_still_ends_the_skip)
{
    // Preserve a trailing ESC that may begin an ST terminator.
    Feed in;
    const auto n = static_cast<size_t>(terminal::detail::MAX_PENDING);
    in.push("\033]52;c;" + std::string(n - 8, 'A') + "\033");
    ASSERT_EQ(next_type(in), Type::None);
    in.push("\\");
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    in.push("q");
    expect_q(in);
}

TEST(input_reader, an_over_long_csi_does_not_resume_as_a_plain_arrow)
{
    // A skipped CSI final must not decode as an arrow.
    Feed in;
    const auto n = static_cast<size_t>(terminal::detail::MAX_PENDING);
    in.push("\033[" + std::string(n - 2, '0'));
    ASSERT_EQ(next_type(in), Type::None);
    in.push("A");
    ASSERT_EQ(next_type(in), Type::None);

    in.push("q");
    expect_q(in);
}

TEST(input_reader, a_backlog_of_unbound_sequences_clears_at_the_rate_it_arrived)
{
    // Drain unbound backlogs in one pass. The backlog spans several reads yet fits a 16 KiB pipe,
    // FreeBSD's size.
    Feed in;
    std::string backlog;
    while (backlog.size() < static_cast<size_t>(4) * terminal::detail::MAX_PENDING)
    {
        backlog += "\033[200~"; // bracketed paste start, consumed and dropped
    }
    in.push(backlog);
    in.push("q");
    expect_q(in);
}

TEST(input_reader, a_skipped_sequence_never_reports_an_event)
{
    // Never decode a tail after skip mode drops the sequence middle.
    Feed in;
    in.push("\033[<0;" + std::string(70, '9')); // past MAX_KEY_SEQUENCE, then stalls
    ASSERT_EQ(next_type(in), Type::None);
    // The few bytes here are below the rate floor, which would end the skip once a window closed.
    in.reader.pending().meter.window = std::chrono::steady_clock::now() + std::chrono::hours(1);
    in.reader.pending().last_growth =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::PARTIAL_TIMEOUT_MS + 1);
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    // This tail is a valid mouse report by itself.
    in.push("32;40;12M");
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    in.push("q");
    expect_q(in);
}

TEST(input_reader, the_rate_floor_charges_for_every_window_that_elapsed)
{
    // Charge every elapsed window so the rate floor is frame-rate independent.
    Feed in;
    in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'x'));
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
    in.push("\033]52;c;");
    for (int i = 0; i < 8; i++)
    {
        in.push(std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q'));
        ASSERT_EQ(next_type(in), Type::None);
        ASSERT_TRUE(in.reader.pending().meter.credit <= terminal::detail::RATE_MAX_CREDIT);
        ASSERT_TRUE(in.reader.pending().meter.credit >= 0);
    }
}

TEST(input_reader, end_input_pass_releases_the_read_budget)
{
    // Callers that stop before Type::None must release the per-pass budget.
    Feed in;
    in.reader.pending().refills = terminal::detail::MAX_REFILLS_PER_PASS;
    in.reader.end_input_pass();
    ASSERT_EQ(in.reader.pending().refills, 0);

    in.push("q");
    expect_q(in);
}

TEST(input_reader, a_spent_read_budget_does_not_abandon_a_live_partial)
{
    // A spent read budget is not evidence that a partial sequence is stale. Not a lone ESC,
    // which a stale check turns into the Esc key.
    Feed in;
    in.push("\033[1");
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
    in.push("\033]52;c;" + std::string(400, 'q')); // below MAX_PENDING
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

    in.push("\a");
    ASSERT_EQ(next_type(in), Type::None);
    in.push("q");
    expect_q(in);
}

TEST(input_reader, the_rate_floor_measures_a_rate_not_presence_in_each_window)
{
    // Carry burst credit so the floor measures average rate.
    Feed in;
    in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q'));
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

    in.push("\a");
    ASSERT_EQ(next_type(in), Type::None);
    in.push("q");
    expect_q(in);
}

TEST(input_reader, an_unterminated_sequence_is_given_up_on_when_it_stops_arriving)
{
    // The rate floor must end an unterminated skip.
    Feed in;
    in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q'));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);

    // Age an empty window without sleeping.
    in.reader.pending().meter.window =
        std::chrono::steady_clock::now() - std::chrono::milliseconds(terminal::detail::RATE_WINDOW_MS + 1);
    in.reader.pending().meter.credit = 0;
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    in.push("q");
    expect_q(in);
}

TEST(input_reader, a_skip_advances_at_the_rate_bytes_arrive_not_one_buffer_per_call)
{
    // Consume multiple bufferfuls per drain pass.
    Feed in;
    const auto n = static_cast<size_t>(terminal::detail::MAX_PENDING);
    in.push("\033]52;c;" + std::string(n * 8, 'q') + "\a");
    // One call consumes all eight buffers and the terminator.
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);

    in.push("q");
    expect_q(in);
}

TEST(input_reader, never_blocks_on_an_incomplete_sequence)
{
    // Many calls, so that a wait of a few milliseconds in each exceeds the limit and the
    // machine's own delays do not.
    constexpr int CALLS = 1000;
    Feed in;
    in.push("\033");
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
                    in.push("x");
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
} // namespace

TEST(input_reader, wait_returns_at_its_deadline_and_not_before)
{
    Feed in;
    const Clock::time_point deadline = Clock::now() + milliseconds(30);
    in.reader.wait(deadline);
    ASSERT_TRUE(Clock::now() >= deadline);
    ASSERT_EQ(next_type(in), Type::None);
}

TEST(input_reader, a_lone_escape_caps_an_unbounded_wait_at_the_partial_timeout)
{
    Feed in;
    const Clock::time_point before = Clock::now();
    in.push("\033");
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
    in.push("\033]52;c;" + std::string(static_cast<size_t>(terminal::detail::MAX_PENDING), 'q'));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(in.reader.pending().skipping);
    in.reader.pending().meter.window = Clock::now() - milliseconds(terminal::detail::RATE_WINDOW_MS + 1);
    in.reader.pending().meter.credit = 0;
    ASSERT_TRUE(unbounded_wait(in) < std::chrono::seconds(1));
    ASSERT_EQ(next_type(in), Type::None);
    ASSERT_TRUE(!in.reader.pending().skipping);
}

// The loop can be busy with a frame when they come, and times how long the terminal took.
TEST(input_reader, events_carry_the_time_their_last_byte_came)
{
    Feed in;
    const Clock::time_point first = Clock::now() - std::chrono::seconds(3);
    const Clock::time_point second = first + milliseconds(7);
    const Clock::time_point third = second + milliseconds(11);
    in.queue.push("\033[0n\033[", first);
    in.queue.push("?62;4cx", second);
    in.queue.push("\033", third);
    const terminal::InputEvent status = in.reader.poll();
    ASSERT_EQ(status.type, Type::Status);
    ASSERT_TRUE(status.at == first);
    const terminal::InputEvent attributes = in.reader.poll();
    ASSERT_EQ(attributes.type, Type::DeviceAttributes);
    ASSERT_TRUE(attributes.at == second);
    ASSERT_TRUE(in.reader.poll().at == second);
    ASSERT_EQ(next_type(in), Type::None);
    const terminal::InputEvent escape = in.reader.poll();
    ASSERT_EQ(escape.key.key, terminal::keys::ESC);
    ASSERT_TRUE(escape.at == third);
}

// More comes from the queue at once than fits behind a long partial sequence.
TEST(input_reader, a_chunk_larger_than_the_buffer_is_read_in_parts)
{
    Feed in;
    std::string bytes(static_cast<size_t>(terminal::detail::MAX_PENDING) * 3, 'a');
    bytes += "\033[A";
    in.push(bytes);
    for (int i = 0; i < 3 * terminal::detail::MAX_PENDING; i++)
    {
        ASSERT_EQ(in.reader.poll().key.key, static_cast<uint32_t>('a'));
    }
    ASSERT_EQ(in.reader.poll().key.key, terminal::keys::UP);
    ASSERT_EQ(next_type(in), Type::None);
}
