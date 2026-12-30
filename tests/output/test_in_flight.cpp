#include "src/output/adapt/in_flight.h"

#include "src/output/adapt/frame_sender.h"
#include "src/output/kitty/kitty_presenter.h"
#include "src/output/presenter.h"
#include "src/terminal/cells.h"
#include "tests/test.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <optional>
#include <string>

namespace
{
    using output::Answer;
    using output::FrameSender;
    using output::InFlight;
    using output::Question;
    using Clock = InFlight::Clock;
    using Seconds = InFlight::Seconds;
    using std::chrono::milliseconds;

    constexpr Clock::time_point NEVER_WAITS = Clock::time_point::min();

    Clock::duration ticks(double seconds)
    {
        return std::chrono::duration_cast<Clock::duration>(Seconds(seconds));
    }

    // A computer and a terminal that both need time for a frame.
    struct Setup
    {
        const char *name = "";
        // Seconds a frame, and nanoseconds a sample or pixel.
        double draw = 0.0;
        double draw_each = 0.0;
        double terminal = 0.0;
        double terminal_each = 0.0;
        double reports = 500.0; // of the mouse, a second
        uint32_t cols = 240;    // of 8 x 16 pixels, 67 rows
        uint32_t rows = 67;
        uint32_t factor = 1;
        FrameSender::Options options{ .question = Question::Status, .local = true };
    };

    struct Outcome
    {
        double fps = 0.0;
        double size = 0.0;     // of the side, on average
        double complete = 0.0; // the share of frames with every pixel and sample
        double delay = 0.0;    // from a report to the frame's end in the terminal, on average, in seconds
    };

    // A drag of 20 seconds, of which the last half counts.
    Outcome drag(const Setup &setup)
    {
        const std::unique_ptr<output::Presenter> presenter = output::make_kitty_presenter(nullptr);
        const Clock::time_point begin = Clock::time_point{} + std::chrono::hours(1);
        FrameSender sender(*presenter, setup.options, begin);
        sender.set_top(120.0);
        const FrameSender::Picture picture{ .area = { 0, 0, setup.cols, setup.rows },
                                            .cell = { 8, 16 },
                                            .supersample = setup.factor };
        const output::PixelSize full = presenter->render_size(picture.area, picture.cell);
        const double pixels = static_cast<double>(full.width) * full.height;
        std::deque<Clock::time_point> answers;
        // Passes time until `ready` allows to go on, which an answer can make earlier.
        const auto wait = [&](Clock::time_point from, const auto &ready)
        {
            for (;;)
            {
                while (!answers.empty() && answers.front() <= from)
                {
                    sender.answered(Answer::Status, answers.front());
                    answers.pop_front();
                }
                const Clock::time_point until = ready();
                if (until <= from)
                {
                    return from;
                }
                from = answers.empty() ? until : std::min(until, answers.front());
            }
        };
        Clock::time_point now = begin;
        Clock::time_point free = begin; // the terminal, from then on
        Outcome outcome;
        int frames = 0;
        while (now - begin < std::chrono::seconds(20))
        {
            const double report = std::ceil((Seconds(now - begin).count() * setup.reports) - 1e-6) / setup.reports;
            const Clock::time_point moved = std::max(now, begin + ticks(report));
            const Clock::time_point start = wait(moved, [&] { return sender.next_frame(); });
            const FrameSender::Render render = sender.next_motion(start, picture);
            const double drawn = static_cast<double>(render.size.width) * render.size.height;
            const double samples = drawn * render.supersample * render.supersample;
            const Seconds work(setup.draw + (samples * setup.draw_each * 1e-9));
            const Clock::time_point sent = wait(start + ticks(work.count()), [&] { return sender.send_at(); });
            sender.sent_moving(start, sent, 100, work);
            free = std::max(free, sent) + ticks(setup.terminal + (drawn * setup.terminal_each * 1e-9));
            answers.push_back(free);
            now = sent;
            if (now - begin > std::chrono::seconds(10))
            {
                frames++;
                outcome.size += static_cast<double>(render.size.width) / full.width;
                outcome.complete += drawn == pixels && render.supersample == setup.factor ? 1 : 0;
                outcome.delay += Seconds(free - start).count();
            }
        }
        outcome.fps = frames / 10.0;
        outcome.size /= frames;
        outcome.complete /= frames;
        outcome.delay /= frames;
        if (std::getenv("RASTERMINAL_SPEED_TABLE") != nullptr) // NOLINT(concurrency-mt-unsafe)
        {
            std::printf(
                "%-28s %5.1f fps  size %3.0f%%  complete %3.0f%%  delay %3.0f ms\n", setup.name, outcome.fps,
                100 * outcome.size, 100 * outcome.complete, 1e3 * outcome.delay
            );
        }
        return outcome;
    }
} // namespace

TEST(in_flight, a_finished_frame_waits_for_the_last_answer)
{
    InFlight flight;
    Clock::time_point now{ std::chrono::hours(1) };
    ASSERT_TRUE(flight.send_at() == NEVER_WAITS);
    ASSERT_TRUE(flight.draw_at() == NEVER_WAITS);
    flight.drew(milliseconds(4));
    flight.sent(now);
    ASSERT_TRUE(flight.waiting());
    // Nothing is known of the terminal yet, so drawing goes on at once.
    ASSERT_TRUE(flight.draw_at() <= now);
    ASSERT_TRUE(flight.send_at() == now + milliseconds(250));
    flight.answered(now + milliseconds(10));
    ASSERT_FALSE(flight.waiting());
    ASSERT_TRUE(flight.send_at() == NEVER_WAITS);
    ASSERT_NEAR(flight.cost().value_or(Seconds(0)).count(), 0.010, 1e-9);
}

TEST(in_flight, drawing_starts_so_that_it_ends_with_the_answer)
{
    InFlight flight;
    Clock::time_point now{ std::chrono::hours(1) };
    for (int i = 0; i < 40; i++)
    {
        flight.drew(milliseconds(4));
        flight.sent(now);
        flight.answered(now + milliseconds(12));
        now += milliseconds(16);
    }
    flight.sent(now);
    ASSERT_NEAR(Seconds(flight.draw_at() - now).count(), 0.008, 1e-4);
}

TEST(in_flight, a_slow_side_makes_them_take_turns)
{
    for (const bool slow_terminal : { false, true })
    {
        InFlight flight;
        Clock::time_point now{ std::chrono::hours(1) };
        const auto play = [&](milliseconds draw, milliseconds answer)
        {
            for (int i = 0; i < 40; i++)
            {
                flight.drew(draw);
                flight.sent(now);
                flight.answered(now + answer);
                now += draw + answer;
            }
            flight.sent(now);
            const bool turns = flight.draw_at() == flight.send_at();
            flight.answered(now + answer);
            return turns;
        };
        ASSERT_FALSE(play(milliseconds(10), milliseconds(10)));
        ASSERT_TRUE(slow_terminal ? play(milliseconds(5), milliseconds(30)) : play(milliseconds(30), milliseconds(5)));
        ASSERT_NEAR(flight.cost().value_or(Seconds(0)).count(), 0.035, 1e-9);
        // The way back needs both well inside a period.
        ASSERT_TRUE(play(milliseconds(10), milliseconds(10)));
        ASSERT_FALSE(play(milliseconds(5), milliseconds(5)));
    }
}

TEST(in_flight, missing_answers_are_given_up)
{
    InFlight flight;
    Clock::time_point now{ std::chrono::hours(1) };
    flight.sent(now);
    ASSERT_TRUE(flight.send_at() == now + milliseconds(250));
    now = flight.send_at();
    flight.sent(now);
    ASSERT_TRUE(flight.send_at() == now + milliseconds(500));
    now = flight.send_at();
    flight.sent(now);
    ASSERT_TRUE(flight.send_at() == now + milliseconds(1000));
    now = flight.send_at();
    flight.sent(now);
    // The terminal may never answer: nothing waits any more, but one answer is enough to begin again.
    ASSERT_TRUE(flight.send_at() == NEVER_WAITS);
    ASSERT_TRUE(flight.waiting());
    flight.answered(now + milliseconds(5));
    flight.sent(now + milliseconds(10));
    ASSERT_TRUE(flight.send_at() > now);

    flight.forget();
    ASSERT_FALSE(flight.waiting());
    // One that comes after all belongs to no question.
    flight.answered(now + milliseconds(900));
    ASSERT_TRUE(flight.send_at() == NEVER_WAITS);
}

// Nanoseconds a pixel are measured ones: kitty and Ghostty at 4K, a PC of 2015, one core.
TEST(in_flight, a_slow_computer_gets_smaller_frames)
{
    const Outcome both =
        drag({ .name = "both slow", .draw = 0.004, .draw_each = 25, .terminal = 0.004, .terminal_each = 25 });
    ASSERT_TRUE(both.fps >= 40);
    ASSERT_TRUE(both.size >= 0.3);
    const Outcome terminal =
        drag({ .name = "slow terminal", .draw = 0.003, .draw_each = 5, .terminal = 0.003, .terminal_each = 20 });
    ASSERT_TRUE(terminal.fps >= 40);
    ASSERT_TRUE(terminal.size >= 0.5);
    const Outcome renderer =
        drag({ .name = "slow renderer", .draw = 0.003, .draw_each = 60, .terminal = 0.002, .terminal_each = 3 });
    ASSERT_TRUE(renderer.fps >= 40);
    ASSERT_TRUE(renderer.size >= 0.3);
}

TEST(in_flight, a_fast_computer_keeps_every_sample)
{
    const Setup fast{
        .name = "fast", .draw = 0.002, .draw_each = 0.3, .terminal = 0.002, .terminal_each = 1, .factor = 3
    };
    const Outcome outcome = drag(fast);
    ASSERT_TRUE(outcome.complete == 1.0);
    ASSERT_TRUE(outcome.fps >= 60);
    Setup large{
        .name = "4K", .draw = 0.002, .draw_each = 0.4, .terminal = 0.003, .terminal_each = 1.4, .cols = 480, .rows = 134
    };
    ASSERT_TRUE(drag(large).complete == 1.0);
}

// The time between frames is the hand's then, not the computer's.
TEST(in_flight, a_slow_hand_is_no_slow_computer)
{
    // In less than a period and in more, but before the next report.
    for (const double terminal_each : { 1.4, 2.0 })
    {
        for (const double reports : { 10.0, 20.0 })
        {
            const Setup setup{ .name = "slow hand",
                               .draw = 0.002,
                               .draw_each = 0.4,
                               .terminal = 0.003,
                               .terminal_each = terminal_each,
                               .reports = reports,
                               .cols = 480,
                               .rows = 134,
                               .factor = 2 };
            const Outcome outcome = drag(setup);
            ASSERT_TRUE(outcome.complete == 1.0);
            ASSERT_NEAR(outcome.fps, reports, 0.5);
        }
    }
}

TEST(in_flight, a_target_sets_the_rate)
{
    Setup setup{ .name = "target 30, slow", .draw = 0.004, .draw_each = 25, .terminal = 0.004, .terminal_each = 25 };
    setup.options.target_fps = 30;
    const Outcome slow = drag(setup);
    ASSERT_TRUE(slow.fps >= 25 && slow.fps <= 31);
    setup = { .name = "target 24, fast", .draw = 0.002, .draw_each = 0.3, .terminal = 0.002, .terminal_each = 1 };
    setup.options.target_fps = 24;
    const Outcome fast = drag(setup);
    ASSERT_NEAR(fast.fps, 24.0, 0.5);
    ASSERT_TRUE(fast.complete == 1.0);
    // The quality the user asked for stays, whatever the rate.
    setup = { .name = "quality 100, slow", .draw = 0.004, .draw_each = 25, .terminal = 0.004, .terminal_each = 25 };
    setup.options.worst = 100;
    ASSERT_TRUE(drag(setup).size == 1.0);
}
