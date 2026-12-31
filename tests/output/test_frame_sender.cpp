#include "src/output/adapt/frame_sender.h"

#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"
#include "tests/test.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>

namespace
{
    using output::Answer;
    using output::FrameSender;
    using output::Question;
    using Clock = FrameSender::Clock;
    using std::chrono::milliseconds;

    // Encodes a picture as its kind and one letter per 1000 pixels, in parts of ten letters. Every call
    // leaves its mark in the bytes.
    class Letters final : public output::Presenter
    {
      public:
        [[nodiscard]] output::PixelSize
        render_size(terminal::CellRect /*area*/, terminal::CellMetrics /*cell*/) const override
        {
            return { 1000, tall ? 2000U : 1000U };
        }
        // A tall picture has a shorter list, where the same place means another look.
        [[nodiscard]] std::span<const output::Rung> rungs(output::PixelSize whole) const override
        {
            return whole.height > 1000 ? std::span<const output::Rung>(TALL_RUNGS)
                   : palettes          ? std::span<const output::Rung>(PALETTE_RUNGS)
                                       : RUNGS;
        }
        [[nodiscard]] output::PixelSize
        motion_size(int rung, terminal::CellRect /*area*/, terminal::CellMetrics /*cell*/) const override
        {
            const double look = rungs(render_size({}, {}))[static_cast<size_t>(rung)].look;
            const auto side = static_cast<uint32_t>(look * 1000);
            return { side, tall ? 2 * side : side };
        }
        void set_rung(int rung, bool resting) override
        {
            m_kind = (resting ? "rest" : "move") + std::to_string(rung) + ":";
            all_colors = false;
        }
        void set_colors(output::Colors colors) override
        {
            m_kind += colors == output::Colors::Few ? "few:" : colors == output::Colors::Close ? "close:" : "";
            all_colors = colors != output::Colors::Few;
        }
        [[nodiscard]] size_t cut(std::string &picture, size_t from) const override
        {
            return std::min(picture.size(), (from + cut_every - 1) / cut_every * cut_every);
        }
        void append_part(std::string &out, std::string_view part, bool last) override
        {
            out += "<";
            out += part;
            out += last ? "]" : ">";
        }
        void abandon(std::string &out) override { out += "!"; }
        void encode(
            const render::Image &image, terminal::CellRect /*area*/, terminal::CellMetrics /*cell*/, std::string &out
        ) override
        {
            const size_t share = palettes && !all_colors && image.width < 1000 ? 4 : 1;
            const std::string text(size_t{ image.width } * image.height / 1000 * scale / share, 'x');
            out += m_kind + text;
            m_stats = { .bytes = text.size(), .extra_load = text.size() * extra_load };
        }
        void forget(bool /*cut*/) override {}
        void withdraw(std::string & /*out*/) override {}
        [[nodiscard]] std::string_view emergency_removal() const override { return {}; }
        bool set_pixel_limit(output::PixelSize /*limit*/) override { return false; }
        [[nodiscard]] output::Traits traits() const override
        {
            return { .first_rung = 1,
                     .few_colors = few_colors,
                     .exact_cost = exact_cost,
                     .close_colors = close_colors,
                     .moving_is_exact = moving_is_exact,
                     .keeps_memory = keeps_memory };
        }
        void release_memory() override { released++; }
        [[nodiscard]] output::PixelSize pixels_per_cell(terminal::CellMetrics /*cell*/) const override
        {
            return { 1, 1 };
        }
        [[nodiscard]] const output::EncodeStats &stats() const override { return m_stats; }

        size_t scale = 1;
        size_t extra_load = 0; // for each byte
        double few_colors = 0.0;
        double exact_cost = 1.0;
        bool close_colors = false;
        size_t cut_every = 10;
        bool moving_is_exact = true;
        bool tall = false;
        bool palettes = false;   // moving frames below the best rung have few colors
        bool all_colors = false; // in the last picture, against its rung
        bool keeps_memory = false;
        int released = 0;

      private:
        static constexpr output::Rung RUNGS[] = { { .cost = 0.01, .look = 0.1, .pixels = 0.01 },
                                                  { .cost = 0.04, .look = 0.2, .pixels = 0.04 },
                                                  { .cost = 0.25, .look = 0.5, .pixels = 0.25 },
                                                  { .cost = 1.0, .look = 1.0, .pixels = 1.0 } };
        static constexpr output::Rung PALETTE_RUNGS[] = {
            { .cost = 0.01, .look = 0.2, .pixels = 0.04, .all_colors = 0.04 },
            { .cost = 0.0625, .look = 0.5, .pixels = 0.25, .all_colors = 0.25 },
            { .cost = 1.0, .look = 1.0, .pixels = 1.0 },
        };
        static constexpr output::Rung TALL_RUNGS[] = { { .cost = 0.04, .look = 0.2, .pixels = 0.04 },
                                                       { .cost = 0.25, .look = 0.5, .pixels = 0.25 },
                                                       { .cost = 1.0, .look = 1.0, .pixels = 1.0 } };
        std::string m_kind;
        output::EncodeStats m_stats;
    };

    // The caller's side: draws nothing, writes into a string and lets the clock stand still.
    struct Caller
    {
        explicit Caller(const FrameSender::Options &options) : sender(letters, options, now) {}

        [[nodiscard]] render::Image image() const
        {
            return { .width = render.size.width, .height = render.size.height };
        }

        [[nodiscard]] FrameSender::Seconds work() const
        {
            const double pixels = static_cast<double>(render.size.width) * render.size.height;
            return FrameSender::Seconds(pixels * render.supersample * render.supersample * per_sample);
        }

        std::string move()
        {
            render = sender.next_motion(now, picture);
            std::string out(sender.ask(now));
            sender.encode_moving(image(), picture, out);
            sender.sent_moving(now, now, out.size(), work());
            out += sender.behind();
            return out;
        }

        // What goes out while nothing moves; empty when nothing is due.
        std::string rest()
        {
            const std::optional<Clock::time_point> due = sender.rest_deadline();
            if (!due || now < *due)
            {
                return {};
            }
            if (const auto step = sender.next_rest(now, picture))
            {
                render = *step;
                sender.encode_resting(image(), picture, work());
            }
            const FrameSender::Write part = sender.next_part(now);
            return std::string(part.update) + "|" + std::string(part.after);
        }

        // The answers to the question before a frame, at once, and to the one behind it.
        void answer(milliseconds took)
        {
            sender.answered(Answer::Status, now + milliseconds(1));
            now += took;
            sender.answered(Answer::Status, now);
        }

        Letters letters;
        double per_sample = 1e-10;
        Clock::time_point now{ std::chrono::hours(1) };
        FrameSender sender;
        FrameSender::Picture picture{ .area = {}, .cell = {}, .supersample = 2 };
        FrameSender::Render render;
    };

    size_t count(const std::string &text, std::string_view what)
    {
        size_t found = 0;
        for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1))
        {
            found++;
        }
        return found;
    }

    constexpr FrameSender::Options ASKS{ .question = Question::Status };
    constexpr FrameSender::Options SMALL{ .question = Question::Status, .starts_small = true };

    // Sends resting pictures over a link of so many bytes a millisecond until nothing more is due, and
    // calls `sent` with everything that goes out.
    void rest_over_link(Caller &caller, size_t bytes_per_ms, const std::function<void(const std::string &out)> &sent)
    {
        Clock::time_point link_free = caller.now;
        std::deque<Clock::time_point> answers;
        for (int i = 0; i < 6000 && caller.sender.rest_deadline(); i++)
        {
            const std::string out = caller.rest();
            if (out.size() > 1)
            {
                sent(out);
                link_free = std::max(link_free, caller.now) + milliseconds(out.size() / bytes_per_ms);
                answers.push_back(link_free);
            }
            caller.now += milliseconds(5);
            while (!answers.empty() && answers.front() <= caller.now)
            {
                caller.sender.answered(Answer::Status, answers.front());
                caller.sender.answered(Answer::DeviceAttributes, answers.front());
                answers.pop_front();
            }
        }
    }

    // Returns the kinds of the resting pictures in the order in which they went out.
    std::string resting_kinds(Caller &caller, size_t bytes_per_ms)
    {
        std::string kinds;
        rest_over_link(
            caller, bytes_per_ms,
            [&](const std::string &out)
            {
                if (const size_t at = out.find("rest"); at != std::string::npos)
                {
                    kinds += out.substr(at + 4, out.find('x', at) - at - 4);
                }
            }
        );
        return kinds;
    }
} // namespace

TEST(frame_sender, without_answers_every_frame_is_the_best)
{
    Caller caller({});
    for (int i = 0; i < 5; i++)
    {
        ASSERT_TRUE(caller.sender.next_frame() <= caller.now);
        const std::string out = caller.move();
        ASSERT_TRUE(out.starts_with("move3:x"));
        ASSERT_EQ(caller.render.size.width, 1000u);
        ASSERT_EQ(caller.render.supersample, 2u);
        ASSERT_EQ(count(out, "\033"), 0u);
        ASSERT_FALSE(caller.sender.waiting());
        ASSERT_FALSE(caller.sender.rest_deadline().has_value());
        caller.now += milliseconds(10);
    }
    ASSERT_FALSE(caller.sender.quality().has_value());
}

// A target holds without answers too. The grid keeps a late frame from delaying the ones after it.
TEST(frame_sender, a_target_paces_frames_without_answers)
{
    Caller caller({ .target_fps = 20 });
    ASSERT_TRUE(caller.sender.next_frame() <= caller.now);
    const Clock::time_point begin = caller.now;
    (void)caller.move();
    ASSERT_TRUE(caller.sender.next_frame() == begin + milliseconds(50));
    caller.now = begin + milliseconds(60);
    (void)caller.move();
    ASSERT_TRUE(caller.sender.next_frame() == begin + milliseconds(100));
    caller.now = begin + milliseconds(500);
    (void)caller.move();
    ASSERT_TRUE(caller.sender.next_frame() == begin + milliseconds(550));
}

// Where no speed control sets the rate, the user's limit does.
TEST(frame_sender, a_limit_holds_without_a_link)
{
    for (const FrameSender::Options &options :
         { FrameSender::Options{ .max_fps = 5 },
           FrameSender::Options{ .question = Question::Status, .local = true, .max_fps = 5 } })
    {
        Caller caller(options);
        const Clock::time_point begin = caller.now;
        (void)caller.move();
        caller.answer(milliseconds(5));
        ASSERT_TRUE(caller.sender.next_frame() == begin + milliseconds(200));
    }
}

// A resize draws at once, however many come.
TEST(frame_sender, frames_that_could_not_wait_do_not_hold_up_the_next)
{
    for (const Question question : { Question::None, Question::Status })
    {
        Caller caller({ .question = question, .target_fps = 10.0 });
        for (int i = 0; i < 90; i++)
        {
            (void)caller.move();
            caller.answer(milliseconds(5));
            caller.sender.answered(Answer::DeviceAttributes, caller.now);
            caller.sender.answered(Answer::SecondaryDeviceAttributes, caller.now);
            caller.now += milliseconds(28);
        }
        ASSERT_TRUE(caller.sender.next_frame() < caller.now + milliseconds(250));
    }
}

TEST(frame_sender, a_question_goes_before_and_behind_a_frame)
{
    Caller caller(ASKS);
    const std::string out = caller.move();
    ASSERT_TRUE(out.starts_with("\033[5nmove3:"));
    ASSERT_TRUE(out.ends_with("x\033[5n"));
    ASSERT_TRUE(caller.sender.waiting());
    ASSERT_TRUE(caller.sender.next_frame() > caller.now);
    caller.answer(milliseconds(5));
    ASSERT_FALSE(caller.sender.waiting());

    Caller other({ .question = Question::DeviceAttributes });
    const std::string asked = other.move();
    ASSERT_TRUE(asked.starts_with("\033[cmove3:"));
    ASSERT_TRUE(asked.ends_with("x\033[c"));
    other.sender.answered(Answer::Status, other.now);
    ASSERT_TRUE(other.sender.waiting());
    other.sender.answered(Answer::DeviceAttributes, other.now);
    other.sender.answered(Answer::DeviceAttributes, other.now);
    ASSERT_FALSE(other.sender.waiting());
}

TEST(frame_sender, the_carrier_goes_in_front_of_every_question)
{
    FrameSender::Options options = SMALL;
    options.carrier = "+";
    Caller caller(options);
    caller.letters.scale = 1000;
    std::string all = caller.move();
    caller.answer(milliseconds(400));
    for (int i = 0; i < 2000; i++)
    {
        const std::string out = caller.rest();
        all += out;
        caller.now += milliseconds(20);
        if (out.size() > 1)
        {
            caller.sender.answered(Answer::Status, caller.now);
        }
    }
    const size_t fences = count(all, "\033[c") + count(all, "\033[>c");
    ASSERT_TRUE(fences > 0);
    ASSERT_EQ(count(all, "\033["), count(all, "+\033["));
    ASSERT_TRUE(count(all, "\033[5n") > 2);
}

TEST(frame_sender, a_small_first_picture_sharpens_at_once)
{
    Caller caller(SMALL);
    ASSERT_TRUE(caller.move().starts_with("\033[5nmove1:"));
    ASSERT_EQ(caller.sender.quality().value_or(0), 20);
    // Not before the speed is known, and without the wait for the end of a movement.
    ASSERT_TRUE(caller.rest().empty());
    caller.answer(milliseconds(5));
    const std::string out = caller.rest();
    ASSERT_TRUE(out.starts_with("<rest3:x"));
    ASSERT_TRUE(out.find("]|\033[5n\033[c") != std::string::npos);
    ASSERT_EQ(caller.render.size.width, 1000u);
    ASSERT_EQ(caller.render.supersample, 2u);
    ASSERT_FALSE(caller.sender.rest_deadline().has_value());
}

TEST(frame_sender, a_picture_that_was_exact_while_moving_needs_no_other)
{
    Caller caller(ASKS);
    (void)caller.move();
    caller.answer(milliseconds(5));
    ASSERT_FALSE(caller.sender.rest_deadline().has_value());
}

TEST(frame_sender, a_full_size_frame_that_was_not_exact_gets_one_exact_picture)
{
    Caller caller(ASKS);
    caller.letters.moving_is_exact = false;
    (void)caller.move();
    ASSERT_EQ(caller.render.size.width, 1000u);
    ASSERT_FALSE(caller.sender.quality().has_value());
    caller.answer(milliseconds(5));
    caller.now += milliseconds(140);
    ASSERT_TRUE(caller.rest().empty());
    caller.now += milliseconds(10);
    ASSERT_TRUE(caller.rest().starts_with("<rest3:x"));
    ASSERT_EQ(caller.render.supersample, 2u);
    ASSERT_FALSE(caller.sender.rest_deadline().has_value());
}

// The moving frame tells how long the exact picture takes to draw, once one had no shaders to wait for.
// Nothing rougher comes in between.
TEST(frame_sender, a_full_size_frame_that_draws_slowly_gets_its_exact_picture_after_a_longer_rest)
{
    Caller caller(ASKS);
    caller.letters.moving_is_exact = false;
    caller.per_sample = 5e-8; // 0.2 s in full
    for (int i = 0; i < 2; i++)
    {
        (void)caller.move();
        caller.answer(milliseconds(1));
    }
    const Clock::time_point stopped = caller.now;
    std::string all;
    while (all.empty() && caller.now - stopped < std::chrono::seconds(3))
    {
        caller.now += milliseconds(5);
        all = caller.rest();
        all = all == "|" ? "" : all;
    }
    ASSERT_TRUE(caller.now - stopped > milliseconds(590));
    ASSERT_TRUE(all.starts_with("<rest3:x"));
    ASSERT_EQ(caller.render.supersample, 2u);
    ASSERT_FALSE(caller.sender.rest_deadline().has_value());
}

TEST(frame_sender, a_slow_link_gets_steps_in_parts)
{
    Caller caller(SMALL);
    caller.letters.scale = 1000; // 1 MB in full, 40 KB for the first one
    (void)caller.move();
    caller.answer(milliseconds(400)); // 100 KB/s
    std::string all;
    std::string steps;
    Clock::time_point link_free = caller.now;
    std::deque<Clock::time_point> answers;
    for (int i = 0; i < 6000 && caller.sender.rest_deadline(); i++)
    {
        const std::string out = caller.rest();
        all += out;
        if (out.size() > 1)
        {
            // No part is an update of its own, and none goes without a question.
            ASSERT_TRUE(out.starts_with("|<"));
            ASSERT_TRUE(count(out, "\033[5n") == 1);
            if (const size_t at = out.find("rest"); at != std::string::npos)
            {
                steps += out.substr(at + 4, 1);
            }
        }
        if (out.size() > 1)
        {
            link_free = std::max(link_free, caller.now) + milliseconds(out.size() / 100);
            answers.push_back(link_free);
        }
        caller.now += milliseconds(5);
        while (!answers.empty() && answers.front() <= caller.now)
        {
            caller.sender.answered(Answer::Status, answers.front());
            caller.sender.answered(Answer::DeviceAttributes, answers.front());
            answers.pop_front();
        }
    }
    ASSERT_TRUE(steps == "23");
    ASSERT_EQ(count(all, "]"), 2u);
    ASSERT_TRUE(count(all, ">") > 10);
    ASSERT_EQ(count(all, "x"), 1000u * 1250u);
    ASSERT_EQ(count(all, "!"), 0u);
}

// Few colors make room for a larger picture, which a slow computer cannot draw anyway.
TEST(frame_sender, a_slow_computer_on_a_fast_link_sends_all_colors)
{
    for (const auto &[per_sample, bytes_per_ms, all_colors] :
         { std::tuple{ 6e-8, 100000.0, true }, std::tuple{ 6e-8, 8000.0, false }, std::tuple{ 1e-10, 8000.0, false } })
    {
        Caller caller(SMALL);
        caller.letters.scale = 1000;
        caller.letters.palettes = true;
        caller.per_sample = per_sample;
        for (int i = 0; i < 100; i++)
        {
            const std::string out = caller.move();
            const double took = 1.0 + (static_cast<double>(out.size()) / bytes_per_ms);
            caller.answer(milliseconds(static_cast<int>(std::ceil(took))));
            caller.now = std::max(caller.now, caller.sender.next_frame());
        }
        ASSERT_EQ(caller.letters.all_colors, all_colors);
        ASSERT_EQ(caller.render.size.width, 500u);
    }
}

// One in few colors comes only where it shows much more than what is there, and the exact one after it.
TEST(frame_sender, few_colors_go_before_the_exact_picture)
{
    struct Case
    {
        int took; // milliseconds for the first picture's 40 KB
        double few_colors;
        std::string_view want;
    };
    for (const Case &c : { Case{ .took = 400, .few_colors = 0.5, .want = "2:3:few:3:" },
                           Case{ .took = 400, .few_colors = 0.4, .want = "2:3:" },
                           Case{ .took = 57, .few_colors = 0.3, .want = "3:few:3:" },
                           Case{ .took = 10, .few_colors = 0.3, .want = "3:" } })
    {
        Caller caller(SMALL);
        caller.letters.scale = 1000; // 1 MB in full
        caller.letters.few_colors = c.few_colors;
        (void)caller.move();
        caller.answer(milliseconds(c.took));
        ASSERT_EQ(resting_kinds(caller, 40000 / static_cast<size_t>(c.took)), std::string(c.want));
    }
}

// Close colors save time where the exact picture would take long, and nowhere else.
TEST(frame_sender, the_last_picture_has_close_colors_over_a_slow_link)
{
    // For a picture of so many KB in full, at 2 MB/s.
    const auto kinds = [](size_t full, bool close_colors)
    {
        Caller caller(SMALL);
        caller.letters.scale = full;
        caller.letters.close_colors = close_colors;
        // The first answers alone give a low guess of the speed.
        for (int i = 0; i < 40; i++)
        {
            const size_t bytes = caller.move().size();
            caller.answer(milliseconds(1 + (bytes / 2000)));
            caller.now += milliseconds(15);
        }
        const std::string all = resting_kinds(caller, 2000);
        return all.substr(all.rfind("3:"));
    };
    ASSERT_EQ(kinds(1000, true), std::string("3:close:"));
    ASSERT_EQ(kinds(1000, false), std::string("3:"));
    ASSERT_EQ(kinds(100, true), std::string("3:"));
}

// The first answers give a low guess of the speed, so the opening picture gets close colors. The parts
// of that one show a fast link, and exact colors follow.
TEST(frame_sender, exact_colors_follow_close_ones_when_the_link_turns_out_fast)
{
    const auto kinds = [](size_t bytes_per_ms)
    {
        Caller caller(SMALL);
        caller.letters.scale = 3000;
        caller.letters.exact_cost = 1.2;
        caller.letters.close_colors = true;
        (void)caller.move();
        caller.answer(milliseconds(120000 / bytes_per_ms));
        return resting_kinds(caller, bytes_per_ms);
    };
    const std::string fast = kinds(100000);
    ASSERT_TRUE(fast.ends_with("3:") && !fast.ends_with("3:3:"));
    const std::string slow = kinds(1000);
    ASSERT_TRUE(slow.ends_with("3:close:"));
}

// The link has shown what it takes, so the next step does not feel its way again.
TEST(frame_sender, the_next_step_of_a_picture_goes_on_about_as_fast_as_the_last_one)
{
    Caller caller(SMALL);
    caller.letters.scale = 8000;
    (void)caller.move();
    caller.answer(milliseconds(320));
    size_t largest = 0;
    int steps = 0;
    rest_over_link(
        caller, 10000,
        [&](const std::string &out)
        {
            const bool first = out.find("rest") != std::string::npos;
            if (first && steps++ > 0)
            {
                ASSERT_TRUE(out.size() > largest / 3);
            }
            largest = first ? 0 : std::max(largest, out.size());
        }
    );
    ASSERT_TRUE(steps > 1);
}

// A whole moving frame has close colors too, so over a slow link the same picture would come again.
TEST(frame_sender, a_whole_frame_with_close_colors_is_the_last_picture_over_a_slow_link)
{
    const auto kinds = [](size_t bytes_per_ms)
    {
        FrameSender::Options whole = ASKS;
        whole.worst = 100;
        Caller caller(whole);
        caller.letters.scale = 1000;
        caller.letters.close_colors = true;
        caller.letters.moving_is_exact = false;
        for (int i = 0; i < 40; i++)
        {
            const size_t bytes = caller.move().size();
            caller.answer(milliseconds(1 + (bytes / bytes_per_ms)));
            caller.now += milliseconds(15);
        }
        return resting_kinds(caller, bytes_per_ms);
    };
    ASSERT_EQ(kinds(1000), std::string());
    ASSERT_EQ(kinds(50000), std::string("3:"));
}

// Text that keeps the terminal busy for longer than its bytes take counts like more bytes.
TEST(frame_sender, slow_text_counts_as_more_bytes)
{
    const auto last_size = [](size_t scale, size_t extra_load)
    {
        Caller caller(SMALL);
        caller.letters.scale = scale;
        caller.letters.extra_load = extra_load;
        for (int i = 0; i < 40; i++)
        {
            const size_t bytes = caller.move().size();
            caller.answer(milliseconds(1 + (bytes * (1 + extra_load) / 1000))); // 1 MB/s
            caller.now += milliseconds(10);
        }
        return caller.render.size.width;
    };
    ASSERT_EQ(last_size(10, 0), 1000u);
    ASSERT_TRUE(last_size(10, 99) < 1000);
    ASSERT_EQ(last_size(10, 99), last_size(1000, 0));
}

TEST(frame_sender, slow_text_goes_out_in_smaller_parts)
{
    const auto longest_part = [](size_t extra_load)
    {
        Caller caller(SMALL);
        caller.letters.scale = 10; // 10 KB in full
        caller.letters.extra_load = extra_load;
        (void)caller.move();
        caller.answer(milliseconds(400 * (1 + extra_load) / 100)); // 100 KB/s for 100 of each byte
        size_t longest = 0;
        for (int i = 0; i < 2000 && caller.sender.rest_deadline(); i++)
        {
            const std::string out = caller.rest();
            longest = std::max(longest, count(out, "x"));
            caller.now += milliseconds(50);
            if (out.size() > 1)
            {
                caller.sender.answered(Answer::Status, caller.now);
                caller.sender.answered(Answer::DeviceAttributes, caller.now);
            }
        }
        return longest;
    };
    ASSERT_TRUE(longest_part(99) < 9000);
    ASSERT_TRUE(longest_part(99) * 2 < longest_part(0));
}

// At rest no new question goes out while the old ones are open, so the wait itself has to end.
TEST(frame_sender, a_terminal_that_goes_silent_at_rest_gets_the_exact_picture)
{
    Caller caller(SMALL);
    caller.letters.scale = 1000;
    (void)caller.move();
    caller.answer(milliseconds(400));
    (void)caller.move();
    const Clock::time_point stopped = caller.now;
    std::string all;
    while (caller.sender.rest_deadline() && caller.now < stopped + std::chrono::minutes(2))
    {
        all += caller.rest();
        caller.now += milliseconds(5);
    }
    ASSERT_EQ(count(all, "rest3:"), 1u);
    ASSERT_TRUE(all.rfind(']') > all.find("rest3:"));
    ASSERT_TRUE(caller.now - stopped < std::chrono::seconds(30));
}

TEST(frame_sender, moving_again_ends_a_picture_on_its_way)
{
    Caller caller(SMALL);
    caller.letters.scale = 1000;
    (void)caller.move();
    caller.answer(milliseconds(400));
    const std::string part = caller.rest();
    ASSERT_TRUE(part.starts_with("|<rest2:"));
    ASSERT_EQ(count(part, "]"), 0u);
    caller.now += milliseconds(100);
    caller.sender.answered(Answer::Status, caller.now);
    const std::string moving = caller.move();
    ASSERT_TRUE(moving.starts_with("!"));
    ASSERT_EQ(count(moving, "!"), 1u);
    // The next rest starts over.
    caller.answer(milliseconds(400));
    ASSERT_TRUE(caller.rest().find("<rest") != std::string::npos);

    std::string out;
    caller.sender.close(out);
    ASSERT_TRUE(out == "!");
    out.clear();
    caller.sender.close(out);
    ASSERT_TRUE(out.empty());
}

TEST(frame_sender, a_rest_that_changes_starts_over_without_a_movement)
{
    Caller caller(SMALL);
    caller.sender.restart_rest(caller.now); // nothing was shown yet
    ASSERT_FALSE(caller.sender.rest_deadline().has_value());
    (void)caller.move();
    caller.answer(milliseconds(1));
    ASSERT_TRUE(caller.rest().find("rest3") != std::string::npos);
    ASSERT_FALSE(caller.sender.rest_deadline().has_value());
    caller.sender.restart_rest(caller.now);
    ASSERT_TRUE(caller.rest().starts_with("<rest3"));

    // In the middle of one, that one ends first.
    Caller slow(SMALL);
    slow.letters.scale = 1000;
    (void)slow.move();
    slow.answer(milliseconds(400));
    ASSERT_TRUE(slow.rest().starts_with("|<rest2"));
    slow.now += milliseconds(400);
    slow.sender.answered(Answer::Status, slow.now);
    slow.sender.restart_rest(slow.now);
    ASSERT_TRUE(slow.rest().starts_with("|!<rest"));
}

TEST(frame_sender, the_range_bounds_moving_frames_and_not_the_resting_one)
{
    const auto widths = [](std::optional<double> worst, std::optional<double> best)
    {
        Caller caller({ .question = Question::Status, .starts_small = true, .worst = worst, .best = best });
        (void)caller.move();
        const uint32_t first = caller.render.size.width;
        // A quick terminal, long enough for the best rung.
        for (int i = 0; i < 60; i++)
        {
            caller.answer(milliseconds(1));
            caller.now += milliseconds(20);
            (void)caller.move();
        }
        const uint32_t moving = caller.render.size.width;
        caller.answer(milliseconds(1));
        caller.now += milliseconds(200);
        (void)caller.rest();
        return std::to_string(first) + " " + std::to_string(moving) + " " + std::to_string(caller.render.size.width);
    };
    ASSERT_TRUE(widths({}, {}) == "200 1000 1000");
    ASSERT_TRUE(widths({}, 60) == "200 500 1000");
    ASSERT_TRUE(widths(50, 50) == "500 500 1000");
    ASSERT_TRUE(widths(30, 100) == "500 1000 1000");
    // Between two rungs the one below, and never none.
    ASSERT_TRUE(widths(30, 40) == "200 200 1000");
    ASSERT_TRUE(widths(1, 5) == "100 100 1000");
}

TEST(frame_sender, a_fixed_factor_stays_at_every_size)
{
    Caller caller(SMALL);
    caller.picture.supersample = 3;
    caller.picture.fixed = true;
    (void)caller.move();
    ASSERT_EQ(caller.render.size.width, 200u);
    ASSERT_EQ(caller.render.supersample, 3u);
    // Otherwise small pictures get as many samples as the computer can draw.
    Caller free(SMALL);
    (void)free.move();
    ASSERT_EQ(free.render.supersample, 4u);
    // Unless drawing with another factor would have to wait for its pipelines.
    Caller waits(SMALL);
    waits.picture.any_factor = false;
    (void)waits.move();
    ASSERT_EQ(waits.render.supersample, 2u);
}

TEST(frame_sender, an_exact_picture_that_draws_slowly_waits_for_a_longer_rest)
{
    Caller caller(ASKS);
    caller.per_sample = 5e-8; // 0.2 s in full, which the whole first one tells
    (void)caller.move();
    caller.answer(milliseconds(1));
    // Small frames from here on.
    for (int i = 0; i < 40; i++)
    {
        caller.now += milliseconds(100);
        (void)caller.move();
        caller.answer(milliseconds(1));
    }
    ASSERT_TRUE(caller.render.supersample == 1 || caller.render.size.width < 1000);
    const Clock::time_point stopped = caller.now;
    std::string kinds;
    while (caller.sender.rest_deadline())
    {
        const std::string out = caller.rest();
        if (out.size() > 1)
        {
            kinds += std::to_string(caller.render.size.width) + "x" + std::to_string(caller.render.supersample) + " ";
        }
        caller.now += milliseconds(5);
        caller.sender.answered(Answer::Status, caller.now);
        ASSERT_TRUE(caller.now - stopped < std::chrono::seconds(3));
    }
    ASSERT_TRUE(kinds == "1000x1 1000x2 ");
    ASSERT_TRUE(caller.now - stopped > milliseconds(600));
}

// 1000 letters at the best rung, 250 at the one below and 40 at the first.
TEST(frame_sender, a_limit_for_one_write_lowers_moving_frames)
{
    Caller caller({ .most_per_cell = 7 });
    caller.picture.area = { .cols = 50, .rows = 2 };
    const auto next = [&caller](int after)
    {
        caller.now += milliseconds(after);
        return caller.move();
    };
    ASSERT_EQ(count(next(0), "move1:"), 1u);
    ASSERT_EQ(count(next(20), "move2:"), 1u);

    // Above the limit once, the frames stay smaller for a while.
    caller.letters.scale = 4;
    ASSERT_EQ(count(next(20), "move2:"), 1u);
    caller.letters.scale = 1;
    ASSERT_EQ(count(next(20), "move1:"), 1u);
    ASSERT_EQ(count(next(20), "move1:"), 1u);
    ASSERT_EQ(count(next(1000), "move2:"), 1u);
}

TEST(frame_sender, a_limit_for_one_write_cuts_the_resting_picture)
{
    struct Case
    {
        Question question;
        size_t cut_every;
        int parts;
    };
    // The place behind the limit is up to 150 bytes too far in the last one.
    for (const Case &c : { Case{ Question::None, 10, 3 }, Case{ Question::Status, 10, 3 },
                           Case{ Question::None, 150, 4 }, Case{ Question::Status, 150, 4 } })
    {
        Caller caller({ .question = c.question, .most_per_cell = 4 });
        caller.letters.cut_every = c.cut_every;
        caller.picture.area = { .cols = 50, .rows = 2 };
        caller.move();
        caller.answer(milliseconds(1));
        std::string all;
        int parts = 0;
        for (int i = 0; i < 200 && count(all, "]") == 0; i++)
        {
            caller.now += milliseconds(5);
            const std::string part = caller.rest();
            ASSERT_TRUE(count(part, "x") <= 400);
            if (!part.empty())
            {
                parts++;
                caller.answer(milliseconds(1));
            }
            all += part;
        }
        ASSERT_EQ(count(all, "x"), 1000u);
        ASSERT_EQ(parts, c.parts);
    }
}

TEST(frame_sender, a_limit_for_moving_frames_leaves_the_resting_picture)
{
    Caller caller({ .target_fps = 10, .most_per_frame = 100 });
    caller.picture.area = { .cols = 50, .rows = 2 };
    for (int i = 0; i < 5; i++)
    {
        ASSERT_EQ(count(caller.move(), "move1:"), 1u);
        caller.now += milliseconds(100);
    }
    caller.now += milliseconds(150);
    ASSERT_EQ(count(caller.rest(), "x"), 1000u);
}

TEST(frame_sender, the_worst_quality_allowed_goes_before_a_limit)
{
    Caller caller({ .worst = 100.0, .most_per_cell = 1 });
    caller.picture.area = { .cols = 50, .rows = 2 };
    for (int i = 0; i < 3; i++)
    {
        ASSERT_EQ(count(caller.move(), "move3:"), 1u);
        caller.now += milliseconds(20);
    }
}

TEST(frame_sender, leaving_asks_what_is_not_on_its_way)
{
    Caller caller(SMALL);
    ASSERT_TRUE(caller.sender.final_question().answer == Answer::DeviceAttributes);
    (void)caller.move();
    caller.answer(milliseconds(5));
    ASSERT_TRUE(caller.rest().ends_with("\033[5n\033[c"));
    ASSERT_TRUE(caller.sender.final_question().answer == Answer::SecondaryDeviceAttributes);
    ASSERT_EQ(caller.sender.final_question().count, 1);
    caller.sender.answered(Answer::DeviceAttributes, caller.now);
    ASSERT_FALSE(caller.sender.waiting());
    ASSERT_TRUE(caller.sender.final_question().answer == Answer::DeviceAttributes);
}

// Its answers to a fence and to the last question look alike.
TEST(frame_sender, a_terminal_with_two_answers_gets_its_last_question_twice)
{
    Caller caller({ .question = Question::DeviceAttributes, .starts_small = true });
    ASSERT_EQ(caller.sender.final_question().count, 1);
    (void)caller.move();
    caller.sender.answered(Answer::DeviceAttributes, caller.now);
    caller.now += milliseconds(5);
    caller.sender.answered(Answer::DeviceAttributes, caller.now);
    ASSERT_TRUE(caller.rest().ends_with("\033[c\033[>c"));
    ASSERT_TRUE(caller.sender.final_question().answer == Answer::SecondaryDeviceAttributes);
    ASSERT_EQ(caller.sender.final_question().count, 2);
    caller.sender.answered(Answer::SecondaryDeviceAttributes, caller.now);
    ASSERT_EQ(caller.sender.final_question().count, 1);
}

// The next question of that kind would be the one a late answer fits.
TEST(frame_sender, only_a_fence_on_its_way_changes_the_kind_of_the_next)
{
    Caller caller(ASKS);
    (void)caller.move();
    const Answer before = caller.sender.final_question().answer;
    caller.sender.forget_answers();
    ASSERT_FALSE(caller.sender.waiting());
    ASSERT_TRUE(caller.sender.final_question().answer == before);
    // The answer to what was forgotten counts for nothing.
    caller.sender.answered(Answer::Status, caller.now + milliseconds(300));
    ASSERT_FALSE(caller.sender.speed().rate > 0);
}

// No probe before a frame: nothing on this computer packs the two together.
TEST(frame_sender, a_local_frame_asks_once_and_the_next_waits)
{
    Caller caller({ .question = Question::Status, .local = true });
    ASSERT_TRUE(caller.sender.send_at() <= caller.now);
    const std::string out = caller.move();
    ASSERT_EQ(count(out, "\033"), 1u);
    ASSERT_TRUE(out.ends_with("\033[5n"));
    ASSERT_TRUE(caller.sender.waiting());
    ASSERT_TRUE(caller.sender.send_at() > caller.now);
    caller.now += milliseconds(3);
    // An answer to another question lets nothing go.
    caller.sender.answered(Answer::DeviceAttributes, caller.now);
    ASSERT_TRUE(caller.sender.send_at() > caller.now);
    caller.sender.answered(Answer::Status, caller.now);
    ASSERT_TRUE(caller.sender.send_at() <= caller.now);
    ASSERT_FALSE(caller.sender.waiting());
}

TEST(frame_sender, a_small_local_frame_sharpens_at_rest)
{
    Caller caller({ .question = Question::Status, .local = true });
    caller.per_sample = 3e-8; // 0.12 s in full
    for (int i = 0; i < 60; i++)
    {
        (void)caller.move();
        caller.now += std::chrono::duration_cast<Clock::duration>(caller.work());
        caller.sender.answered(Answer::Status, caller.now);
    }
    ASSERT_TRUE(caller.render.size.width < 1000);
    ASSERT_TRUE(caller.sender.quality().has_value());
    caller.now += std::chrono::seconds(2);
    const std::string out = caller.rest();
    ASSERT_EQ(caller.render.size.width, 1000u);
    ASSERT_EQ(caller.render.supersample, 1u);
    ASSERT_EQ(count(out, "\033[5n"), 1u);
    // The next movement waits for that picture too.
    ASSERT_TRUE(caller.sender.send_at() > caller.now);
    // Drawing it with every sample takes long, so that comes after a pause.
    ASSERT_TRUE(caller.sender.rest_deadline() > caller.now);
    caller.now += milliseconds(400);
    ASSERT_TRUE(caller.rest().ends_with("|\033[5n"));
    ASSERT_EQ(caller.render.supersample, 2u);
    ASSERT_FALSE(caller.sender.rest_deadline().has_value());
}

TEST(frame_sender, memory_goes_back_after_a_rest)
{
    Caller caller({ .question = Question::Status, .local = true });
    caller.letters.keeps_memory = true;
    (void)caller.move();
    ASSERT_TRUE(caller.sender.rest_deadline() == caller.now + std::chrono::seconds(5));
    caller.now += std::chrono::seconds(4);
    caller.sender.free_memory(caller.now);
    ASSERT_EQ(caller.letters.released, 0);
    // Another movement in between keeps it.
    (void)caller.move();
    caller.now += std::chrono::seconds(4);
    caller.sender.free_memory(caller.now);
    ASSERT_EQ(caller.letters.released, 0);
    caller.now += std::chrono::seconds(1);
    ASSERT_TRUE(caller.sender.rest_deadline() <= caller.now);
    ASSERT_FALSE(caller.sender.next_rest(caller.now, caller.picture).has_value());
    caller.sender.free_memory(caller.now);
    ASSERT_EQ(caller.letters.released, 1);
    // Nothing is left to wake up for.
    ASSERT_FALSE(caller.sender.rest_deadline().has_value());
}

TEST(frame_sender, the_first_picture_takes_the_list_of_its_window)
{
    Caller caller(SMALL);
    caller.letters.tall = true;
    ASSERT_TRUE(caller.move().starts_with("\033[5nmove0:"));
    ASSERT_EQ(caller.sender.quality().value_or(0), 20);
    Caller whole(ASKS);
    whole.letters.tall = true;
    ASSERT_TRUE(whole.move().starts_with("\033[5nmove2:"));
}

// The two lists give the same look another place, and one of them has a place the other lacks.
TEST(frame_sender, a_resize_in_a_drag_keeps_the_look_and_the_speed)
{
    Caller caller(ASKS);
    caller.letters.scale = 1000;
    constexpr double RATE = 1e4; // bytes a millisecond
    const auto answer = [&](size_t bytes)
    {
        // Terminals answer in order, and a fence goes ahead of the frame.
        caller.sender.answered(Answer::DeviceAttributes, caller.now + milliseconds(1));
        caller.sender.answered(Answer::SecondaryDeviceAttributes, caller.now + milliseconds(1));
        caller.answer(milliseconds(1 + static_cast<int>(static_cast<double>(bytes) / RATE)));
        caller.now = std::max(caller.now, caller.sender.next_frame());
    };
    const auto drag = [&](int frames)
    {
        for (int i = 0; i < frames; i++)
        {
            answer(caller.move().size());
        }
    };
    drag(60);
    ASSERT_EQ(caller.render.size.width, 500u);
    for (const bool tall : { true, false, true })
    {
        const double rate = caller.sender.speed().rate;
        const double round_trip = caller.sender.speed().round_trip;
        ASSERT_TRUE(rate > 0);
        // Twice the pixels leave twice the bytes, so the link is made to match.
        caller.letters.tall = tall;
        caller.letters.scale = tall ? 500 : 1000;
        const std::string out = caller.move();
        // Twice the pixels may not fit at once. Half of them always do.
        ASSERT_TRUE(tall ? caller.render.size.width <= 500u : caller.render.size.width == 500u);
        ASSERT_EQ(caller.sender.speed().rate, rate);
        ASSERT_EQ(caller.sender.speed().round_trip, round_trip);
        ASSERT_TRUE(caller.sender.waiting());
        answer(out.size());
        drag(60);
        ASSERT_EQ(caller.render.size.width, 500u);
    }
}

TEST(frame_sender, a_new_list_keeps_the_rung_within_the_range)
{
    Caller caller({ .question = Question::Status, .starts_small = true, .worst = 50, .best = 50 });
    for (const bool tall : { false, true, false, true })
    {
        caller.letters.tall = tall;
        (void)caller.move();
        ASSERT_EQ(caller.render.size.width, 500u);
        ASSERT_EQ(caller.sender.quality().value_or(0), 50);
    }
}

TEST(frame_sender, a_resize_ends_a_resting_picture_and_the_next_one_is_exact)
{
    for (const bool tall : { true, false })
    {
        Caller caller(SMALL);
        caller.letters.scale = 1000;
        caller.letters.tall = !tall;
        (void)caller.move();
        caller.answer(milliseconds(400));
        ASSERT_TRUE(caller.rest().starts_with("|<rest"));
        ASSERT_TRUE(caller.sender.sending());
        caller.letters.tall = tall;
        const std::string moving = caller.move();
        ASSERT_TRUE(moving.starts_with("!"));
        ASSERT_FALSE(caller.sender.sending());
        std::string all;
        for (int i = 0; i < 20000 && caller.sender.rest_deadline(); i++)
        {
            all += caller.rest();
            caller.now += milliseconds(5);
            caller.sender.answered(Answer::Status, caller.now);
            caller.sender.answered(Answer::DeviceAttributes, caller.now);
            caller.sender.answered(Answer::SecondaryDeviceAttributes, caller.now);
        }
        ASSERT_EQ(count(all, tall ? "rest2:" : "rest3:"), 1u);
        ASSERT_EQ(caller.render.size.width, 1000u);
        ASSERT_FALSE(caller.sender.rest_deadline().has_value());
    }
}

// Without a movement after it the look on screen is still the one from before the resize.
TEST(frame_sender, a_resize_at_rest_keeps_the_look_it_reports)
{
    for (const bool tall : { true, false })
    {
        Caller caller({ .question = Question::Status, .starts_small = true, .worst = 50, .best = 50 });
        caller.letters.tall = !tall;
        (void)caller.move();
        caller.answer(milliseconds(5));
        ASSERT_EQ(caller.sender.quality().value_or(0), 50);
        caller.letters.tall = tall;
        caller.sender.restart_rest(caller.now);
        ASSERT_FALSE(caller.rest().empty());
        ASSERT_EQ(caller.sender.quality().value_or(0), 50);
    }
}

// A movement whose drawing was given up changes the list while a resting picture is still going out.
TEST(frame_sender, a_resize_while_a_step_is_on_its_way_keeps_what_the_step_was)
{
    Caller caller({ .question = Question::Status, .starts_small = true, .best = 10 });
    caller.letters.scale = 1000;
    (void)caller.move();
    ASSERT_EQ(caller.render.size.width, 100u);
    constexpr size_t RATE = 200; // bytes a millisecond, 5 s for the exact picture
    caller.answer(milliseconds(10000 / RATE));
    caller.now += milliseconds(200);
    std::string part = caller.rest();
    ASSERT_TRUE(part.starts_with("|<rest1:"));
    ASSERT_TRUE(caller.sender.sending());
    caller.letters.tall = true;
    (void)caller.sender.next_motion(caller.now, caller.picture);
    std::string all;
    for (int i = 0; i < 2000 && all.find("rest") == std::string::npos; i++)
    {
        caller.now += milliseconds(1 + (part.size() / RATE));
        caller.sender.answered(Answer::Status, caller.now);
        caller.sender.answered(Answer::DeviceAttributes, caller.now);
        caller.sender.answered(Answer::SecondaryDeviceAttributes, caller.now);
        part = caller.rest();
        all += part;
    }
    // The step looked like the roughest one of the new list, so the next one comes before the exact picture.
    ASSERT_EQ(count(all, "rest1:"), 1u);
    ASSERT_EQ(caller.render.size.width, 500u);
}

TEST(rung, the_nearest_look_that_is_not_better)
{
    constexpr output::Rung FEW[] = { { .look = 0.1 }, { .look = 0.4 }, { .look = 1.0 } };
    constexpr output::Rung MANY[] = {
        { .look = 0.2 }, { .look = 0.3 }, { .look = 0.4 }, { .look = 0.6 }, { .look = 1.0 }
    };
    ASSERT_EQ(output::same_look(FEW, 0, MANY), 0); // nothing is as rough
    ASSERT_EQ(output::same_look(FEW, 1, MANY), 2);
    ASSERT_EQ(output::same_look(FEW, 2, MANY), 4);
    ASSERT_EQ(output::same_look(MANY, 1, FEW), 0);
    ASSERT_EQ(output::same_look(MANY, 3, FEW), 1);
}
