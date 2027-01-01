#include "tests/output/speed_simulator.h"

#include "src/output/adapt/frame_sender.h"
#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <queue>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace speed_simulator
{
    namespace
    {
        using output::Answer;
        using output::FrameSender;
        using Clock = FrameSender::Clock;
        using Seconds = FrameSender::Seconds;

        constexpr double TICK = 0.0005;
        constexpr double PAUSE = 0.4;  // a movement after this long is a new one
        constexpr double FRAMING = 60; // bytes that ssh and TCP add

        // Kitty's sizes.
        constexpr double SIDES[] = {
            0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.125, 0.14, 0.16, 0.18, 0.2,
            0.22, 0.25, 0.28, 0.32, 0.35, 0.4,  0.45, 0.5, 0.56, 0.63,  0.71, 0.79, 0.89, 1.0
        };
        constexpr int FIRST_RUNG = 5;

        double side(int rung)
        {
            return SIDES[static_cast<size_t>(rung)];
        }

        // Kitty's presenter without the pictures: only their sizes count here.
        class Pictures final : public output::Presenter
        {
          public:
            Pictures(double pixels, double bytes)
                : m_width(static_cast<uint32_t>(std::sqrt(pixels * 1.6))),
                  m_height(static_cast<uint32_t>(pixels / m_width)), m_bytes(bytes)
            {
                std::ranges::transform(
                    SIDES, m_rungs.begin(), [](double share)
                    { return output::Rung{ .cost = std::pow(share, 1.8), .look = share, .pixels = share * share }; }
                );
            }

            [[nodiscard]] output::PixelSize
            render_size(terminal::CellRect /*area*/, terminal::CellMetrics /*cell*/) const override
            {
                return { m_width, m_height };
            }
            [[nodiscard]] std::span<const output::Rung> rungs(output::PixelSize /*whole*/) const override
            {
                return m_rungs;
            }
            [[nodiscard]] output::PixelSize
            motion_size(int rung, terminal::CellRect /*area*/, terminal::CellMetrics /*cell*/) const override
            {
                return { static_cast<uint32_t>(std::lround(m_width * side(rung))),
                         static_cast<uint32_t>(std::lround(m_height * side(rung))) };
            }
            void set_rung(int rung, bool resting) override
            {
                m_exact = resting && static_cast<size_t>(rung) + 1 == m_rungs.size();
            }
            void set_colors(output::Colors colors) override { m_exact = colors == output::Colors::Exact; }
            [[nodiscard]] size_t cut(std::string & /*picture*/, size_t from) const override { return from; }
            void abandon(std::string & /*out*/) override {}
            void encode(
                const render::Image &image,
                terminal::CellRect /*area*/,
                terminal::CellMetrics /*cell*/,
                std::string &out
            ) override
            {
                const double share = static_cast<double>(image.width) / m_width;
                out.append(static_cast<size_t>(m_bytes * std::pow(share, 1.8) * (m_exact ? EXACT_COST : 1)), 'x');
            }
            void forget(bool /*cut*/) override {}
            void withdraw(std::string & /*out*/) override {}
            [[nodiscard]] std::string_view emergency_removal() const override { return {}; }
            bool set_pixel_limit(output::PixelSize /*limit*/) override { return false; }
            [[nodiscard]] output::Traits traits() const override
            {
                return { .first_rung = FIRST_RUNG,
                         .rest_growth = 3.5,
                         .rest_alone = 2.4,
                         .exact_cost = EXACT_COST,
                         .close_colors = true,
                         .moving_is_exact = false };
            }
            [[nodiscard]] output::PixelSize pixels_per_cell(terminal::CellMetrics /*cell*/) const override
            {
                return { 1, 1 };
            }
            [[nodiscard]] const output::EncodeStats &stats() const override { return m_stats; }

          private:
            static constexpr double EXACT_COST = 1.2;

            uint32_t m_width;
            uint32_t m_height;
            double m_bytes;
            bool m_exact = false;
            std::array<output::Rung, std::size(SIDES)> m_rungs;
            output::EncodeStats m_stats;
        };

        Clock::time_point at(double seconds)
        {
            return Clock::time_point(std::chrono::duration_cast<Clock::duration>(Seconds(seconds)));
        }

        bool within(double now, const Span &span)
        {
            return now >= span.from && now < span.until;
        }

        // The distributions of <random> differ between standard libraries, the engine does not.
        class Dice
        {
          public:
            explicit Dice(uint32_t seed) : m_engine(seed) {}
            double uniform(double low, double high)
            {
                return low + ((high - low) * static_cast<double>(m_engine()) / 4294967296.0);
            }
            double exponential(double mean) { return mean > 0 ? -mean * std::log(1 - uniform(0, 1)) : 0; }

          private:
            std::mt19937 m_engine;
        };

        struct Reply
        {
            double at = 0.0;
            Answer kind = Answer::Status;
        };

        // Everything between the viewer's write and the terminal's answer.
        class Line
        {
          public:
            Line(const Scenario &scenario, Dice &dice) : m_scenario(scenario), m_dice(dice) {}
            Line(const Line &) = delete;
            Line &operator=(const Line &) = delete;
            Line(Line &&) = delete;
            Line &operator=(Line &&) = delete;
            ~Line() = default;

            // The bytes of one write, whose questions are at its end. Returns when the terminal is done
            // with what comes before them.
            double write(double now, std::string_view bytes, bool picture)
            {
                std::vector<Answer> questions;
                for (;;)
                {
                    if (bytes.ends_with("\033[5n"))
                    {
                        questions.push_back(Answer::Status);
                        bytes.remove_suffix(4);
                    }
                    else if (bytes.ends_with("\033[c"))
                    {
                        questions.push_back(Answer::DeviceAttributes);
                        bytes.remove_suffix(3);
                    }
                    else if (bytes.ends_with("\033[>c"))
                    {
                        questions.push_back(Answer::SecondaryDeviceAttributes);
                        bytes.remove_suffix(4);
                    }
                    else
                    {
                        break;
                    }
                }
                const double done = send(now, static_cast<double>(bytes.size()), picture);
                for (size_t i = questions.size(); i > 0; i--)
                {
                    answer(now, questions[i - 1]);
                }
                return done;
            }

            void deliver(double now, FrameSender &sender)
            {
                while (!m_replies.empty() && m_replies.front().at <= now)
                {
                    sender.answered(m_replies.front().kind, at(m_replies.front().at));
                    m_replies.pop();
                }
            }

          private:
            // Returns when the terminal has worked through the bytes.
            double send(double now, double bytes, bool picture)
            {
                const bool changed = now >= m_scenario.change.from && now < m_scenario.change.until;
                const Link &link = m_scenario.link;
                m_rate = changed && m_scenario.change.rate > 0 ? m_scenario.change.rate : link.rate;
                m_way = changed && m_scenario.change.round_trip > 0 ? m_scenario.change.round_trip : link.round_trip;
                carry(now, bytes + FRAMING);
                const double arrived = m_free + (m_way / 2) + m_dice.exponential(link.jitter);
                double work = (picture ? m_scenario.terminal_picture : 5e-5) + (bytes * m_scenario.terminal_byte) +
                              m_dice.uniform(0, 0.0003);
                if (picture && now < m_scenario.loaded_until)
                {
                    work += m_scenario.terminal_load;
                }
                if (picture && m_scenario.terminal_noise > 0)
                {
                    if (now >= m_stretch)
                    {
                        m_stretch = now + 0.5;
                        m_busy = m_dice.uniform(0, 1) < 0.4;
                    }
                    work += m_dice.uniform(0, m_scenario.terminal_noise) + (m_busy ? m_scenario.terminal_noise : 0);
                }
                m_terminal = std::max({ arrived, m_terminal, picture ? m_drawn : 0.0 }) + work;
                if (picture && m_scenario.terminal_draw > 0 && now < m_scenario.draws_until)
                {
                    m_drawn = m_terminal + (m_scenario.terminal_draw * m_dice.uniform(0.8, 1.2));
                }
                return m_terminal;
            }

            void answer(double now, Answer kind)
            {
                const double done = m_terminal;
                const double typed = m_scenario.link.ssh_steps ? std::ceil(done / 0.02) * 0.02 : done;
                m_answered = std::max(m_answered, typed + (m_way / 2) + m_dice.exponential(m_scenario.link.jitter));
                m_asked++;
                const bool known = !m_scenario.only_da1 || kind == Answer::DeviceAttributes;
                if (known && m_asked != m_scenario.lost_answer && !within(now, m_scenario.silence))
                {
                    m_replies.push({ .at = m_answered, .kind = kind });
                }
            }

            void carry(double now, double bytes)
            {
                m_free = std::max(m_free, now);
                if (m_free < m_scenario.outage.until && m_free + (bytes / m_rate) > m_scenario.outage.from)
                {
                    m_free = m_scenario.outage.until;
                }
                if (!m_scenario.link.slow_start)
                {
                    m_free += bytes / m_rate;
                    return;
                }
                // After a pause the window starts again from ten packets, and a round trip that filled
                // it doubles it.
                if (now - m_sent > 0.2 + m_way)
                {
                    m_window = 14480;
                }
                m_sent = now;
                while (bytes > 0)
                {
                    if (m_free >= m_round + m_way)
                    {
                        m_round = m_free;
                        m_space = m_window;
                    }
                    const double part = std::min(bytes, m_space);
                    m_free += part / m_rate;
                    bytes -= part;
                    m_space -= part;
                    if (m_space <= 0)
                    {
                        m_free = std::max(m_free, m_round + m_way);
                        m_window = std::min(m_window * 2, (3 * m_rate * m_way) + 1e5);
                        m_round = -9;
                    }
                }
            }

            const Scenario &m_scenario;
            Dice &m_dice;
            double m_rate = 0.0;
            double m_way = 0.0;
            double m_free = 0.0; // when the link is done with what it has
            double m_drawn = 0.0;
            double m_terminal = 0.0;
            double m_answered = 0.0;
            double m_stretch = 0.0; // when the next begins
            bool m_busy = false;
            long m_asked = 0;
            std::queue<Reply> m_replies;
            double m_window = 14480;
            double m_sent = -9;
            double m_round = -9;
            double m_space = 0;
        };

        // When the view moves.
        class Hand
        {
          public:
            Hand(const Scenario &scenario, Dice &dice)
                : m_motion(scenario.motion), m_opens(scenario.opens), m_pause(scenario.pause),
                  m_shift(dice.uniform(0, 0.02))
            {
                if (m_motion != Motion::Stops)
                {
                    return;
                }
                for (double time = 1; time < scenario.end;)
                {
                    m_turns.push_back(time);
                    time += dice.uniform(0.4, 1.5);
                    m_turns.push_back(time);
                    time += dice.uniform(0.2, 1.5);
                }
            }

            [[nodiscard]] bool moves(double now) const
            {
                if (now < m_opens)
                {
                    return false;
                }
                switch (m_motion)
                {
                case Motion::Spin:
                    return true;
                case Motion::Stops:
                {
                    const auto next = std::ranges::upper_bound(m_turns, now);
                    return (next - m_turns.begin()) % 2 == 1;
                }
                case Motion::Drags:
                    break;
                }
                const double phase = std::fmod(now - m_shift + 2.5 + m_pause, 2.5 + m_pause);
                return phase > 1 && phase < 3.5;
            }

          private:
            Motion m_motion;
            double m_opens;
            double m_pause;
            double m_shift;
            std::vector<double> m_turns;
        };

        struct Tally
        {
            int frames = 0;
            int changes = 0;
            double moving = 0.0;
            double size = 0.0;
            double late = 0.0;
            double first = 0.0;
            double gap = 0.0;
        };

        class Viewer
        {
          public:
            Viewer(const Scenario &scenario, uint32_t seed)
                : m_scenario(scenario), m_dice(seed), m_line(scenario, m_dice), m_hand(scenario, m_dice),
                  m_pictures(scenario.megapixels * 1e6, scenario.megapixels * 1e6 * scenario.bytes_per_pixel),
                  m_sender(
                      m_pictures,
                      { .question = scenario.only_da1 ? output::Question::DeviceAttributes : output::Question::Status,
                        .starts_small = !scenario.whole_first,
                        .worst = scenario.lowest_percent,
                        .best = scenario.highest_percent,
                        .target_fps = scenario.target_fps },
                      at(0)
                  ),
                  m_picture{ .area = {}, .cell = {}, .supersample = static_cast<uint32_t>(scenario.max_factor) },
                  m_full(m_pictures.render_size({}, {}))
            {
                m_sender.set_top(scenario.top_fps);
            }

            Result run()
            {
                if (m_scenario.whole_first || m_scenario.opens > 0)
                {
                    moving_frame();
                    m_begun = -1;
                }
                double before = 0;
                while (m_now < m_scenario.end)
                {
                    m_line.deliver(m_now, m_sender);
                    const bool moving = m_hand.moves(m_now);
                    if (moving && m_now > settled())
                    {
                        m_tally.moving += m_now - before;
                    }
                    before = m_now;
                    if (moving && at(m_now) >= m_sender.next_frame() && m_now > 0.3)
                    {
                        moving_frame();
                    }
                    else if (!moving)
                    {
                        const std::optional<Clock::time_point> due = m_sender.rest_deadline();
                        if (due && at(m_now) >= *due)
                        {
                            resting_picture();
                        }
                    }
                    m_now += TICK;
                }
                return result();
            }

          private:
            [[nodiscard]] double settled() const { return m_scenario.end * 2 / 3; }

            // The time this computer needs from here.
            void spend(double time)
            {
                m_now += (time * (within(m_now, m_scenario.busy) ? m_scenario.load : 1)) + m_dice.uniform(0, 0.0003);
            }

            void draw(const FrameSender::Render &render)
            {
                const double pixels = static_cast<double>(render.size.width) * render.size.height;
                spend(
                    m_scenario.per_frame + (pixels * render.supersample * render.supersample * m_scenario.per_sample)
                );
                m_image = { .width = render.size.width, .height = render.size.height };
            }

            void moving_frame()
            {
                if (m_begun < 0)
                {
                    m_begun = m_now;
                }
                const bool first = m_now - m_moved > PAUSE;
                const double start = m_now;
                const FrameSender::Render render = m_sender.next_motion(at(start), m_picture);
                draw(render);
                m_line.deliver(m_now, m_sender);
                m_line.write(m_now, m_sender.ask(at(m_now)), false);
                m_out.clear();
                m_sender.encode_moving(m_image, m_picture, m_out);
                spend(static_cast<double>(m_image.width) * m_image.height * m_scenario.per_pixel);
                m_sender.sent_moving(at(start), at(m_now), m_out.size(), Seconds(m_now - start));
                m_out += m_sender.behind();
                const double done = m_line.write(m_now, m_out, true);
                m_moved = m_now;
                m_last_done = done;
                count(render.size.width, first, start, done);
                if (!m_sender.rest_deadline())
                {
                    count_exact(done);
                }
            }

            void count(uint32_t width, bool first, double start, double done)
            {
                if (first && m_scenario.motion == Motion::Stops)
                {
                    m_waits.push_back(done - start - (m_scenario.link.round_trip / 2));
                }
                const double share = static_cast<double>(width) / m_full.width;
                if (m_now >= settled())
                {
                    m_tally.frames++;
                    m_tally.changes += m_width != 0 && width != m_width && !m_was_cold ? 1 : 0;
                    m_tally.size += share;
                    m_tally.late += done - start;
                    if (first)
                    {
                        m_tally.first = std::max(m_tally.first, done - start);
                    }
                    else
                    {
                        m_tally.gap = std::max(m_tally.gap, done - m_shown);
                    }
                }
                if (first)
                {
                    m_movement = start;
                    m_best_yet = false;
                }
                if (!m_best_yet && share * 100 > m_scenario.highest_percent - 0.5)
                {
                    m_best_yet = true;
                    m_result.best = std::max(m_result.best, start - m_movement);
                }
                m_result.least = std::min(m_result.least, share * 100);
                m_shown = done;
                m_width = width;
                m_was_cold = m_sender.speed().cold;
            }

            void resting_picture()
            {
                if (const std::optional<FrameSender::Render> render = m_sender.next_rest(at(m_now), m_picture))
                {
                    const double start = m_now;
                    draw(*render);
                    const double drawn = m_now;
                    m_sender.encode_resting(m_image, m_picture, Seconds(drawn - start));
                    spend(static_cast<double>(m_image.width) * m_image.height * m_scenario.per_pixel);
                    m_line.deliver(m_now, m_sender);
                }
                const FrameSender::Write part = m_sender.next_part(at(m_now));
                if (!part.update.empty() || !part.after.empty())
                {
                    m_out = part.update;
                    m_out += part.after;
                    m_last_done = m_line.write(m_now, m_out, !m_sender.rest_deadline());
                }
                if (!m_sender.rest_deadline())
                {
                    count_exact(m_last_done);
                }
            }

            void count_exact(double done)
            {
                if (m_result.opened == 0)
                {
                    m_result.opened = done;
                }
                if (m_now > settled())
                {
                    m_result.exact = std::max(m_result.exact, done - m_moved);
                }
            }

            Result result()
            {
                const double frames = std::max(m_tally.frames, 1);
                const double moving = std::max(m_tally.moving, 1e-3);
                m_result.fps = m_tally.frames / moving;
                m_result.size = 100 * m_tally.size / frames;
                m_result.late = 1000 * m_tally.late / frames;
                m_result.first = 1000 * m_tally.first;
                m_result.gap = 1000 * m_tally.gap;
                m_result.changes = m_tally.changes / moving;
                m_result.rate = m_sender.speed().rate / m_scenario.link.rate;
                m_result.begun = m_begun - 1;
                if (!m_waits.empty())
                {
                    std::ranges::sort(m_waits);
                    m_result.stopped = 1000 * m_waits[static_cast<size_t>(static_cast<double>(m_waits.size()) * 0.95)];
                }
                return m_result;
            }

            const Scenario &m_scenario;
            Dice m_dice;
            Line m_line;
            Hand m_hand;
            Pictures m_pictures;
            FrameSender m_sender;
            FrameSender::Picture m_picture;
            output::PixelSize m_full;
            render::Image m_image;
            std::string m_out;

            double m_now = 0.0;
            double m_moved = -9.0;
            double m_begun = -1.0;
            double m_shown = 0.0;
            double m_last_done = 0.0; // the last picture is on screen
            double m_movement = 0.0;
            bool m_best_yet = false;
            uint32_t m_width = 0;
            bool m_was_cold = false;
            Tally m_tally;
            std::vector<double> m_waits;
            Result m_result;
        };
    } // namespace

    Result run(const Scenario &scenario, uint32_t seed)
    {
        return Viewer(scenario, seed).run();
    }
} // namespace speed_simulator
