#include "tests/output/speed_simulator.h"

#include "src/output/adapt/governor.h"
#include "src/output/adapt/sample_budget.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <queue>
#include <random>
#include <vector>

namespace speed_simulator
{
    namespace
    {
        using output::Fence;
        using output::Governor;
        using Clock = Governor::Clock;

        constexpr double TICK = 0.0005;
        constexpr double REST = 0.15;  // after the last movement the picture sharpens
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

        int rung_of(double percent)
        {
            int rung = 0;
            while (rung + 1 < static_cast<int>(std::size(SIDES)) && side(rung) < (percent / 100) - 1e-9)
            {
                rung++;
            }
            return rung;
        }

        std::vector<output::Rung> rungs()
        {
            std::vector<output::Rung> list;
            for (const double share : SIDES)
            {
                list.push_back({ .cost = std::pow(share, 1.8), .look = share, .pixels = share * share });
            }
            return list;
        }

        Clock::time_point at(double seconds)
        {
            return Clock::time_point(std::chrono::duration_cast<Clock::duration>(Governor::Seconds(seconds)));
        }

        double seconds(Clock::time_point time)
        {
            return Governor::Seconds(time.time_since_epoch()).count();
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

        struct Answer
        {
            double at = 0.0;
            std::optional<Fence> fence;
        };

        // Everything between the viewer's write and the terminal's answer.
        class Line
        {
          public:
            Line(const Scenario &scenario, Dice &dice) : m_scenario(scenario), m_dice(dice) {}

            // Bytes without a question. Returns when the terminal has worked through them.
            double send(double now, double bytes, bool picture)
            {
                const bool changed = now >= m_scenario.change.from && now < m_scenario.change.until;
                const Link &link = m_scenario.link;
                m_rate = changed && m_scenario.change.rate > 0 ? m_scenario.change.rate : link.rate;
                m_way = changed && m_scenario.change.round_trip > 0 ? m_scenario.change.round_trip : link.round_trip;
                carry(now, bytes + FRAMING);
                const double arrived = m_free + (m_way / 2) + m_dice.exponential(link.jitter);
                const double work = (picture ? m_scenario.terminal_picture : 5e-5) +
                                    (bytes * m_scenario.terminal_byte) + m_dice.uniform(0, 0.0003);
                m_terminal = std::max(arrived, m_terminal) + work;
                return m_terminal;
            }

            // The same with a question behind them.
            double ask(double now, double bytes, bool picture, std::optional<Fence> fence = {})
            {
                const double done = send(now, bytes, picture);
                const double typed = m_scenario.link.ssh_steps ? std::ceil(done / 0.02) * 0.02 : done;
                m_answered = std::max(m_answered, typed + (m_way / 2) + m_dice.exponential(m_scenario.link.jitter));
                m_asked++;
                if (m_asked != m_scenario.lost_answer && !within(now, m_scenario.silence))
                {
                    m_answers.push({ .at = m_answered, .fence = fence });
                }
                return done;
            }

            void deliver(double now, Governor &governor)
            {
                while (!m_answers.empty() && m_answers.front().at <= now)
                {
                    const Answer answer = m_answers.front();
                    m_answers.pop();
                    if (answer.fence)
                    {
                        governor.fence_answered(at(answer.at), *answer.fence);
                    }
                    else
                    {
                        governor.answered(at(answer.at));
                    }
                }
            }

          private:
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
            double m_terminal = 0.0;
            double m_answered = 0.0;
            long m_asked = 0;
            std::queue<Answer> m_answers;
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
                  m_governor(rungs(), FIRST_RUNG, at(0)), m_budget(output::SampleBudget::Counts::OwnWork),
                  m_pixels(scenario.megapixels * 1e6), m_bytes(m_pixels * scenario.bytes_per_pixel),
                  m_allowed{ .lowest = rung_of(scenario.lowest_percent), .highest = rung_of(scenario.highest_percent) }
            {
                m_governor.set_top(scenario.top_fps);
                m_governor.set_target(scenario.target_fps);
                m_budget.set_floors(!scenario.target_fps);
                std::vector<double> steps;
                for (int factor = 1; factor <= scenario.max_factor; factor++)
                {
                    steps.push_back(m_pixels * factor * factor);
                }
                for (int rung = m_allowed.lowest; rung <= m_allowed.highest; rung++)
                {
                    steps.push_back(m_pixels * side(rung) * side(rung));
                }
                m_budget.set_steps(steps, m_pixels);
            }

            Result run()
            {
                open();
                double before = 0;
                while (m_now < m_scenario.end)
                {
                    m_line.deliver(m_now, m_governor);
                    const bool moving = m_hand.moves(m_now);
                    if (moving && m_now > settled())
                    {
                        m_tally.moving += m_now - before;
                    }
                    before = m_now;
                    if (moving && m_now >= seconds(m_governor.next_frame()) && m_now > 0.3)
                    {
                        moving_frame();
                    }
                    else if (!moving && !m_sharp && m_now - m_moved > (m_opened ? REST : 0.0) &&
                             m_now >= seconds(m_governor.next_piece()) &&
                             (m_governor.knows_speed() || m_now >= m_scenario.opens))
                    {
                        resting_piece();
                    }
                    m_now += TICK;
                }
                return result();
            }

          private:
            [[nodiscard]] double settled() const { return m_scenario.end * 2 / 3; }

            void open()
            {
                if (!m_scenario.whole_first && m_scenario.opens == 0)
                {
                    m_opened = true;
                    return;
                }
                const int best = static_cast<int>(std::size(SIDES)) - 1;
                const int rung = m_scenario.whole_first ? best : m_governor.rung(at(0), m_allowed);
                const double bytes = m_bytes * std::pow(side(rung), 1.8);
                m_governor.sent_probe(at(0));
                m_line.ask(0, 4, false);
                m_line.ask(0, bytes, true);
                m_governor.sent_frame(at(0), at(0), static_cast<size_t>(bytes), rung);
                m_sharp = m_scenario.whole_first;
                m_opened = m_scenario.whole_first;
            }

            void fence(bool behind_last_piece = false)
            {
                if (const std::optional<Fence> which = m_governor.wants_fence(at(m_now), behind_last_piece))
                {
                    m_governor.sent_fence(at(m_now));
                    m_line.ask(m_now, 3, false, which);
                }
            }

            void moving_frame()
            {
                if (m_begun < 0)
                {
                    m_begun = m_now;
                }
                m_left = 0;
                m_sharp = false;
                const bool first = m_now - m_moved > PAUSE;
                if (first)
                {
                    m_budget.moving_again();
                }
                output::RungRange allowed = m_allowed;
                while (allowed.highest > allowed.lowest &&
                       m_pixels * side(allowed.highest) * side(allowed.highest) > m_budget.samples() * 1.001)
                {
                    allowed.highest--;
                }
                fence();
                const int rung = m_governor.rung(at(m_now), allowed);
                const double pixels = m_pixels * side(rung) * side(rung);
                const double bytes = m_bytes * std::pow(side(rung), 1.8);
                const int most = side(rung) < 1 ? 4 : m_scenario.max_factor;
                const int factor =
                    std::clamp(static_cast<int>(std::sqrt(m_budget.samples() * 1.001 / pixels)), 1, most);
                const double samples = pixels * factor * factor;

                const double start = m_now;
                const double slower = within(start, m_scenario.busy) ? m_scenario.load : 1;
                m_governor.sent_probe(at(start));
                m_line.ask(start, 4, false);
                m_now +=
                    ((m_scenario.per_frame + (samples * m_scenario.per_sample)) * slower) + m_dice.uniform(0, 0.0003);
                m_line.deliver(m_now, m_governor);
                m_now += pixels * m_scenario.per_pixel * slower;
                m_budget.took(
                    Governor::Seconds(m_now - start), samples,
                    std::max(m_governor.period(), m_governor.frame_time(bytes)), at(m_now)
                );
                const double done = m_line.ask(m_now, bytes, true);
                m_governor.sent_frame(at(start), at(m_now), static_cast<size_t>(bytes), rung);
                m_moved = m_now;
                count(rung, first, start, done);
            }

            void count(int rung, bool first, double start, double done)
            {
                if (first && m_scenario.motion == Motion::Stops)
                {
                    m_waits.push_back(done - start - (m_scenario.link.round_trip / 2));
                }
                if (m_now >= settled())
                {
                    m_tally.frames++;
                    m_tally.changes += m_rung >= 0 && rung != m_rung && !m_was_cold ? 1 : 0;
                    m_tally.size += side(rung);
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
                if (!m_best_yet && rung == m_allowed.highest)
                {
                    m_best_yet = true;
                    m_result.best = std::max(m_result.best, start - m_movement);
                }
                m_shown = done;
                m_rung = rung;
                m_was_cold = m_governor.state().cold;
            }

            void resting_piece()
            {
                if (m_left <= 0)
                {
                    m_left = m_bytes;
                    m_stopped = m_moved;
                }
                fence();
                const size_t allowed = m_governor.piece(at(m_now));
                if (allowed == 0)
                {
                    return;
                }
                const double part = std::min(static_cast<double>(allowed), m_left);
                m_left -= part;
                const bool last = m_left <= 0;
                const double done = m_line.ask(m_now, part, last);
                m_governor.sent_piece(at(m_now), static_cast<size_t>(part), last);
                if (!last)
                {
                    return;
                }
                fence(true);
                m_sharp = true;
                if (!m_opened)
                {
                    m_opened = true;
                    m_result.opened = done;
                }
                if (m_now > settled())
                {
                    m_result.exact = std::max(m_result.exact, done - m_stopped);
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
                m_result.rate = m_governor.state().rate / m_scenario.link.rate;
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
            Governor m_governor;
            output::SampleBudget m_budget;
            double m_pixels;
            double m_bytes;
            output::RungRange m_allowed;

            double m_now = 0.0;
            double m_moved = -9.0;
            double m_begun = -1.0;
            double m_left = 0.0;    // of the resting picture on its way
            double m_stopped = 0.0; // the movement before it
            bool m_sharp = true;
            bool m_opened = false;
            double m_shown = 0.0;
            double m_movement = 0.0;
            bool m_best_yet = false;
            int m_rung = -1;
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
