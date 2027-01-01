#include "src/output/adapt/governor.h"

#include "src/output/rung.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <deque>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <utility>

namespace output
{
    namespace
    {
        // Times in seconds, sizes in bytes.

        // ssh hands typed bytes over in steps of this, and answers are typed bytes to it.
        constexpr double SSH_STEP = 0.02;
        // The share of room there must be before the rate or the rung goes up.
        constexpr double ROOM = 1.12;
        // Without a moving frame for this long the next one starts a new movement.
        constexpr double PAUSE = 0.4;
        // An answer this late is lost.
        constexpr double LOST = 4.0;
        // The most seconds between two looks at the way, where there was only a queue each time.
        constexpr double MOST_TRIP_EVERY = 40.0;
        // An answer is lost when nothing came or went for this long. Frames never wait as long for a queue.
        constexpr double SILENCE = 1.6;
        // Motion between two fences.
        constexpr double FENCE_EVERY = 2.0;
        // The speed assumed until an answer tells it.
        constexpr double GUESSED_RATE = 3e5;
        // The same for the time an answer may take, slow enough to call none late too early.
        constexpr double PATIENT_RATE = 5e4;
        // The time between frames while nothing answers.
        constexpr double DEAF_PERIOD = 0.1;
        // A queue this long is one, however much the round trip wobbles.
        constexpr double STANDING_QUEUE = 0.05;
        // The least and the most frames whose bytes count for what went through.
        constexpr size_t MIN_FRAMES = 6;
        constexpr size_t MAX_FRAMES = 24;

        // Linux starts a connection again from ten packets after a pause and doubles that each round
        // trip.
        constexpr double TCP_START = 14480.0;
        // The slow start worth avoiding.
        constexpr double SLOW_START = 0.15;

        // The time between two pieces of a resting picture.
        constexpr double PIECE = 0.015;
        constexpr double DEAF_PIECE = 0.05;
        constexpr double MIN_PIECE = 1500.0;
        // The link time a resting picture may have waiting beyond one round trip.
        constexpr double AHEAD = 0.03;
        // What may be on its way before the speed is known.
        constexpr double FIRST_WINDOW = 29000.0;
        // It starts over after a pause of so many seconds, as TCP's does.
        constexpr double WINDOW_KEPT = 1.0;
        // No more pieces while the queue is longer than this.
        constexpr double RESTING_QUEUE = 0.06;

        // How much a better look counts against a higher rate, both as logarithms, and what the present rate
        // has ahead of others.
        constexpr double LOOK_WEIGHT = 0.5;
        constexpr double KEEP = 0.1;
        // How much longer than the period a frame may take before it gets smaller, where that would hardly
        // make it quicker.
        constexpr double SPARE = 1.3;
        // The same for a rate the user set, as a share of the fixed part, which no smaller frame makes shorter.
        constexpr double HELD_SPARE = 0.1;
        // A period for one size is this much longer than its frame, so that it fits when times wobble.
        constexpr double LITTLE_ROOM = 1.03;
        // A frame is clearly quicker or slower than expected from this share of its time on.
        constexpr double CLEAR = 0.3;
        // On a line with more jitter than this a late frame proves nothing about the terminal.
        constexpr double CALM = 0.005;
        // So many quick pairs in a row show that a terminal does nothing after its answer. One can be luck.
        constexpr int QUICK_PAIRS = 3;
        // The seconds between two frames that go out as a pair, and the most.
        constexpr double PAIR_EVERY = 1.0;
        constexpr double MOST_PAIR_EVERY = 4.0;
        // A frame of more times the fixed part is slow because of its bytes, and fewer would help.
        constexpr double MOST_FIXED = 2.5;
        // The most times the bytes of the last frame a larger one may have.
        constexpr double MOST_GROWTH = 4.0;
        // Two comparisons of sizes agree when their fixed parts differ by less than this share of a frame, and
        // what the first one left open.
        constexpr double UNSURE = 0.3;
        // The seconds a byte takes at least.
        constexpr double FASTEST = 1e-9;

        // A frame rate and how good its motion must look to be worth it.
        struct Step
        {
            double fps;
            double look;
        };
        constexpr Step STEPS[] = { { 120, 0.5 }, { 60, 0.35 }, { 40, 0.25 }, { 30, 0.13 }, { 24, 0.05 }, { 17, 0 } };

        double first_at(const auto &samples)
        {
            return samples.front().at;
        }
    } // namespace

    Governor::Governor(std::span<const Rung> rungs, int first, Clock::time_point now)
        : m_origin(now), m_rungs(rungs.begin(), rungs.end()), m_first(first), m_rung(first)
    {
        m_allowed.highest = static_cast<int>(m_rungs.size()) - 1;
    }

    void Governor::set_rungs(std::span<const Rung> rungs)
    {
        m_first = same_look(m_rungs, m_first, rungs);
        m_rung = same_look(m_rungs, m_rung, rungs);
        m_rungs.assign(rungs.begin(), rungs.end());
        m_allowed = { .lowest = 0, .highest = static_cast<int>(m_rungs.size()) - 1 };
        m_good = 0;
    }

    double Governor::since_start(Clock::time_point time) const
    {
        return Seconds(time - m_origin).count();
    }

    Governor::Clock::time_point Governor::at(double seconds) const
    {
        return m_origin + std::chrono::duration_cast<Clock::duration>(Seconds(seconds));
    }

    bool Governor::knows_round_trip() const noexcept
    {
        return m_round_trip < UNKNOWN;
    }

    Governor::Seconds Governor::link_time(double bytes) const noexcept
    {
        return Seconds(bytes / (m_rate > 0 ? m_rate : GUESSED_RATE));
    }

    Governor::Seconds Governor::frame_time(double bytes) const noexcept
    {
        return Seconds(m_fixed) + link_time(bytes);
    }

    Governor::Seconds Governor::longest_time(double bytes) const noexcept
    {
        return frame_time(bytes) + Seconds(m_time.spread(bytes));
    }

    Governor::State Governor::state() const noexcept
    {
        return { .rate = m_rate, .fixed = m_fixed, .round_trip = m_round_trip, .queue = m_queue, .cold = m_cold > 0 };
    }

    // ---- Moving frames

    double Governor::frame_time(int rung, double rate) const
    {
        return m_fixed + (m_full * cost(rung) / rate);
    }

    bool Governor::carries(double cost, Clock::time_point time) const
    {
        const double rate = m_rate * room(since_start(time));
        return !m_deaf && m_cold <= 0 && rate > 0 && m_fixed + (m_full * cost / rate) <= m_period;
    }

    // The best rung that fits into the period.
    int Governor::best_rung(double period, double rate) const
    {
        int best = m_allowed.lowest;
        for (int index = m_allowed.lowest; index <= m_allowed.highest; index++)
        {
            if (frame_time(index, rate) <= period)
            {
                best = index;
            }
        }
        return best;
    }

    // A size far enough from the reference to see what one gains. A small reference says little about
    // the bytes, so from there it goes up.
    int Governor::telling_rung() const
    {
        const double reference = m_time.reference();
        const auto bytes = [&](int index) { return m_full * cost(index); };
        int size = m_allowed.highest;
        // Where the fixed part is most of the time a smaller one says nothing about the bytes either. After
        // the first frame both are half of it.
        const bool up = m_fixed * m_rate > 1.01 * reference && bytes(m_allowed.highest) > reference * 1.5;
        if (!up && reference * 4 > bytes(m_allowed.highest) && bytes(m_allowed.lowest) * 2 <= reference)
        {
            while (bytes(size) * 2 > reference)
            {
                size--;
            }
            return size;
        }
        while (size > m_allowed.lowest && bytes(size - 1) >= reference * 4)
        {
            size--;
        }
        return size;
    }

    // The next size on the way to `wanted`, one better at least. A size never seen may take far longer than
    // expected, so what is not known yet counts too.
    int Governor::grown(int from, int wanted) const
    {
        const double most = SPARE * std::max(m_period, frame_time(from, m_rate));
        while (wanted > from + 1 && cost(wanted) > MOST_GROWTH * cost(from))
        {
            wanted--;
        }
        while (wanted > from + 2 && frame_time(wanted, m_rate) + m_time.spread(m_full * cost(wanted)) > most)
        {
            wanted--;
        }
        return wanted;
    }

    // The rate motion gets where nothing holds it back.
    double Governor::goal() const noexcept
    {
        return m_target > 0 ? m_target : m_top;
    }

    bool Governor::holds_target() const noexcept
    {
        return m_period * m_target > 0 && m_period * m_target < 1 + 1e-6;
    }

    int Governor::rung(Clock::time_point time, RungRange allowed)
    {
        const double now = since_start(time);
        m_allowed = allowed;
        const auto choose = [this](int rung) { return m_rung = std::clamp(rung, m_allowed.lowest, m_allowed.highest); };
        if (m_deaf)
        {
            m_period = DEAF_PERIOD;
            return choose(m_rung);
        }
        if (m_rate <= 0)
        {
            return choose(m_first);
        }
        const bool fresh = now - m_moved > PAUSE;
        if (fresh && m_open.empty())
        {
            m_delays.clear();
            m_queue = 0;
        }
        const double rate = m_rate * room(now);
        choose_period(fresh, rate);
        const int wanted = grown(m_rung, best_rung(m_period, rate));
        if (fresh)
        {
            m_rung = wanted;
        }
        slow_start(now, fresh, wanted);
        if (m_cold > 0)
        {
            m_good = 0;
            return choose(m_rung);
        }
        // Where the best picture is quick enough there is nothing to find out.
        if (m_time.known() && !m_time.tells_parts() && frame_time(m_allowed.highest, m_rate) * goal() > 1 &&
            lateness(now) < STANDING_QUEUE)
        {
            m_good = 0;
            return choose(grown(m_rung, telling_rung()));
        }
        if (fresh)
        {
            m_good = 0;
            return choose(m_rung);
        }
        if (wanted < m_rung)
        {
            m_good = 0;
            const double takes = frame_time(m_rung, rate);
            // Without a queue a frame a little too slow only makes the rate a little lower. A queue has to
            // go, and only the part that follows the bytes gets shorter.
            const double spare = lateness(now) < SSH_STEP ? 1 : m_fixed / takes;
            const double most = 1 + (holds_target() ? HELD_SPARE * m_fixed / takes : (SPARE - 1) * spare);
            return choose(takes > most * m_period ? wanted : m_rung);
        }
        if (wanted == m_rung || frame_time(m_rung + 1, rate / ROOM) > m_period)
        {
            m_good = 0;
            return choose(m_rung);
        }
        if (++m_good < 3)
        {
            return choose(m_rung);
        }
        m_good = 0;
        return choose(wanted);
    }

    // Holds a frame below what TCP can send at once after a pause. One that needs few doublings, or
    // has a short way, is not worth a rough start.
    void Governor::slow_start(double now, bool fresh, int wanted)
    {
        const double wanted_bytes = m_full * cost(wanted);
        if (fresh && now - m_sent > PAUSE && knows_round_trip())
        {
            const double growth = wanted_bytes / TCP_START * std::max(1.0, m_round_trip / m_period);
            if (m_round_trip * std::log2(std::max(1.0, growth)) > SLOW_START)
            {
                m_cold = now;
            }
        }
        if (m_cold <= 0)
        {
            return;
        }
        const double doublings = std::floor((now - m_cold) / m_round_trip);
        const double most = TCP_START * std::pow(2.0, doublings) * std::min(1.0, m_period / m_round_trip);
        m_rung = wanted;
        if (most > wanted_bytes)
        {
            m_cold = 0;
            m_good = 0;
            return;
        }
        while (m_rung > m_allowed.lowest && m_full * cost(m_rung) > most)
        {
            m_rung--;
        }
    }

    // The rate goes first: the highest whose rung still looks good enough.
    double Governor::wanted_period(bool fresh, double rate) const
    {
        const double best_look = m_rungs.at(static_cast<size_t>(m_allowed.highest)).look;
        const auto good = [&](double fps, double look)
        {
            const double need = fresh || 1 / fps >= m_period - 1e-6 ? 1 : ROOM;
            const int rung = best_rung(1 / fps, rate / need);
            return m_rungs.at(static_cast<size_t>(rung)).look >= std::min(look, best_look);
        };
        // The cap is a rate too. It needs what the next listed one above it does.
        const auto *const below = std::ranges::find_if(STEPS, [&](const Step &step) { return step.fps < m_top - 1; });
        const double top_look = below == std::begin(STEPS) ? STEPS[0].look : std::prev(below)->look;
        if (good(m_top, top_look))
        {
            return 1 / m_top;
        }
        const auto *const fits = std::find_if(
            below, std::end(STEPS),
            [&](const Step &step) { return 1 / step.fps > m_fixed && good(step.fps, step.look); }
        );
        if (fits != std::end(STEPS))
        {
            return 1 / fits->fps;
        }
        return std::max(1 / std::min(17.0, m_top), m_fixed / 0.85);
    }

    // In a terminal that needs long for any picture a rougher one gains little speed. So a slower rate
    // stands where its picture is better by more than the motion loses.
    double Governor::worthwhile_period(double period, double rate) const
    {
        const auto worth = [&](double candidate)
        {
            const int rung = best_rung(candidate, rate);
            const double look = m_rungs.at(static_cast<size_t>(rung)).look;
            const double takes = std::max(candidate, frame_time(rung, rate));
            const double stays = std::abs(candidate - m_period) < 1e-6 ? KEEP : 0.0;
            return (LOOK_WEIGHT * std::log(look)) - std::log(takes) + stays;
        };
        double best = period;
        const auto consider = [&](double candidate)
        {
            if (candidate > period && worth(candidate) > worth(best))
            {
                best = candidate;
            }
        };
        for (const Step &step : STEPS)
        {
            consider(1 / step.fps);
        }
        // The best picture may just miss one of those. Slower than all of them only where the fixed part is to blame.
        const double full = frame_time(m_allowed.highest, rate) * LITTLE_ROOM;
        if (full * std::rbegin(STEPS)->fps < 1 || full < MOST_FIXED * m_fixed)
        {
            consider(full);
        }
        return best;
    }

    void Governor::choose_period(bool fresh, double rate)
    {
        if (m_target > 0)
        {
            // Where even the smallest picture misses the target by far, rough ones gain nothing.
            const double lowest = frame_time(m_allowed.lowest, m_rate);
            const bool missed = m_known && lowest * m_target > (holds_target() ? SPARE : 1);
            m_period = missed ? worthwhile_period(lowest, m_rate) : 1 / m_target;
            return;
        }
        const double wanted = worthwhile_period(wanted_period(fresh, rate), rate);
        const bool slower = wanted > m_period + 1e-6;
        const bool faster = wanted < m_period - 1e-6;
        m_slower = slower && !fresh ? m_slower + 1 : 0;
        m_faster = faster && !fresh ? m_faster + 1 : 0;
        const bool nothing_fits = slower && frame_time(m_allowed.lowest, m_rate) > m_period;
        if (fresh || nothing_fits || m_slower >= 3 || m_faster >= 12)
        {
            m_period = wanted;
            m_slower = 0;
            m_faster = 0;
        }
    }

    void Governor::sent_probe(Clock::time_point now)
    {
        ask(since_start(now), 4, Kind::Probe);
    }

    void Governor::sent_frame(Clock::time_point start_time, Clock::time_point time, size_t bytes, int rung, double cost)
    {
        const double start = since_start(start_time);
        const double now = since_start(time);
        const auto load = static_cast<double>(bytes);
        m_rung = rung;
        m_full = load / cost;
        ask(now, load, Kind::Frame);
        m_sent = now;
        m_moved = now;
        m_started = start;
        m_window = 0;

        double wait = std::max(DEAF_PERIOD, load / GUESSED_RATE);
        if (m_deaf)
        {
            wait = DEAF_PERIOD;
        }
        else if (m_rate > 0)
        {
            // A longer wait catches up. ssh's steps can pass for a queue, so there it only makes up for what a
            // rougher picture would hardly help.
            const double takes = m_fixed + (load / (m_rate * room(now)));
            const double behind = 0.5 * std::clamp(lateness(now), 0.0, m_period) * (steps() ? m_fixed / takes : 1);
            wait = std::max(m_period, takes) + behind;
        }
        // A frame a little late keeps to the grid, so that motion stays even.
        if (start - m_next > m_period * 0.4 || m_next <= 0)
        {
            m_next = start;
        }
        // Frames that did not wait for their turn, as during a resize, must not add up.
        m_next = std::min(m_next, start + m_period) + wait;
        const double late = std::max({ overdue(now), m_queue, waited(now) });
        if (!m_deaf && late > (m_known ? 0.35 : 0.08))
        {
            m_next = std::max(m_next, now + std::clamp(late * 0.6, 0.25, 1.5));
        }
        // A frame right behind this one shows whether the terminal still works after its answer.
        if (m_pair)
        {
            m_pair = false;
            m_pair_at = now + m_pair_every;
            m_paired = true;
            m_next = now;
        }
        // The last answer ends the wait.
        if (drains())
        {
            m_next = std::max(m_next, now + LOST);
        }
    }

    // ---- A resting picture. What is on its way has a limit, since the next movement waits for it.

    // The time for a round trip, with the least that ssh adds.
    double Governor::way() const
    {
        return knows_round_trip() ? std::max(m_round_trip, SSH_STEP) : 0.1;
    }

    // A quarter faster than one window per round trip, so the pauses between pieces cost no speed.
    double Governor::pace() const
    {
        return std::max(m_rate > 0 ? m_rate : GUESSED_RATE, 1.25 * m_window / way());
    }

    // What keeps the link busy without a long queue. A jittery line can be misread as far too slow,
    // so it gets a floor.
    double Governor::window_limit() const
    {
        const double extra = std::max(0.0, m_jitter - SSH_STEP);
        return std::max(m_jitter > SSH_STEP ? FIRST_WINDOW : 0.0, m_rate * (way() + AHEAD + (2 * extra)));
    }

    size_t Governor::piece(Clock::time_point time)
    {
        const double now = since_start(time);
        m_next_piece = now + PIECE;
        // Without a piece no question goes out, whose fence would notice it.
        if (!m_open.empty() && overdue(now) > LOST)
        {
            give_up();
        }
        if (m_open.empty())
        {
            m_queue = 0;
            m_delays.clear();
        }
        if (m_deaf)
        {
            m_next_piece = now + DEAF_PIECE;
            return static_cast<size_t>(std::max(MIN_PIECE, (m_rate > 0 ? m_rate : GUESSED_RATE) * DEAF_PIECE));
        }
        if (m_window <= 0 || (m_open.empty() && now - m_sent > WINDOW_KEPT))
        {
            m_window = m_unsure ? std::max(FIRST_WINDOW, 0.5 * m_rate * way()) : window_limit();
        }
        const double open = std::accumulate(
            m_open.begin(), m_open.end(), 0.0, [](double sum, const Question &question) { return sum + question.load; }
        );
        if (std::max(m_queue, overdue(now)) > RESTING_QUEUE || open >= m_window)
        {
            return 0;
        }
        return static_cast<size_t>(std::max(MIN_PIECE, std::min(m_window - open, pace() * PIECE)));
    }

    void Governor::sent_piece(Clock::time_point time, size_t bytes, bool last)
    {
        const double now = since_start(time);
        const auto load = static_cast<double>(bytes);
        ask(now, load, last ? Kind::LastPiece : Kind::Piece);
        m_sent = now;
        if (last)
        {
            // The next step of the same picture need not feel its way from the start again.
            m_window *= 0.5;
        }
        m_next_piece = now + std::max(PIECE, load / pace());
    }

    Governor::Clock::time_point Governor::next_piece() const
    {
        return m_open.empty() ? m_origin : at(m_next_piece);
    }

    // ---- Fences. Status answers have no name, so one lost answer would shift all later ones. A
    // fence's answer settles everything asked before it.

    std::optional<Fence> Governor::wants_fence(Clock::time_point time, bool behind_last_piece)
    {
        const double now = since_start(time);
        if (!m_open.empty() && overdue(now) > LOST)
        {
            give_up();
            return m_fenceless ? std::nullopt : std::optional(m_fence);
        }
        // Without a fence nothing else settles a lost answer, which shifts the later ones.
        if ((m_fenceless || drains()) && !m_open.empty() &&
            std::min({ now - m_sent, now - m_answer, overdue(now) }) > SILENCE)
        {
            // While the line empties each frame waits for an answer, which one that went silent never gives.
            if (drains())
            {
                give_up();
            }
            else
            {
                drop_open();
            }
        }
        const double every = m_deaf ? LOST : FENCE_EVERY;
        // Only one is ever on its way, else a lost one would shift the later ones. Before the line empties one
        // settles what was lost, and the question after that goes out alone.
        const bool first = m_drain && m_fence_sent < m_drain_at;
        const bool due = behind_last_piece || (m_rate > 0 && !drains() && (first || now - m_fence_sent > every));
        return !m_fenceless && !m_fence_open && due ? std::optional(m_fence) : std::nullopt;
    }

    // The fence is out, and the line is left to empty.
    bool Governor::drains() const noexcept
    {
        return m_drain && !m_deaf && (m_fenceless || m_fence_sent >= m_drain_at);
    }

    void Governor::give_up()
    {
        // Nothing came since the last time either: stop measuring until something does.
        m_deaf = m_deaf || m_gave_up;
        m_gave_up = true;
        drop_open();
        m_fence_sent = -std::numeric_limits<double>::infinity(); // so the next question gets one
        m_frames.clear();
    }

    // A fence that is still open may be answered late, so the next one asks the other question.
    void Governor::drop_open()
    {
        m_open.clear();
        const bool was_open = std::exchange(m_fence_open, false);
        if (was_open)
        {
            m_fence = m_fence == Fence::DeviceAttributes ? Fence::SecondaryDeviceAttributes : Fence::DeviceAttributes;
        }
        m_delays.clear();
        m_queue = 0;
        m_link_free = 0;
    }

    void Governor::forget_answers()
    {
        drop_open();
        m_pieces.clear();
        m_queued_pieces.clear();
        m_window = 0;
    }

    void Governor::sent_fence(Clock::time_point time)
    {
        const double now = since_start(time);
        ask(now, 3, Kind::Fence);
        m_fence_sent = now;
        m_fence_open = true;
    }

    void Governor::fence_answered(Clock::time_point time, Fence which)
    {
        if (which != m_fence || !m_fence_open)
        {
            return;
        }
        m_gave_up = false;
        m_deaf = false;
        m_fence_open = false;
        while (!m_open.empty())
        {
            const Kind kind = m_open.front().kind;
            m_open.pop_front();
            if (kind == Kind::Fence)
            {
                break;
            }
        }
        m_answer = since_start(time);
    }

    // ---- Answers

    double Governor::expected(double load, Kind kind) const
    {
        const double fixed = kind == Kind::Frame ? m_fixed : 0;
        return fixed + (load / (m_rate > 0 ? m_rate : PATIENT_RATE));
    }

    void Governor::ask(double now, double load, Kind kind)
    {
        // A large picture takes its time and is not late before that.
        m_link_free = std::max(m_link_free, now) + expected(load, kind);
        m_open.push_back({ .at = now,
                           .load = load,
                           .kind = kind,
                           .alone = m_open.empty(),
                           .due = m_link_free + (knows_round_trip() ? m_round_trip : 1),
                           .cold = m_cold > 0,
                           .paired = kind == Kind::Frame && std::exchange(m_paired, false) });
    }

    // What is still on its way follows the answer that just came, at the speed known now.
    void Governor::expect(double now)
    {
        const double trip = knows_round_trip() ? m_round_trip : 1;
        m_link_free = now - trip;
        for (Question &question : m_open)
        {
            m_link_free = std::max(m_link_free, question.at) + expected(question.load, question.kind);
            question.due = m_link_free + trip;
        }
    }

    // How long the oldest answer is overdue.
    double Governor::overdue(double now) const
    {
        return m_open.empty() ? 0 : std::max(0.0, now - m_open.front().due - SSH_STEP);
    }

    // How much longer than on an empty line the oldest question has waited. The queue is at least
    // that long, which shows before any answer.
    double Governor::waited(double now) const
    {
        if (m_open.empty() || m_rate <= 0 || !knows_round_trip())
        {
            return 0;
        }
        const Question &oldest = m_open.front();
        return now - oldest.at - m_round_trip - m_fixed - (oldest.load / m_rate) - m_jitter - SSH_STEP;
    }

    double Governor::lateness(double now) const
    {
        return std::max({ m_queue - SSH_STEP, overdue(now), waited(now) });
    }

    // The share of the speed to use, under 1 while the queue is longer than it should be.
    double Governor::room(double now) const
    {
        return std::clamp(1 - ((lateness(now) - 0.05) / 0.3), 0.25, 1.0);
    }

    // Whether answers come in ssh's steps. A frame can then have been quicker or slower than it seems.
    bool Governor::steps() const noexcept
    {
        return m_off_step < 0.15 * SSH_STEP;
    }

    void Governor::answered(Clock::time_point time)
    {
        // It belongs to a question that was given up, or the fence itself was lost. The fence stays
        // as overdue as it is.
        if (m_open.empty() || m_open.front().kind == Kind::Fence)
        {
            return;
        }
        const double now = since_start(time);
        m_gave_up = false;
        m_deaf = false;
        const double gap = now - m_answer;
        if (gap > 0.1 * SSH_STEP)
        {
            m_off_step += 0.1 * (std::abs(gap - (SSH_STEP * std::round(gap / SSH_STEP))) - m_off_step);
        }
        const Question question = m_open.front();
        m_open.pop_front();
        switch (question.kind)
        {
        case Kind::Probe:
            probe_done(question, now);
            break;
        case Kind::Frame:
            frame_done(question, now);
            break;
        case Kind::Piece:
        case Kind::LastPiece:
            if (question.kind == Kind::Piece)
            {
                learn_round_trip(question, now);
                piece_done(question, now);
            }
            m_frame_answer = now;
            if (m_picture <= 0)
            {
                m_picture_from = question.at;
            }
            m_picture += question.load;
            if (question.kind == Kind::LastPiece)
            {
                last_piece_done(now);
            }
            break;
        case Kind::Fence:
            break;
        }
        m_answer = now;

        // After a stall answers come in a bunch and look like a fast link, so there the speed at most
        // doubles in half a second. A steady line has no such bunches.
        if (now - m_rate_before_at > 0.5 || m_jitter < SSH_STEP || m_rate_before <= 0)
        {
            m_rate_before = m_rate;
            m_rate_before_at = now;
        }
        m_rate = std::min(m_rate, 2 * m_rate_before);
        expect(now);
        // Everything has arrived, so a frame that was expected to take longer holds nothing back.
        if (m_open.empty() && m_next > now)
        {
            m_next = std::max(now, std::min(m_next, m_started + m_period));
        }
    }

    void Governor::probe_done(const Question &question, double now)
    {
        learn_round_trip(question, now);
        learn_queue(now, now - question.at - m_round_trip, question.due);
        m_probe_behind = now - m_frame_answer < 0.002;
        m_probe_answer = now;
        m_probe_sent = question.at;
    }

    // The way there and back without a queue. A question alone on the line measures it anew, so it
    // follows a change of route.
    void Governor::learn_round_trip(const Question &question, double now)
    {
        const double trip = now - question.at;
        const double carried = question.kind == Kind::Piece && m_rate > 0 ? question.load / m_rate : 0;
        const double empty = std::max(trip - carried, 0.0);
        if (question.alone && question.kind == Kind::Probe)
        {
            if (m_drain)
            {
                // Only a queue was there, so the next look can wait longer.
                m_trip_every =
                    empty > m_round_trip + SSH_STEP ? TRIP_EVERY : std::min(2 * m_trip_every, MOST_TRIP_EVERY);
            }
            m_round_trip = empty;
            m_drain = false;
        }
        else if (question.alone)
        {
            m_round_trip = std::max(std::min(m_round_trip, trip), std::min(empty, trip));
        }
        else
        {
            m_round_trip = std::min(m_round_trip, trip);
        }
        m_shortest_trip = std::min(m_shortest_trip, trip);
        if (now - m_shortest_from > m_trip_every)
        {
            // The way got longer or something always waits. A question alone on the line tells which.
            m_drain = m_shortest_from > 0 && m_shortest_trip > m_round_trip + SSH_STEP;
            m_drain_at = now;
            m_shortest_trip = trip;
            m_shortest_from = now;
        }
    }

    // A queue makes every trip longer, a jittery line only some, so the shortest of the last five
    // counts.
    void Governor::learn_queue(double now, double queue, double due)
    {
        m_delays.push_back({ .at = now, .queue = std::max(0.0, queue) });
        while (m_delays.size() > 5 || (m_delays.size() > 1 && now - first_at(m_delays) > 0.35))
        {
            m_delays.pop_front();
        }
        // A queue that grows or shrinks as expected is no jitter.
        if (m_rate > 0)
        {
            const double off = now - due;
            m_jitter += 0.1 * (std::abs(off - m_last_off.value_or(off)) - m_jitter);
            m_last_off = off;
        }
        m_queue = std::max(0.0, std::ranges::min(m_delays, {}, &Delay::queue).queue - m_jitter);
    }

    // The time a frame took on the link and in the terminal.
    double Governor::frame_took(const Question &question, double now) const
    {
        // It counts from the probe's answer on. Right behind the frame before it the probe only waited
        // for that one, and this frame stood ready behind it.
        const double ready = m_probe_behind && knows_round_trip() ? question.at + m_round_trip
                                                                  : m_probe_answer + (question.at - m_probe_sent);
        const double from_probe = now - std::max(m_answer, ready);
        // When ssh packed the probe with the frame, both answers come together and only the way there
        // and back is left to compare with. A wait for ssh's next step is in there too, half a step on
        // average.
        const double sent = question.at + (knows_round_trip() ? m_round_trip : 0);
        const double from_sending = now - std::max(m_frame_answer, sent);
        const bool packed = from_sending > from_probe + (1.25 * SSH_STEP);
        return std::max(packed ? from_sending - (SSH_STEP / 2) : from_probe, 0.0);
    }

    // A terminal can answer first and draw then. Only a frame right behind another shows all of its work, so
    // once those take longer, the quick answers to the others do not count.
    bool Governor::only_answered(double load, double took, double gap, bool paired, double now)
    {
        if (m_rate <= 0 || !m_time.tells_parts() || !knows_round_trip())
        {
            return false;
        }
        const double usual = m_fixed + (load / m_rate);
        const double clear = (CLEAR * usual) + m_time.noise();
        const bool slower = took > usual + clear;
        if (!m_draws_after)
        {
            if (slower && gap < 0 && m_jitter < CALM)
            {
                m_draws_after = true;
                m_pair_at = now + m_pair_every;
            }
            return false;
        }
        if (paired)
        {
            // Right behind another it waits for the drawing, if there is any, and else takes what the spaced ones do.
            // Where this computer needs as long as the drawing, the two are the same and it may as well end.
            const double waits = usual - std::max(gap, 0.0);
            const double alone = m_spaced * usual;
            const bool fast = waits <= alone + m_time.noise() || took < (waits + alone) / 2;
            m_quick_pairs = fast ? m_quick_pairs + 1 : 0;
            m_pair_every = fast ? PAIR_EVERY : std::min(2 * m_pair_every, MOST_PAIR_EVERY);
        }
        if (m_quick_pairs >= QUICK_PAIRS)
        {
            m_quick_pairs = 0;
            m_draws_after = false;
            return false;
        }
        if (slower || gap < 0)
        {
            return false;
        }
        m_pair = m_pair || (took < usual - clear && now > m_pair_at);
        if (!paired)
        {
            m_spaced += 0.2 * ((took / usual) - m_spaced);
        }
        return true;
    }

    void Governor::frame_done(const Question &question, double now)
    {
        const double took = frame_took(question, now);
        // From the answer before until it arrived, negative when it had to wait.
        const double gap = question.at + m_round_trip - m_frame_answer;
        m_frame_answer = now;
        // Held small after a pause, so on a calm line it says nothing about the speed. TCP's first round trips
        // can be in its time too, which must not pass for a slow terminal.
        if (question.cold && m_rate > 0 && m_jitter < SSH_STEP / 2)
        {
            const double extra = took - m_fixed - (question.load / m_rate);
            const bool small = question.load < 0.25 * SSH_STEP * m_rate;
            if (small || (extra > 0 && extra < 2 * m_round_trip))
            {
                return;
            }
        }
        if (only_answered(question.load, took, gap, question.paired, now))
        {
            return;
        }
        m_frames.push_back({ .load = question.load, .at = now });
        while (m_frames.size() > MIN_FRAMES && (now - first_at(m_frames) > 0.45 || m_frames.size() > MAX_FRAMES))
        {
            m_frames.pop_front();
        }
        learn_frame(question.load, took, now);
    }

    void Governor::learn_frame(double load, double took, double now)
    {
        // On a jittery line every frame's time holds some of the jitter, which is not the link's speed. The
        // times of the frames themselves wobble then too, while a single stall only looks like jitter.
        const double jitter = std::min(m_jitter, 2 * m_time.noise());
        const bool first = !m_time.known();
        m_time.learn(
            load, std::max(0.0, took - (0.7 * std::max(0.0, jitter - SSH_STEP))), steps() ? 0.4 * SSH_STEP : 0
        );
        m_fixed = m_time.fixed();
        const auto count = static_cast<double>(m_frames.size());
        const double span = now - first_at(m_frames);
        // The first answers can come together, as after a lost packet, which must not pass for a fast line.
        const double least = first ? 0.5 * std::min(SSH_STEP, m_round_trip) / load : FASTEST;
        m_rate = 1 / std::max(m_time.per_byte(), least);
        // What went through in the time left beside the fixed parts is a lower limit. The fixed part counts
        // as short as it may be, else a wrong one would leave no time and so prove itself.
        const double fixed = std::max(0.0, m_fixed - (2 * m_time.spread(0)));
        const double left = span + SSH_STEP - ((count - 1) * fixed);
        if (span > 0.3 && left > 0.1 * span)
        {
            const double sum = std::accumulate(
                m_frames.begin() + 1, m_frames.end(), 0.0,
                [](double all, const Sample &frame) { return all + frame.load; }
            );
            const double through = sum / left;
            if (through > m_rate)
            {
                m_rate = through;
                m_time.set_per_byte(1 / through);
            }
        }
        m_known = m_known || m_time.tells_parts();
        // A comparison can be wrong. Blaming the bytes changes the size, which soon tells. Blaming the fixed part
        // keeps the size, so a second one has to agree, where a smaller picture might bring a better rate.
        if (!m_time.tells_parts())
        {
            m_comparing = true;
        }
        else if (m_comparing)
        {
            m_comparing = false;
            // Two small pictures can agree and still leave open what a large one takes.
            m_agreed = std::abs(m_fixed - m_told_fixed) < (UNSURE * (m_fixed + (load / m_rate))) + m_told_spread &&
                       m_time.spread(m_full) < UNSURE * (m_fixed + (m_full / m_rate));
            m_told_fixed = m_fixed;
            m_told_spread = m_time.spread(0);
            m_told_at = now;
            m_ask_again = m_agreed ? ASK_AGAIN : m_ask_again;
        }
        else if (!m_agreed && m_rung != m_allowed.highest && m_period * goal() > 1 + 1e-6 &&
                 now - m_told_at > m_ask_again)
        {
            m_time.tell_again(load);
            m_ask_again *= 2;
        }
        m_unsure = !m_known || m_time.spread(m_full) > 0.5 * (m_fixed + (m_full / m_rate));
    }

    // A picture in pieces showed the speed.
    void Governor::found_rate(double rate)
    {
        m_rate = rate;
        m_time.set_per_byte(1 / rate);
        m_frames.clear();
    }

    void Governor::piece_done(const Question &question, double now)
    {
        const double carried = m_rate > 0 ? question.load / m_rate : 0;
        const double delay = now - question.at - m_round_trip - carried;
        learn_queue(now, delay, question.due);
        // As TCP does it: while nothing waits, what arrived may be on its way once more, so the window
        // doubles each round trip.
        const double waits = delay - m_jitter;
        if (waits < 0.03)
        {
            m_window += question.load * (m_unsure ? 1 : 0.1);
        }
        else if (m_unsure && waits > 0.05)
        {
            m_unsure = false;
            m_window = std::min(m_window, window_limit());
        }

        // The bytes that arrived after the first of the pieces, as a rate.
        const auto through = [now](const std::deque<Sample> &pieces)
        {
            double load = 0;
            for (size_t i = 1; i < pieces.size(); i++)
            {
                load += pieces[i].load;
            }
            return load / (now - first_at(pieces) + SSH_STEP);
        };
        m_pieces.push_back({ .load = question.load, .at = now });
        while (m_pieces.size() > 2 && now - first_at(m_pieces) > 0.15)
        {
            m_pieces.pop_front();
        }
        // Pieces only pass the link, while a frame's bytes are decoded too.
        if (now - first_at(m_pieces) > 0.055 && through(m_pieces) > m_rate)
        {
            found_rate(through(m_pieces));
        }
        // Slower only after a queue stood for longer than any jitter. Without one the pieces show our
        // own speed, not the link's.
        if (m_queue < SSH_STEP)
        {
            m_queued_pieces.clear();
            return;
        }
        m_queued_pieces.push_back({ .load = question.load, .at = now });
        if (now - first_at(m_queued_pieces) < 0.4)
        {
            return;
        }
        if (through(m_queued_pieces) < 0.85 * m_rate)
        {
            found_rate(through(m_queued_pieces));
            m_window = std::min(m_window, window_limit());
        }
        m_queued_pieces.clear();
    }

    void Governor::last_piece_done(double now)
    {
        // The time covers decoding all of it, so the link is at least this fast.
        const double least = m_picture / std::max(now - m_picture_from, 1e-3);
        if (m_unsure && least > m_rate)
        {
            found_rate(least);
        }
        m_picture = 0;
        m_picture_from = 0;
        m_delays.clear();
        m_queue = 0;
        m_pieces.clear();
        m_queued_pieces.clear();
    }
} // namespace output
