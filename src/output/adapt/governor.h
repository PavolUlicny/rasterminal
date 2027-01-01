#pragma once

// Picks when moving frames go out and how good they are, from the times at which the terminal
// answers questions sent with them. It never waits for an answer. No I/O and no clock of its own.

#include "src/output/adapt/frame_time.h"
#include "src/output/rung.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <vector>

namespace output
{
    struct RungRange
    {
        int lowest = 0;
        int highest = 0;
    };

    // Questions of another kind than the status request, answered in order with it. Two, so that a
    // late answer to one that was given up is not taken for the next.
    enum class Fence : uint8_t
    {
        DeviceAttributes,          // DA1
        SecondaryDeviceAttributes, // DA2
    };

    class Governor
    {
      public:
        using Clock = std::chrono::steady_clock;
        using Seconds = std::chrono::duration<double>;

        // `first` is the rung until an answer tells the speed.
        Governor(std::span<const Rung> rungs, int first, Clock::time_point now);
        // Another list, as for a window of another size. What is known about the link stays.
        void set_rungs(std::span<const Rung> rungs);

        // The cap for the frame rate.
        void set_top(double fps) noexcept { m_top = fps; }
        // For a terminal that answers nothing but the question itself. A lost answer then shifts the later
        // ones until a pause or until the line empties. Giving up sooner would take late answers for lost
        // ones, and a link that stalls is far more common.
        void set_fenceless() noexcept { m_fenceless = true; }
        // Holds this rate instead of choosing one; nothing chooses again.
        void set_target(std::optional<double> fps) noexcept { m_target = fps.value_or(0.0); }

        // The rung for a frame that starts now.
        [[nodiscard]] int rung(Clock::time_point time, RungRange allowed);
        // When the next moving frame may start.
        [[nodiscard]] Clock::time_point next_frame() const { return at(m_next); }
        [[nodiscard]] Seconds period() const noexcept { return Seconds(m_period); }

        // The status request that goes out on its own before a frame, so that ssh does not pack
        // both together.
        void sent_probe(Clock::time_point now);
        // A frame with the request behind it. Its work began at `start_time`, its bytes went out at `time`.
        // `cost` is that of its picture, the rung's or Rung::all_colors.
        void sent_frame(Clock::time_point start_time, Clock::time_point time, size_t bytes, int rung, double cost);
        // Whether a frame of this cost would arrive within the period.
        [[nodiscard]] bool carries(double cost, Clock::time_point time) const;

        // How many bytes of a resting picture may go out now; 0 while enough is on its way.
        [[nodiscard]] size_t piece(Clock::time_point time);
        void sent_piece(Clock::time_point time, size_t bytes, bool last);
        // When to ask for the next piece. At once when nothing is on its way.
        [[nodiscard]] Clock::time_point next_piece() const;

        // Whether a fence belongs in front of the next frame or piece, or behind the last piece of a
        // resting picture. Gives up on answers that are lost.
        [[nodiscard]] std::optional<Fence> wants_fence(Clock::time_point time, bool behind_last_piece = false);
        void sent_fence(Clock::time_point time);

        // An answer arrived, which can be long before the caller reads it.
        void answered(Clock::time_point time);
        void fence_answered(Clock::time_point time, Fence which);
        // The answers still open will never come, as after a suspend.
        void forget_answers();

        [[nodiscard]] bool waiting() const noexcept { return !m_open.empty(); }
        [[nodiscard]] bool fence_open() const noexcept { return m_fence_open; }
        // The kind of the open or the next one.
        [[nodiscard]] Fence fence() const noexcept { return m_fence; }

        // How long the link and the terminal take for a frame of this size.
        [[nodiscard]] Seconds frame_time(double bytes) const noexcept;
        [[nodiscard]] Seconds link_time(double bytes) const noexcept;
        // The same as frame_time(), with as much more as it may be off.
        [[nodiscard]] Seconds longest_time(double bytes) const noexcept;
        // The size of a frame at the best rung, from the last frame's; 0 before the first.
        [[nodiscard]] double full_bytes() const noexcept { return m_full; }
        // The picture has `share` times as many pixels as before.
        void rescale(double share) noexcept { m_full *= share; }
        [[nodiscard]] bool knows_speed() const noexcept { return m_rate > 0; }
        // Nothing answers any more.
        [[nodiscard]] bool deaf() const noexcept { return m_deaf; }

        // For the log.
        struct State
        {
            double rate = 0.0;       // bytes a second
            double fixed = 0.0;      // seconds a frame costs whatever its size
            double round_trip = 0.0; // seconds, a large number while unknown
            double queue = 0.0;      // seconds
            bool cold = false;       // held small after a pause
        };
        [[nodiscard]] State state() const noexcept;

      private:
        enum class Kind : uint8_t
        {
            Probe,
            Frame,
            Piece,
            LastPiece,
            Fence,
        };

        // Times are seconds since the governor was made.
        struct Question
        {
            double at = 0.0;
            double load = 0.0; // bytes
            Kind kind = Kind::Probe;
            bool alone = false;  // nothing else was on its way
            double due = 0.0;    // when the answer should be here
            bool cold = false;   // a frame held small after a pause
            bool paired = false; // right behind the frame before
        };

        struct Sample
        {
            double load = 0.0;
            double took = 0.0;
            double at = 0.0;
        };

        struct Delay
        {
            double at = 0.0;
            double queue = 0.0;
        };

        [[nodiscard]] double since_start(Clock::time_point time) const;
        [[nodiscard]] Clock::time_point at(double seconds) const;

        [[nodiscard]] bool knows_round_trip() const noexcept;
        [[nodiscard]] double cost(int rung) const { return m_rungs.at(static_cast<size_t>(rung)).cost; }
        [[nodiscard]] double frame_time(int rung, double rate) const;
        [[nodiscard]] int best_rung(double period, double rate) const;

        void choose_period(bool fresh, double rate);
        [[nodiscard]] double wanted_period(bool fresh, double rate) const;
        [[nodiscard]] double worthwhile_period(double period, double rate) const;
        [[nodiscard]] int telling_rung() const;
        [[nodiscard]] int grown(int from, int wanted) const;
        [[nodiscard]] double goal() const noexcept;
        [[nodiscard]] bool holds_target() const noexcept;
        void slow_start(double now, bool fresh, int wanted);

        [[nodiscard]] double expected(double load, Kind kind) const;
        void ask(double now, double load, Kind kind);
        void expect(double now);
        [[nodiscard]] bool drains() const noexcept;
        void give_up();
        void drop_open();
        [[nodiscard]] double overdue(double now) const;
        [[nodiscard]] double waited(double now) const;
        [[nodiscard]] double lateness(double now) const;
        [[nodiscard]] double room(double now) const;

        void probe_done(const Question &question, double now);
        void frame_done(const Question &question, double now);
        void piece_done(const Question &question, double now);
        void last_piece_done(double now);
        void learn_round_trip(const Question &question, double now);
        void learn_queue(double now, double queue, double due);
        [[nodiscard]] double frame_took(const Question &question, double now) const;
        bool only_answered(double load, double took, double gap, bool paired, double now);
        void learn_frame(double load, double took, double now);
        void found_rate(double rate);

        [[nodiscard]] bool steps() const noexcept;
        [[nodiscard]] double way() const;
        [[nodiscard]] double pace() const;
        [[nodiscard]] double window_limit() const;

        static constexpr double UNKNOWN = 1e9;
        // Seconds.
        static constexpr double TRIP_EVERY = 5.0;
        static constexpr double ASK_AGAIN = 1.5;

        Clock::time_point m_origin;
        std::vector<Rung> m_rungs;
        RungRange m_allowed;
        int m_first;
        int m_rung;
        double m_top = 60.0;
        double m_target = 0.0; // 0: choose

        double m_rate = 0.0; // bytes a second, 0 while unknown
        double m_fixed = 0.0;
        double m_full = 0.0;
        double m_period = 1.0 / 24.0;
        FrameTime m_time;
        bool m_unsure = true;
        bool m_known = false; // a comparison of sizes has ended
        bool m_comparing = true;
        bool m_agreed = false;          // the last two found the same
        double m_told_at = 0.0;         // when the last one ended
        double m_told_fixed = 0.0;      // what it found
        double m_told_spread = 0.0;     // and how far that can be off
        double m_ask_again = ASK_AGAIN; // seconds from there to the next, until two agree

        bool m_draws_after = false; // the terminal still works after its answer
        bool m_pair = false;        // the next frame goes out right behind this one
        bool m_paired = false;      // it goes out now
        int m_quick_pairs = 0;      // in a row
        double m_spaced = 0.5;      // the share of its usual time a spaced one takes
        double m_pair_at = 0.0;     // not before then
        double m_pair_every = 1.0;  // seconds

        double m_round_trip = UNKNOWN;
        double m_drain_at = 0.0;          // when the line began to empty, for a question alone on it
        double m_trip_every = TRIP_EVERY; // seconds between two looks at the way
        double m_shortest_trip = UNKNOWN; // since m_shortest_from
        double m_shortest_from = 0.0;
        double m_queue = 0.0;
        double m_jitter = 0.0;
        double m_off_step = 0.005;        // how far answers are from ssh's steps, a quarter of one by chance
        std::optional<double> m_last_off; // how far the last answer was from when it was due
        std::deque<Delay> m_delays;

        std::deque<Question> m_open; // asked and not answered, oldest first
        std::deque<Sample> m_frames;
        double m_link_free = 0.0; // when everything sent so far should have gone through
        double m_rate_before = 0.0;
        double m_rate_before_at = 0.0;

        double m_moved = -9.0; // the last moving frame
        double m_sent = -9.0;  // the last frame or piece
        double m_started = 0.0;
        double m_next = 0.0;
        double m_cold = 0.0; // when a movement began that TCP has to start slowly for, 0: none

        double m_answer = 0.0;       // the last answer
        double m_frame_answer = 0.0; // the last to a frame or piece
        double m_probe_answer = 0.0;
        double m_probe_sent = 0.0;
        bool m_probe_behind = false; // the last probe waited for the frame before it
        bool m_drain = false;        // the line has to empty

        double m_fence_sent = 0.0;
        bool m_fence_open = false;
        bool m_fenceless = false;
        Fence m_fence = Fence::DeviceAttributes;
        bool m_gave_up = false;
        bool m_deaf = false;

        double m_window = 0.0; // bytes of a resting picture that may be on their way, 0: not chosen yet
        double m_next_piece = 0.0;
        double m_picture = 0.0; // bytes of it that were answered
        double m_picture_from = 0.0;
        std::deque<Sample> m_pieces;
        std::deque<Sample> m_queued_pieces; // while a queue stands

        int m_good = 0; // frames in a row that would allow a better rung
        int m_faster = 0;
        int m_slower = 0;
    };
} // namespace output
