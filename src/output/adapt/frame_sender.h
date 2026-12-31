#pragma once

// Decides what each picture looks like and when its bytes go out: moving frames as good as the link
// and this computer allow, then a resting picture in steps up to the best one. No I/O and no clock
// of its own. The caller renders, writes and passes the answers on.

#include "src/output/adapt/governor.h"
#include "src/output/adapt/in_flight.h"
#include "src/output/adapt/sample_budget.h"
#include "src/output/presenter.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace output
{
    // The question whose answer tells when the terminal has taken what was sent before it.
    enum class Question : uint8_t
    {
        None,             // it answers nothing
        Status,           // CSI 5 n
        DeviceAttributes, // DA1, for a terminal that does not know the other, as the Windows 10 console
    };

    // The kinds of answers that belong to the sender.
    enum class Answer : uint8_t
    {
        Status,
        DeviceAttributes,
        SecondaryDeviceAttributes,
        CursorPosition, // to the last question alone
    };

    class FrameSender
    {
      public:
        using Clock = std::chrono::steady_clock;
        using Seconds = std::chrono::duration<double>;

        struct Options
        {
            Question question = Question::None;
            // Goes in front of every question, for a multiplexer that would answer it at once otherwise.
            std::string_view carrier;
            // The terminal reads the frames from this computer's memory. No link limits them, so only one
            // is on its way at a time, and the terminal's work counts as this computer's.
            bool local = false;
            // The link may be slow, so the first picture is a small one too.
            bool starts_small = false;
            // The environment says so. Otherwise quick answers show that the terminal is on this computer.
            bool over_ssh = false;
            // The worst and the best moving frames, in percent of a rung's look. Unset: every rung.
            std::optional<double> worst;
            std::optional<double> best;
            std::optional<double> target_fps; // held instead of a rate that suits the link
            std::optional<double> max_fps;    // the user's limit, which holds without a link too
            // No single write gets more bytes for each cell of the picture. 0 for no such limit.
            uint32_t most_per_cell = 0;
            // Moving frames get about this many bytes at most, for a link nothing is known about. 0 for
            // no such limit.
            uint32_t most_per_frame = 0;
            std::FILE *log = nullptr; // every decision and answer, for bug reports
        };

        // Where the picture goes and what it is in full.
        struct Picture
        {
            terminal::CellRect area;
            terminal::CellMetrics cell;
            uint32_t supersample = 1; // of the full picture
            bool fixed = false;       // the user asked for that factor
            bool any_factor = true;   // the backend can draw with 1 to MOST_FACTOR at once
        };

        struct Render
        {
            PixelSize size;
            uint32_t supersample = 1;
        };

        // The bytes of one write: `update` inside a synchronized update, `after` behind its end.
        struct Write
        {
            std::string_view update;
            std::string_view after;
        };

        static constexpr uint32_t MOST_FACTOR = 4;

        FrameSender(Presenter &presenter, const Options &options, Clock::time_point now);
        FrameSender(const FrameSender &) = delete;
        FrameSender &operator=(const FrameSender &) = delete;
        FrameSender(FrameSender &&) = delete;
        FrameSender &operator=(FrameSender &&) = delete;
        ~FrameSender() = default;

        // The limit for the frame rate; none: as fast as anything is worth sending.
        void set_top(std::optional<double> fps);

        // ---- Something moved. When the next frame may start, next_motion says how to draw it. Then
        // `ask` goes out on its own, encode_moving gets the image, and its bytes with whatever goes
        // into the same write are followed by `behind`.

        [[nodiscard]] Clock::time_point next_frame() const;
        [[nodiscard]] Render next_motion(Clock::time_point now, const Picture &picture);
        [[nodiscard]] std::string_view ask(Clock::time_point now);
        void encode_moving(const render::Image &image, const Picture &picture, std::string &out);
        [[nodiscard]] std::string_view behind() const;
        // When a finished frame may go out, unless the terminal answers earlier.
        [[nodiscard]] Clock::time_point send_at() const;
        // Right before the write. `work`: what drawing and encoding took, if it was drawn.
        void sent_moving(Clock::time_point start, Clock::time_point now, size_t bytes, std::optional<Seconds> work);

        // ---- Nothing moves. From rest_deadline on: while next_rest names a picture to draw,
        // encode_resting gets it, then next_part gives what may go out now.

        // Nothing to do when empty.
        [[nodiscard]] std::optional<Clock::time_point> rest_deadline() const;
        // Empty while a picture is on its way.
        [[nodiscard]] std::optional<Render> next_rest(Clock::time_point now, const Picture &picture);
        // `drawing`: what drawing it took, if it was drawn.
        void encode_resting(const render::Image &image, const Picture &picture, std::optional<Seconds> drawing);
        // Empty while enough is on its way.
        [[nodiscard]] Write next_part(Clock::time_point now);
        // Whether a picture is on its way in parts.
        [[nodiscard]] bool sending() const noexcept { return m_open; }
        // Gives back the presenter's memory once nothing has moved for a while.
        void free_memory(Clock::time_point now);
        // The resting picture changed without a movement.
        void restart_rest(Clock::time_point now);

        // Appends the bytes that end a picture on its way. Before the screen is cleared or given away.
        void close(std::string &out);
        // The terminal was away.
        void forget_answers();

        void answered(Answer answer, Clock::time_point at);
        // Whether answers are still to come, which would end up in the shell.
        [[nodiscard]] bool waiting() const;
        // What to ask last so that its answer comes after all of them and looks like none of them.
        [[nodiscard]] Answer final_question() const;

        // What is known about the link.
        [[nodiscard]] Governor::State speed() const;
        // How good moving frames look, in percent, while they are below the best.
        [[nodiscard]] std::optional<int> quality() const;

      private:
        // What is on screen, or would be once everything sent has arrived.
        struct Shown
        {
            double cost = 0.0;  // of its rung
            bool whole = false; // the full size
            bool close = false; // a moving frame that is the exact picture but for its close colors
            bool exact = false; // nothing better can follow
        };

        struct Step
        {
            int rung = 0;
            uint32_t supersample = 1;
            bool exact = false;           // all but its colors is as good as it gets
            std::optional<Colors> colors; // empty: those of the rung
        };

        [[nodiscard]] const Rung &rung(int index) const { return m_rungs[static_cast<size_t>(index)]; }
        [[nodiscard]] int best_rung() const noexcept { return static_cast<int>(m_rungs.size()) - 1; }
        [[nodiscard]] double link_time(double bytes) const;
        // What a frame may take by the settings alone.
        [[nodiscard]] Seconds period() const;
        void judge_local(Clock::time_point now);
        void keep_memory(Clock::time_point now);
        // The highest rung up to `most` whose frames keep to the size limits.
        [[nodiscard]] int fitting_rung(int most, Clock::time_point now) const;
        [[nodiscard]] double moving_cost() const;
        void choose_colors(Clock::time_point now, bool largest);
        void judge_size(Clock::time_point now, size_t bytes);
        void follow(const Picture &picture);
        void take_rungs(std::span<const Rung> rungs);
        [[nodiscard]] Step rest_step(const Picture &picture) const;
        // Exact colors would take a while longer than close ones, which look the same.
        [[nodiscard]] bool close_will_do() const;
        [[nodiscard]] uint32_t step_factor(int index, const Picture &picture) const;
        void append_fence(Governor &governor, Clock::time_point now, bool behind_last_piece, std::string &out) const;
        void log(Clock::time_point now, const char *what, double a = 0.0, double b = 0.0, double c = 0.0) const;

        Presenter &m_presenter;
        std::span<const Rung> m_rungs;
        Options m_options;
        RungRange m_allowed;
        // One of them when the terminal answers.
        std::optional<Governor> m_governor;
        std::optional<InFlight> m_flight;
        SampleBudget m_budget;
        double m_top = 60.0;
        Clock::time_point m_origin;

        double m_pixels = 0.0;  // the full picture's
        double m_samples = 0.0; // the same with the samples of a fixed factor
        uint32_t m_most = 1;    // samples along a pixel's side the budget may add
        std::vector<double> m_steps;
        mutable Clock::time_point m_flushed; // the log

        size_t m_part_limit = 0;      // bytes in one write; 0: any number
        double m_frame_limit = 0;     // bytes in a moving frame; 0: any number
        double m_full_bytes = 0;      // of a moving frame at the best rung, by the last one; 0: unknown
        Clock::time_point m_climb_at; // no higher rung before, since the last frame was too large

        bool m_any = false; // a picture went out
        int m_rung = 0;     // the last moving frame's
        double m_drew = 0.0;
        Step m_motion;
        bool m_all_colors = false; // in a moving frame whose rung has few
        Clock::time_point m_moved;
        Clock::time_point m_begun; // when drawing the last moving frame did
        Clock::time_point m_next;  // of a moving frame, without a governor
        std::string m_behind;      // the question with its carrier
        std::string m_question;

        Shown m_shown;
        Clock::time_point m_rest_at;
        Clock::time_point m_rest_after; // no exact picture before, since it is slow to draw
        std::string m_picture;          // the bytes of the resting picture on its way
        size_t m_sent = 0;              // of them
        double m_load = 1.0;            // what each counts as, with EncodeStats::extra_load
        bool m_open = false;
        Step m_step;
        std::string m_closing; // ends a picture that will not be finished
        std::string m_part;
        std::string m_after;
        std::optional<Seconds> m_full_work; // what the exact picture took last
        bool m_waited = false;              // the slow exact picture had its longer wait
        std::optional<Clock::time_point> m_free_at;
    };
} // namespace output
