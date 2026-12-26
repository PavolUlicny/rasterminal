#include "src/terminal/session.h"

#include "src/platform/console.h"
#include "src/platform/control.h"
#include "src/platform/terminal_io.h"
#include "src/terminal/cells.h"
#include "src/terminal/input_reader.h"
#include "src/terminal/query.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace terminal
{
    namespace
    {
        // An escape and the escape that undoes it.
        struct Change
        {
            const char *apply;
            const char *undo;
        };

        constexpr Change ALTERNATE_SCREEN = { "\033[?1049h", "\033[?1049l" };
        // Flags 31: disambiguate, event types, alternate keys, all keys as escapes, associated text.
        constexpr Change KITTY_KEYBOARD = { "\033[>31u", "\033[<u" };
        constexpr Change HIDDEN_CURSOR = { "\033[?25l", "\033[?25h" };
        constexpr Change FOCUS_EVENTS = { "\033[?1004h", "\033[?1004l" };
        // Encodings are set before reporting starts, so no report arrives in the default encoding.
        constexpr Change SGR_MOUSE = { "\033[?1006h", "\033[?1006l" };
        constexpr Change PIXEL_MOUSE = { "\033[?1016h", "\033[?1016l" };
        // Buttons, and motion only while a button is held.
        constexpr Change BUTTON_MOUSE = { "\033[?1002h", "\033[?1002l" };
        // WezTerm and Windows Terminal parse the title stack and ignore it, so the file name stays
        // in their title after exit. kitty pushes only a title some program set, and its pop with
        // an empty stack keeps ours. xterm, foot and Ghostty restore the previous title.
        constexpr Change TITLE_STACK = { "\033[22;0t", "\033[23;0t" };

        constexpr char SYNC_BEGIN[] = "\033[?2026h";
        constexpr char SYNC_END[] = "\033[?2026l";

        // Drops C0, DEL and UTF-8 encoded C1 controls, so a file name cannot end the OSC (a UTF-8
        // terminal reads U+009C as ST) or inject escapes.
        std::string sanitize_title(std::string_view title)
        {
            std::string clean;
            clean.reserve(title.size());
            for (size_t i = 0; i < title.size(); i++)
            {
                const auto byte = static_cast<unsigned char>(title[i]);
                if (byte < 0x20 || byte == 0x7F)
                {
                    continue;
                }
                if (byte == 0xC2 && i + 1 < title.size())
                {
                    const auto next = static_cast<unsigned char>(title[i + 1]);
                    if (next >= 0x80 && next <= 0x9F)
                    {
                        i++;
                        continue;
                    }
                }
                clean += title[i];
            }
            return clean;
        }

        uint32_t positive(int value)
        {
            return value > 0 ? static_cast<uint32_t>(value) : 0;
        }

        bool known(CellMetrics cell)
        {
            return cell.width > 0 && cell.height > 0;
        }

        bool same(CellMetrics a, CellMetrics b)
        {
            return a.width == b.width && a.height == b.height;
        }

        // Whether `reply` is in a unit at least 1.5 times larger than the window's pixels.
        bool in_points(CellMetrics reply, CellMetrics window)
        {
            return uint64_t{ reply.width } * 3 <= uint64_t{ window.width } * 2 &&
                   uint64_t{ reply.height } * 3 <= uint64_t{ window.height } * 2;
        }

        // The window's pixels per cell, zero when it reports no pixel size.
        CellMetrics window_cell(const platform::TerminalSize &measured)
        {
            if (measured.cols <= 0 || measured.rows <= 0)
            {
                return {};
            }
            const CellMetrics cell = { positive(measured.pixel_width / measured.cols),
                                       positive(measured.pixel_height / measured.rows) };
            return known(cell) ? cell : CellMetrics{};
        }

        // Closes an owned descriptor after every member that still uses it.
        struct OwnedTerminal
        {
            platform::TerminalFds fds;

            explicit OwnedTerminal(const platform::TerminalFds &terminal) : fds(terminal)
            {
                if (fds.in < 0 || fds.out < 0)
                {
                    throw std::runtime_error("cannot open the controlling terminal");
                }
            }
            ~OwnedTerminal() { platform::close_terminal(fds); }

            OwnedTerminal(const OwnedTerminal &) = delete;
            OwnedTerminal &operator=(const OwnedTerminal &) = delete;
            OwnedTerminal(OwnedTerminal &&) = delete;
            OwnedTerminal &operator=(OwnedTerminal &&) = delete;
        };

        // Writes wait out a stopped output in short polls, which needs a nonblocking descriptor.
        struct NonblockingOutput
        {
            int fd;
            int flags;

            explicit NonblockingOutput(int out) : fd(out), flags(platform::make_terminal_nonblocking(out)) {}
            ~NonblockingOutput()
            {
                if (flags >= 0)
                {
                    platform::restore_terminal_flags(fd, flags);
                }
            }

            NonblockingOutput(const NonblockingOutput &) = delete;
            NonblockingOutput &operator=(const NonblockingOutput &) = delete;
            NonblockingOutput(NonblockingOutput &&) = delete;
            NonblockingOutput &operator=(NonblockingOutput &&) = delete;
        };
    } // namespace

    struct Session::State
    {
        State(const platform::TerminalFds &fds, bool install_handlers)
            : terminal(fds), nonblocking(terminal.fds.out), console(terminal.fds.in)
        {
            if (install_handlers)
            {
                restore.install();
            }
            query();
        }

        ~State()
        {
            try
            {
                leave({});
            }
            catch (...) // NOLINT(bugprone-empty-catch): leave allocates its byte string; nothing is left to do here
            {
            }
        }

        State(const State &) = delete;
        State &operator=(const State &) = delete;
        State(State &&) = delete;
        State &operator=(State &&) = delete;

        void query()
        {
            const platform::Multiplexer multiplexer = platform::multiplexer_from_environment();
            SessionReplies replies;
            replies.multiplexer = multiplexer != platform::Multiplexer::No;
            for (;;)
            {
                // From before the mode changes until it is back, a termination signal restores it
                // and leaves the alternate screen the query runs on.
                restore.arm(console, console_title, terminal.fds.out, detail::QUERY_UNDO);
                const bool ready = platform::begin_query_mode(console);
                if (ready)
                {
                    replies = query_session_terminal(terminal.fds.in, terminal.fds.out, multiplexer);
                    leave_query(replies.graphics.interrupted || replies.graphics.failed);
                }
                platform::end_query_mode(console);
                if (unsent.empty())
                {
                    restore.disarm();
                }
                // Ctrl+Z through the job-control handlers stopped the query early; ask again after
                // the stop, since nothing ties the late replies to the first query. Windows has no
                // suspend request, which cppcheck's multi-config scan reports as constant.
                // cppcheck-suppress knownConditionTrueFalse
                if (!ready || !replies.graphics.interrupted || !platform::suspend_requested() ||
                    platform::interrupt_requested())
                {
                    break;
                }
                platform::stop_for_job_control(terminal.fds.in);
            }
            const TermGraphics &graphics = replies.graphics;
            caps.kitty_graphics = graphics.kitty;
            caps.kitty_shared_memory = graphics.kitty_shm;
            caps.sixel = graphics.sixel;
            caps.sixel_registers = positive(graphics.sixel_registers);
            caps.sixel_max_width = positive(graphics.sixel_max_w);
            caps.sixel_max_height = positive(graphics.sixel_max_h);
            caps.synchronized_output = replies.synchronized_output;
            caps.kitty_keyboard = replies.kitty_keyboard;
            caps.multiplexer = replies.multiplexer;
            caps.pixel_mouse = replies.pixel_mouse;
            caps.truecolor = platform::detect_term_color() == platform::TermColor::TrueColor;
            if (graphics.cell_w > 0 && graphics.cell_h > 0)
            {
                caps.cell = { positive(graphics.cell_w), positive(graphics.cell_h) };
                set_cell_size(caps.cell);
            }
            // ST ends a truncated kitty APC or sixel DCS and its ESC aborts a partial CSI. CAN
            // would do it too, but Ghostty 1.3.1 prints CAN in the ground state.
            frame_reset = "\033\\";
            if (caps.synchronized_output)
            {
                frame_reset += SYNC_END;
            }
            frame_reset += "\033[?7h\033[0m";
        }

        [[nodiscard]] Size size() const
        {
            const platform::TerminalSize measured = platform::terminal_size(terminal.fds.out);
            Size result;
            result.cols = positive(measured.cols);
            result.rows = positive(measured.rows);
            result.pixel_width = positive(measured.pixel_width);
            result.pixel_height = positive(measured.pixel_height);
            // A reply is exact where window pixels can include padding, so it holds while the
            // window's pixels per cell stay as they were when it came. A font zoom changes those
            // before a new reply can arrive, and a terminal may never answer the request, so from
            // then the window's pixels per cell stand in. Without window pixels the last reply is
            // all there is. Padding cannot make a reply a third smaller than the window's cell:
            // such a reply is in points (iTerm2 3.7.10 and earlier on a Retina display), while
            // the window and the images are in device pixels.
            const CellMetrics window = window_cell(measured);
            const bool reply_holds =
                known(answered) && (!known(window) || (same(window, answered_window) && !in_points(answered, window)));
            result.cell = reply_holds ? answered : window;
            return result;
        }

        void set_cell_size(CellMetrics cell)
        {
            answered = cell;
            answered_window = window_cell(platform::terminal_size(terminal.fds.out));
        }

        void apply(std::string &bytes, const Change &change)
        {
            bytes += change.apply;
            undo.at(undo_count++) = change.undo;
        }

        // The undo bytes for everything sent since enter(), newest first, after the frame reset
        // when the output may have stopped inside a frame.
        // `first` goes after the frame reset, ahead of the undo bytes.
        [[nodiscard]] std::string leave_bytes(bool reset, std::string_view first = {}) const
        {
            std::string bytes = reset ? frame_reset : std::string();
            bytes += first;
            for (size_t i = undo_count; i > 0; i--)
            {
                bytes += undo.at(i - 1);
            }
            return bytes;
        }

        // A signal can arrive in the middle of any write.
        void arm() const
        {
            restore.arm(console, console_title, terminal.fds.out, leave_bytes(true, emergency_removal));
        }

        // Appends the title escapes, or sets the console title where the console keeps one.
        void append_title(std::string &bytes, const std::string &text)
        {
            if (console_title.set(text))
            {
                return;
            }
            if (!title_pushed)
            {
                apply(bytes, TITLE_STACK);
                title_pushed = true;
            }
            bytes += "\033]2;";
            bytes += text;
            bytes += "\033\\";
        }

        WriteResult send(platform::OutputSpan *spans, size_t count)
        {
            if (closed)
            {
                return WriteResult::Closed;
            }
            switch (platform::write_terminal_spans(terminal.fds.out, spans, count, true))
            {
            case platform::OutputStatus::Written:
                frame_cut = false;
                return WriteResult::Written;
            case platform::OutputStatus::Canceled:
            case platform::OutputStatus::Stalled:
                frame_cut = true;
                return WriteResult::Interrupted;
            case platform::OutputStatus::Closed:
                break;
            }
            closed = true;
            return WriteResult::Closed;
        }

        WriteResult send(const std::string &bytes)
        {
            platform::OutputSpan spans[2] = {};
            size_t count = 0;
            if (frame_cut)
            {
                spans[count++] = { frame_reset.data(), frame_reset.size() };
            }
            spans[count++] = { bytes.data(), bytes.size() };
            return send(spans, count);
        }

        WriteResult write(std::string_view bytes)
        {
            if (closed)
            {
                return WriteResult::Closed;
            }
            if (bytes.empty())
            {
                return WriteResult::Written;
            }
            // Gathered into one write per attempt, so the frame bytes are never copied.
            platform::OutputSpan spans[4] = {};
            size_t count = 0;
            if (frame_cut)
            {
                spans[count++] = { frame_reset.data(), frame_reset.size() };
            }
            if (caps.synchronized_output)
            {
                spans[count++] = { SYNC_BEGIN, sizeof SYNC_BEGIN - 1 };
            }
            spans[count++] = { bytes.data(), bytes.size() };
            if (caps.synchronized_output)
            {
                spans[count++] = { SYNC_END, sizeof SYNC_END - 1 };
            }
            return send(spans, count);
        }

        void enter(bool with_mouse)
        {
            if (entered)
            {
                return;
            }
            // Armed before raw mode goes on, so a termination signal from here on restores the
            // mode, with what a stalled leave still owes the terminal.
            restore.arm(console, console_title, terminal.fds.out, unsent);
            if (!platform::resume_raw_mode(console))
            {
                if (unsent.empty())
                {
                    restore.disarm();
                }
                throw std::runtime_error("cannot set the terminal's input mode");
            }
            entered = true;
            mouse = with_mouse;
            // The modes a stalled leave could not undo are undone first, so each stack the
            // terminal keeps (kitty keyboard flags, titles) holds one entry of ours at most.
            std::string bytes = std::move(unsent);
            unsent.clear();
            apply(bytes, ALTERNATE_SCREEN);
            if (caps.kitty_keyboard)
            {
                apply(bytes, KITTY_KEYBOARD);
                // The reply says which flags the terminal took (zellij takes only the first).
                bytes += detail::QUERY_KITTY_KEYBOARD;
            }
            apply(bytes, HIDDEN_CURSOR);
            apply(bytes, FOCUS_EVENTS);
            if (with_mouse)
            {
                apply(bytes, SGR_MOUSE);
                if (caps.pixel_mouse)
                {
                    apply(bytes, PIXEL_MOUSE);
                }
                apply(bytes, BUTTON_MOUSE);
            }
            if (title)
            {
                append_title(bytes, *title);
            }
            // Armed before the bytes go out, so a signal during the write still restores.
            arm();
            send(bytes);
        }

        void leave(std::string_view first)
        {
            if (!entered)
            {
                send_unsent();
                return;
            }
            console_title.restore();
            if (!closed)
            {
                std::string bytes = leave_bytes(frame_cut, first);
                platform::restart_terminal_output_for_cleanup(terminal.fds.out);
                platform::OutputSpan span = { bytes.data(), bytes.size() };
                if (platform::write_terminal_cleanup(terminal.fds.out, &span, 1, 50) == platform::OutputStatus::Stalled)
                {
                    // A stalled consumer still holds an abandoned frame. Drop it, which can cut
                    // the frame anywhere, and send every reset again, bounded so a dead terminal
                    // cannot hang the exit. On macOS the flush also restarts output another
                    // program stopped with tcflow, since BSD keeps one stop flag for that and for
                    // Ctrl+S.
                    platform::discard_terminal_output(terminal.fds.out);
                    bytes = leave_bytes(true, first);
                    span = { bytes.data(), bytes.size() };
                    platform::write_terminal_cleanup(terminal.fds.out, &span, 1, 1000);
                }
                // Output that another program stopped (tcflow) takes nothing on Linux; the rest
                // goes later.
                unsent.assign(span.data, span.size);
                if (caps.kitty_keyboard && unsent.empty())
                {
                    // A second set of undo bytes would pop what another program pushed, so a signal
                    // during the wait restores the input mode alone.
                    restore.arm(console, console_title, terminal.fds.out, unsent);
                    discard_late_input();
                }
            }
            platform::disable_raw_mode(&console);
            if (unsent.empty())
            {
                restore.disarm();
            }
            else
            {
                // A termination signal while the terminal still waits for these sends them then.
                restore.arm(console, console_title, terminal.fds.out, unsent);
            }
            entered = false;
            undo_count = 0;
            title_pushed = false;
            frame_cut = false;
        }

        // Until the terminal has read the undo bytes it reports key releases, and the release of
        // the key that quit would reach the shell as text. The reply to a status request comes
        // after the last report, so everything up to it is dropped. A terminal that takes longer than
        // the timeout leaves both to the shell.
        void discard_late_input() const
        {
            constexpr std::string_view REQUEST = "\033[5n";
            constexpr std::string_view REPLY = "\033[0n";
            constexpr std::chrono::milliseconds TIMEOUT{ 2000 };
            platform::OutputSpan span = { REQUEST.data(), REQUEST.size() };
            if (platform::write_terminal_cleanup(terminal.fds.out, &span, 1, 50) != platform::OutputStatus::Written)
            {
                return;
            }
            const auto deadline = std::chrono::steady_clock::now() + TIMEOUT;
            std::string input;
            std::array<char, 256> bytes{};
            for (;;)
            {
                const auto left =
                    std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
                if (left.count() <= 0)
                {
                    return;
                }
                const int got = platform::read_input_slice(
                    terminal.fds.in, bytes.data(), static_cast<int>(bytes.size()), static_cast<int>(left.count())
                );
                if (got < 0)
                {
                    return;
                }
                input.append(bytes.data(), static_cast<size_t>(got));
                if (input.find(REPLY) != std::string::npos)
                {
                    return;
                }
                // The reply can be split between two reads.
                input.erase(0, input.size() - std::min(input.size(), REPLY.size() - 1));
            }
        }

        // Like leave: Ctrl+S gives way so load errors print on the normal screen, and output that
        // another program stopped keeps the rest for the next enter, the exit or a termination
        // signal.
        void leave_query(bool cut)
        {
            platform::restart_terminal_output_for_cleanup(terminal.fds.out);
            const std::string_view bytes = cut ? detail::QUERY_UNDO : detail::QUERY_LEAVE;
            platform::OutputSpan span = { bytes.data(), bytes.size() };
            platform::write_terminal_cleanup(terminal.fds.out, &span, 1, 50);
            unsent.assign(span.data, span.size);
            restore.arm(console, console_title, terminal.fds.out, unsent);
        }

        // The rest of a stalled leave, outside the session, as the exit's last chance.
        void send_unsent()
        {
            if (unsent.empty() || closed)
            {
                return;
            }
            platform::restart_terminal_output_for_cleanup(terminal.fds.out);
            platform::OutputSpan span = { unsent.data(), unsent.size() };
            platform::write_terminal_cleanup(terminal.fds.out, &span, 1, 1000);
            unsent.assign(span.data, span.size);
            if (unsent.empty())
            {
                restore.disarm();
            }
        }

        void suspend(std::string_view first)
        {
            const bool was_entered = entered;
            const bool with_mouse = mouse;
            leave(first);
            platform::stop_for_job_control(terminal.fds.in);
            // A termination request that ended the stop ends the program, which leaves the
            // terminal to the shell instead of taking it back, from the background perhaps.
            if (was_entered && !platform::interrupt_requested())
            {
                enter(with_mouse);
            }
        }

        void set_title(std::string_view text)
        {
            const std::string &clean = title.emplace(sanitize_title(text));
            if (!entered)
            {
                return;
            }
            std::string bytes;
            append_title(bytes, clean);
            if (!bytes.empty())
            {
                arm();
                send(bytes);
            }
        }

        // Declared first, so the descriptors close after every member that uses them.
        OwnedTerminal terminal;
        NonblockingOutput nonblocking;
        platform::ConsoleStateGuard console;
        platform::TerminalRestore restore;
        platform::ConsoleTitle console_title;
        Capabilities caps;
        CellMetrics answered;        // the latest cell-size reply
        CellMetrics answered_window; // the window's pixels per cell when it came
        std::string frame_reset;
        std::string emergency_removal;
        std::optional<std::string> title;
        // Undo escapes for what was sent since enter(), oldest first.
        std::array<const char *, 8> undo = {};
        size_t undo_count = 0;
        bool entered = false;
        bool mouse = false;
        bool title_pushed = false;
        bool frame_cut = false; // a write stopped partway; the next one sends frame_reset first
        std::string unsent;     // the end of leave bytes a stalled terminal did not take
        bool closed = false;
    };

    Session::Session() : m_state(std::make_unique<State>(platform::open_controlling_terminal(), true)) {}

    Session::Session(int in_fd, int out_fd)
        : m_state(std::make_unique<State>(platform::TerminalFds{ in_fd, out_fd }, false))
    {
    }

    Session::~Session() = default;

    const Capabilities &Session::capabilities() const noexcept
    {
        return m_state->caps;
    }

    Size Session::size() const
    {
        return m_state->size();
    }

    WriteResult Session::request_cell_size()
    {
        return m_state->send(detail::QUERY_CELL_SIZE);
    }

    WriteResult Session::request_sixel_geometry()
    {
        return m_state->send(detail::QUERY_SIXEL_GEOMETRY);
    }

    void Session::set_cell_size(CellMetrics cell)
    {
        m_state->set_cell_size(cell);
    }

    InputReader Session::input_reader() const noexcept
    {
        return { m_state->terminal.fds.in, m_state->caps.pixel_mouse };
    }

    void Session::enter(bool mouse)
    {
        m_state->enter(mouse);
    }

    void Session::set_emergency_removal(std::string_view bytes)
    {
        m_state->emergency_removal = bytes;
    }

    void Session::leave(std::string_view first)
    {
        m_state->leave(first);
    }

    WriteResult Session::write(std::string_view bytes)
    {
        return m_state->write(bytes);
    }

    void Session::suspend(std::string_view first)
    {
        m_state->suspend(first);
    }

    void Session::set_title(std::string_view title)
    {
        m_state->set_title(title);
    }
} // namespace terminal
