#pragma once

// The terminal session: the only owner of terminal state. Everything that changes how the
// terminal behaves goes through here, so one place restores it on exit, on suspend and
// after a crash signal.

#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/input_reader.h"

#include <cstdint>
#include <memory>
#include <string_view>

namespace terminal
{
    // Erases every cell, for a frame that draws the whole screen again. Changes no mode, so it
    // goes in the bytes given to Session::write.
    inline constexpr char CLEAR_SCREEN[] = "\033[2J";

    struct Size
    {
        uint32_t cols = 0;
        uint32_t rows = 0;
        CellMetrics cell; // to draw with; Session::size() says where it comes from
        // The text area as the window reports it, zero when it does not.
        uint32_t pixel_width = 0;
        uint32_t pixel_height = 0;
    };

    enum class WriteResult : uint8_t
    {
        Written,
        // A suspend or interrupt request arrived while the output was stopped (Ctrl+S). The
        // frame was cut short; the next write ends it first, and the caller repaints after
        // handling the request.
        Interrupted,
        Closed, // the terminal hung up; the program exits
    };

    // Asked when the terminal is given away, so that the answers before its own reach nobody else.
    struct LastQuestion
    {
        enum class Kind : uint8_t
        {
            None,
            DeviceAttributes,          // DA1
            SecondaryDeviceAttributes, // DA2
        };
        Kind kind = Kind::None;
        int answers = 1; // of its kind that come, with those to earlier questions
    };

    class Session
    {
      public:
        // Queries the terminal on the controlling tty and installs the handlers that restore it
        // on a fatal signal, SIGTERM or SIGHUP (POSIX) or a console control event (Windows).
        // Changes nothing visible yet. Throws std::runtime_error without a controlling tty.
        Session();
        // The same on given descriptors, without the handlers, for tests on a pseudo-terminal.
        // The session sets O_NONBLOCK on out_fd's file description until it is destroyed.
        // Windows consoles belong to the process: there the descriptors select only the output.
        Session(int in_fd, int out_fd);
        // Restores every mode the session changed, in reverse order.
        ~Session();

        Session(const Session &) = delete;
        Session &operator=(const Session &) = delete;
        Session(Session &&) = delete;
        Session &operator=(Session &&) = delete;

        [[nodiscard]] const Capabilities &capabilities() const noexcept;
        // The grid and window measured now, and the cell size: the terminal's latest reply while
        // the window's pixels per cell are what they were when it came, else those pixels per cell.
        [[nodiscard]] Size size() const;

        // Asks for the cell size in pixels again, as the startup query does. The reply arrives
        // through the input reader as a CellSize event, which the caller passes to set_cell_size.
        WriteResult request_cell_size();
        // Asks for the sixel size limit again, which some terminals tie to the window; the reply
        // comes through the input reader as a SixelGeometry event.
        WriteResult request_sixel_geometry();
        void set_cell_size(CellMetrics cell);

        // A new reader of the session's input, told whether mouse reports will carry pixels. It
        // gets input between enter and leave. One reader at a time, and a new one after suspend.
        [[nodiscard]] InputReader input_reader() noexcept;

        // Alternate screen, raw mode, hidden cursor, focus and mouse reporting, and the kitty
        // keyboard flags pushed after the alternate screen is entered (kitty keyboard keeps one
        // stack per screen), then asked for: the reply comes through the input reader as a
        // KeyboardFlags event. A second call does nothing. Throws std::runtime_error when raw
        // mode fails.
        void enter(bool mouse);
        // What a signal that ends the program sends before undoing the modes, such as the removal
        // of an image; set before enter(). At most 100 bytes.
        void set_emergency_removal(std::string_view bytes);
        // Undoes what enter() and set_title() sent, in reverse order, after the bytes `first`,
        // such as the removal of an image the alternate screen would leave behind. A control
        // request does not cut these writes short, so the exit after Ctrl+C still sends them.
        // Without enter() it sends only what an earlier stalled leave still owes. `last_question` names
        // one whose answer is not on its way when others are, which would reach the shell as text: it
        // is asked, and everything up to its answer dropped.
        void leave(std::string_view first = {}, LastQuestion last_question = {});

        // Writes one frame's bytes so that the terminal shows them at once, when it has a way to.
        // Retries short writes and waits out a stopped output (Ctrl+S) until it restarts or a
        // control request arrives. `after` follows the end of that update, for a question, since
        // WezTerm answers nothing while one is open; with no `bytes` nothing is an update.
        WriteResult write(std::string_view bytes, std::string_view after = {});

        // Ctrl+Z: leave with these, raise SIGTSTP, and enter again on SIGCONT. The caller then
        // calls forget(false) on its presenter, since the terminal lost the image.
        void suspend(std::string_view first, LastQuestion last_question = {});

        // The file name in the window title; the previous title comes back on leave(). Control
        // characters are dropped. Before enter() it waits for enter().
        void set_title(std::string_view title);

      private:
        struct State;
        std::unique_ptr<State> m_state;
    };
} // namespace terminal
