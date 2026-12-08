#pragma once

#include "src/platform/control.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/uio.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace platform
{
    namespace detail
    {
        using WriteTerminalFn = int64_t (*)(const char *, size_t);

        inline int64_t write_terminal_bytes(const char *data, size_t size) noexcept
        {
            const size_t count = std::min(size, static_cast<size_t>(INT_MAX));
#ifdef _WIN32
            return _write(_fileno(stdout), data, static_cast<unsigned>(count));
#else
            return write(STDOUT_FILENO, data, count);
#endif
        }
#ifndef _WIN32
        using TcgetattrFn = int (*)(int, termios *);
        using TcsetattrFn = int (*)(int, int, const termios *);

        inline bool set_output_flags(int flags, int fd = STDOUT_FILENO) noexcept
        {
            int result = fcntl(fd, F_SETFL, flags);
            while (result < 0 && errno == EINTR)
            {
                result = fcntl(fd, F_SETFL, flags);
            }
            return result == 0;
        }

        // stdout may share file-status flags with the shell.
        inline int make_output_nonblocking(int fd = STDOUT_FILENO) noexcept
        {
            int flags = fcntl(fd, F_GETFL, 0);
            while (flags < 0 && errno == EINTR)
            {
                flags = fcntl(fd, F_GETFL, 0);
            }
            if (flags < 0 || !set_output_flags(static_cast<int>(static_cast<unsigned>(flags) | O_NONBLOCK), fd))
            {
                return -1;
            }
            return flags;
        }
#endif
    } // namespace detail

    // Flush stdio first. POSIX can abandon a write; Windows cancels between writes.
    inline bool write_terminal(
        const char *data,
        size_t size,
        bool cancel_on_control = false,
        detail::WriteTerminalFn write_bytes = detail::write_terminal_bytes,
        bool *canceled = nullptr
    ) noexcept
    {
        if (canceled != nullptr)
        {
            *canceled = false;
        }
#ifndef _WIN32
        int saved_flags = -1;
        if (cancel_on_control)
        {
            // Keep the syscall nonblocking to bound the signal race.
            saved_flags = detail::make_output_nonblocking();
            if (saved_flags < 0)
            {
                return false;
            }
        }
#endif
        size_t offset = 0;
        while (offset < size)
        {
            if (cancel_on_control && control_requested())
            {
                if (canceled != nullptr)
                {
                    *canceled = true;
                }
                break;
            }
            const int64_t written = write_bytes(data + offset, size - offset);
            if (written > 0)
            {
                offset += static_cast<size_t>(written);
            }
#ifndef _WIN32
            else if (written < 0 && errno == EAGAIN && cancel_on_control)
            {
                pollfd output = { STDOUT_FILENO, POLLOUT, 0 };
                const int ready = poll_descriptors(&output, 1, 50);
                if ((ready < 0 && errno != EINTR) ||
                    (ready > 0 && (static_cast<unsigned>(output.revents) &
                                   static_cast<unsigned>(POLLERR | POLLHUP | POLLNVAL)) != 0))
                {
                    break;
                }
            }
#endif
            else if (written == 0 || errno != EINTR)
            {
                break;
            }
        }
#ifndef _WIN32
        if (saved_flags >= 0 && !detail::set_output_flags(saved_flags))
        {
            if (canceled != nullptr)
            {
                *canceled = false;
            }
            return false;
        }
#endif
        return offset == size;
    }

    inline bool write_terminal(const char *text) noexcept
    {
        return write_terminal(text, std::strlen(text));
    }

    namespace detail
    {
#ifndef _WIN32
        // Termios cleanup can raise SIGTTOU even without TOSTOP.
        template <typename Operation> inline bool with_sigttou_blocked(Operation operation) noexcept
        {
            sigset_t signals = {};
            sigset_t previous = {};
            if (sigemptyset(&signals) != 0 || sigaddset(&signals, SIGTTOU) != 0 ||
                pthread_sigmask(SIG_BLOCK, &signals, &previous) != 0)
            {
                return false;
            }
            const bool completed = operation();
            const bool restored = pthread_sigmask(SIG_SETMASK, &previous, nullptr) == 0;
            return completed && restored;
        }

        inline bool write_bounded_output(const char *text, std::chrono::milliseconds budget) noexcept
        {
            const int saved_flags = detail::make_output_nonblocking();
            if (saved_flags < 0)
            {
                return false;
            }
            const auto deadline = std::chrono::steady_clock::now() + budget;
            const size_t size = std::strlen(text);
            size_t offset = 0;
            while (offset < size && std::chrono::steady_clock::now() < deadline)
            {
                const ssize_t written = write(STDOUT_FILENO, text + offset, size - offset);
                if (written > 0)
                {
                    offset += static_cast<size_t>(written);
                }
                else if (written < 0 && errno == EAGAIN)
                {
                    const auto remaining = deadline - std::chrono::steady_clock::now();
                    if (remaining <= std::chrono::steady_clock::duration::zero())
                    {
                        break;
                    }
                    pollfd output = { STDOUT_FILENO, POLLOUT, 0 };
                    const int timeout =
                        static_cast<int>(std::chrono::ceil<std::chrono::milliseconds>(remaining).count());
                    const int ready = poll_descriptors(&output, 1, timeout);
                    if (ready == 0 || (ready < 0 && errno != EINTR) ||
                        (ready > 0 && (static_cast<unsigned>(output.revents) &
                                       static_cast<unsigned>(POLLERR | POLLHUP | POLLNVAL)) != 0))
                    {
                        break;
                    }
                }
                else if (written == 0 || errno != EINTR)
                {
                    break;
                }
            }
            const bool restored = detail::set_output_flags(saved_flags);
            return restored && offset == size;
        }
#endif
    } // namespace detail

    // Disabling IXON restarts Linux output, but macOS may still require VSTART.
#ifdef _WIN32
    inline bool restart_terminal_output_for_cleanup() noexcept
    {
        return true;
    }

    inline bool restart_terminal_output_for_cleanup(int) noexcept
    {
        return true;
    }
#else
    inline bool restart_terminal_output_for_cleanup(
        detail::TcgetattrFn get_termios = tcgetattr, detail::TcsetattrFn set_termios = tcsetattr, int fd = STDOUT_FILENO
    ) noexcept
    {
        return detail::with_sigttou_blocked(
            [get_termios, set_termios, fd]()
            {
                termios captured = {};
                int result = get_termios(fd, &captured);
                while (result < 0 && errno == EINTR)
                {
                    result = get_termios(fd, &captured);
                }
                if (result < 0)
                {
                    return errno == ENOTTY;
                }
                if ((captured.c_iflag & static_cast<tcflag_t>(IXON)) == 0)
                {
                    return true;
                }

                termios running = captured;
                running.c_iflag &= ~static_cast<tcflag_t>(IXON);
                result = set_termios(fd, TCSANOW, &running);
                while (result < 0 && errno == EINTR)
                {
                    result = set_termios(fd, TCSANOW, &running);
                }
                const bool restarted = result == 0;
                result = set_termios(fd, TCSANOW, &captured);
                while (result < 0 && errno == EINTR)
                {
                    result = set_termios(fd, TCSANOW, &captured);
                }
                return restarted && result == 0;
            }
        );
    }

    inline bool restart_terminal_output_for_cleanup(int fd) noexcept
    {
        return restart_terminal_output_for_cleanup(tcgetattr, tcsetattr, fd);
    }
#endif

    // Bound POSIX cleanup writes so terminal restoration and signal handoff still run.
    inline bool write_terminal_cleanup(const char *text) noexcept
    {
#ifdef _WIN32
        return write_terminal(text);
#else
        return detail::with_sigttou_blocked(
            [text]() { return detail::write_bounded_output(text, std::chrono::milliseconds(50)); }
        );
#endif
    }

    // Exit has no later retry, so wait out a stalled consumer longer than a
    // suspension would, but stay bounded so a dead terminal cannot hang exit.
    inline bool write_terminal_final_cleanup(const char *text) noexcept
    {
#ifdef _WIN32
        return write_terminal(text);
#else
        return detail::with_sigttou_blocked(
            [text]() { return detail::write_bounded_output(text, std::chrono::milliseconds(1000)); }
        );
#endif
    }

    // Drop output the terminal has not consumed, such as an abandoned frame, so
    // a following cleanup fits in the queue. This also drops other writers' queued
    // bytes, and on Linux PTYs bytes already moved to the master side survive.
    inline bool discard_terminal_output([[maybe_unused]] int fd = 1) noexcept
    {
#ifdef _WIN32
        return true;
#else
        return detail::with_sigttou_blocked(
            [fd]()
            {
                int result = tcflush(fd, TCOFLUSH);
                while (result < 0 && errno == EINTR)
                {
                    result = tcflush(fd, TCOFLUSH);
                }
                return result == 0;
            }
        );
#endif
    }

    inline bool end_terminal_frame(bool (*write_cleanup)(const char *) = write_terminal_cleanup) noexcept
    {
        // ST ends a truncated kitty APC or sixel DCS; its ESC aborts a partial CSI.
        // Use it without CAN, which Ghostty 1.3.1 prints in the ground state.
        return write_cleanup("\033\\\033[?2026l\033[?7h");
    }

    // The terminal a session runs on. POSIX opens /dev/tty, a file description of its own, so
    // O_NONBLOCK on it never reaches the shell through a shared stdout. Windows uses the
    // process console through the standard descriptors.
    struct TerminalFds
    {
        int in = -1;
        int out = -1;
        bool owned = false;
    };

    inline TerminalFds open_controlling_terminal() noexcept
    {
#ifdef _WIN32
        return { _fileno(stdin), _fileno(stdout), false };
#else
        int fd = open("/dev/tty", O_RDWR | O_NOCTTY | O_CLOEXEC);
        while (fd < 0 && errno == EINTR)
        {
            fd = open("/dev/tty", O_RDWR | O_NOCTTY | O_CLOEXEC);
        }
        return { fd, fd, fd >= 0 };
#endif
    }

    inline void close_terminal(const TerminalFds &fds) noexcept
    {
        if (fds.owned)
        {
#ifdef _WIN32
            _close(fds.in);
#else
            close(fds.in);
#endif
        }
    }

    // Returns the previous file status flags, or -1. Windows console writes have no such mode.
    inline int make_terminal_nonblocking([[maybe_unused]] int fd) noexcept
    {
#ifdef _WIN32
        return 0;
#else
        return detail::make_output_nonblocking(fd);
#endif
    }

    inline bool restore_terminal_flags([[maybe_unused]] int fd, [[maybe_unused]] int flags) noexcept
    {
#ifdef _WIN32
        return true;
#else
        return detail::set_output_flags(flags, fd);
#endif
    }

    struct OutputSpan
    {
        const char *data = nullptr;
        size_t size = 0;
    };

    enum class OutputStatus : std::uint8_t
    {
        Written,
        Canceled, // a control request arrived first; a prefix may have reached the terminal
        Stalled,  // the budget ran out before every byte went out
        Closed,   // the terminal hung up, or the write failed for another reason
    };

    namespace detail
    {
        // Consumes the spans as bytes go out. A negative budget waits without a bound.
        inline OutputStatus write_spans(
            int fd, OutputSpan *spans, size_t count, bool cancel_on_control, [[maybe_unused]] int budget_ms
        ) noexcept
        {
#ifdef _WIN32
            for (size_t i = 0; i < count; i++)
            {
                while (spans[i].size > 0)
                {
                    if (cancel_on_control && control_requested())
                    {
                        return OutputStatus::Canceled;
                    }
                    const auto chunk = static_cast<unsigned>(std::min(spans[i].size, static_cast<size_t>(INT_MAX)));
                    const int written = _write(fd, spans[i].data, chunk);
                    if (written > 0)
                    {
                        spans[i].data += written;
                        spans[i].size -= static_cast<size_t>(written);
                    }
                    else if (written == 0 || errno != EINTR)
                    {
                        return OutputStatus::Closed;
                    }
                }
            }
            return OutputStatus::Written;
#else
            const auto start = std::chrono::steady_clock::now();
            size_t first = 0;
            for (;;)
            {
                while (first < count && spans[first].size == 0)
                {
                    first++;
                }
                if (first == count)
                {
                    return OutputStatus::Written;
                }
                if (cancel_on_control && control_requested())
                {
                    return OutputStatus::Canceled;
                }
                constexpr size_t MAX_VECTORS = 8;
                iovec vectors[MAX_VECTORS] = {};
                int used = 0;
                for (size_t i = first; i < count && used < static_cast<int>(MAX_VECTORS); i++)
                {
                    if (spans[i].size > 0)
                    {
                        // writev never writes through iov_base; POSIX declares it without const.
                        vectors[used].iov_base =
                            const_cast<char *>(spans[i].data); // NOLINT(cppcoreguidelines-pro-type-const-cast)
                        vectors[used].iov_len = spans[i].size;
                        used++;
                    }
                }
                const ssize_t written = writev(fd, vectors, used);
                if (written > 0)
                {
                    auto left = static_cast<size_t>(written);
                    while (left > 0 && first < count)
                    {
                        const size_t taken = std::min(left, spans[first].size);
                        spans[first].data += taken;
                        spans[first].size -= taken;
                        left -= taken;
                        if (spans[first].size == 0)
                        {
                            first++;
                        }
                    }
                    continue;
                }
                if (written < 0 && errno == EINTR)
                {
                    continue;
                }
                if (written < 0 && errno == EAGAIN)
                {
                    // Short slices keep a control request prompt while Ctrl+S holds the output.
                    int timeout_ms = 50;
                    if (budget_ms >= 0)
                    {
                        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                                 std::chrono::steady_clock::now() - start
                        )
                                                 .count();
                        if (elapsed >= budget_ms)
                        {
                            return OutputStatus::Stalled;
                        }
                        timeout_ms = std::min(timeout_ms, budget_ms - static_cast<int>(elapsed));
                    }
                    pollfd output = { fd, POLLOUT, 0 };
                    const int ready = poll_descriptors(&output, 1, timeout_ms);
                    if ((ready < 0 && errno != EINTR) ||
                        (ready > 0 && (static_cast<unsigned>(output.revents) &
                                       static_cast<unsigned>(POLLERR | POLLHUP | POLLNVAL)) != 0))
                    {
                        return OutputStatus::Closed;
                    }
                    continue;
                }
                // EIO after a hang-up, EPIPE, or anything else: nothing more reaches the terminal.
                return OutputStatus::Closed;
            }
#endif
        }
    } // namespace detail

    // Writes the spans in order with one gathered write per attempt, without copying them. The
    // descriptor must be nonblocking: a stopped output (Ctrl+S) is waited out in short polls.
    inline OutputStatus write_terminal_spans(int fd, OutputSpan *spans, size_t count, bool cancel_on_control) noexcept
    {
        return detail::write_spans(fd, spans, count, cancel_on_control, -1);
    }

    // Cleanup writes stay bounded and may run from a background process group.
    inline OutputStatus write_terminal_cleanup(int fd, OutputSpan *spans, size_t count, int budget_ms) noexcept
    {
#ifdef _WIN32
        return detail::write_spans(fd, spans, count, false, budget_ms);
#else
        OutputStatus status = OutputStatus::Closed;
        detail::with_sigttou_blocked(
            [&status, fd, spans, count, budget_ms]()
            {
                status = detail::write_spans(fd, spans, count, false, budget_ms);
                return true;
            }
        );
        return status;
#endif
    }

    struct TerminalSize
    {
        int cols = 80;
        int rows = 24;
        int pixel_width = 0; // zero unless the terminal reports both pixel axes
        int pixel_height = 0;
    };

    inline TerminalSize terminal_size(int fd) noexcept
    {
        TerminalSize size;
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO csbi = {};
        const auto output = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        if (GetConsoleScreenBufferInfo(output, &csbi) != 0)
        {
            const int cols = csbi.srWindow.Right - csbi.srWindow.Left + 1;
            const int rows = csbi.srWindow.Bottom - csbi.srWindow.Top + 1;
            if (cols > 0 && rows > 0)
            {
                size.cols = cols;
                size.rows = rows;
            }
        }
#else
        struct winsize ws = {};
        if (ioctl(fd, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0)
        {
            size.cols = ws.ws_col;
            size.rows = ws.ws_row;
            if (ws.ws_xpixel > 0 && ws.ws_ypixel > 0)
            {
                size.pixel_width = ws.ws_xpixel;
                size.pixel_height = ws.ws_ypixel;
            }
        }
#endif
        return size;
    }

    inline void get_terminal_size(int &cols, int &rows)
    {
#ifdef _WIN32
        // Reject failed and empty console geometry.
        CONSOLE_SCREEN_BUFFER_INFO csbi = {};
        cols = 0;
        rows = 0;
        if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi) != 0)
        {
            cols = csbi.srWindow.Right - csbi.srWindow.Left + 1;
            rows = csbi.srWindow.Bottom - csbi.srWindow.Top + 1;
        }
        // Reject empty console windows like empty POSIX geometry.
        if (cols <= 0 || rows <= 0)
        {
            cols = 80;
            rows = 24;
        }
#else
        struct winsize ws = {};
        // Some ttys omit geometry on one fd; try the others before the default.
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) != 0 || ws.ws_col == 0)
        {
            ioctl(STDIN_FILENO, TIOCGWINSZ, &ws);
        }
        if (ws.ws_col == 0)
        {
            ioctl(STDERR_FILENO, TIOCGWINSZ, &ws);
        }
        cols = ws.ws_col > 0 ? ws.ws_col : 80;
        rows = ws.ws_row > 0 ? ws.ws_row : 24;
#endif
    }

    // Return TIOCGWINSZ pixel geometry, or 0/0 when absent.
    inline void get_terminal_pixel_size(int &px_w, int &px_h)
    {
        px_w = 0;
        px_h = 0;
#ifndef _WIN32
        struct winsize ws = {};
        // Select by grid validity so grid and pixels always come from the same tty.
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) != 0 || ws.ws_col == 0)
        {
            ioctl(STDIN_FILENO, TIOCGWINSZ, &ws);
        }
        if (ws.ws_col == 0)
        {
            ioctl(STDERR_FILENO, TIOCGWINSZ, &ws);
        }
        // Never combine real pixels with a fabricated grid axis.
        if (ws.ws_col > 0 && ws.ws_row > 0 && ws.ws_xpixel > 0 && ws.ws_ypixel > 0)
        {
            px_w = ws.ws_xpixel;
            px_h = ws.ws_ypixel;
        }
#endif
    }

    // Windows requires a real console because input uses console APIs; POSIX accepts a tty.
    inline bool is_tty(int fd)
    {
#ifdef _WIN32
        DWORD mode = 0;
        return GetConsoleMode(reinterpret_cast<HANDLE>(_get_osfhandle(fd)), &mode) != 0;
#else
        return isatty(fd) != 0;
#endif
    }

    // Terminal color capability classified once at startup.
    enum class TermColor : std::uint8_t
    {
        Dumb,       // no escape support
        Palette256, // xterm-256 palette
        TrueColor,  // 24-bit SGR
    };

    namespace detail
    {
        // Environment values here are ASCII; std::tolower also needs unsigned input.
        constexpr char ascii_lower(char c) noexcept
        {
            return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        }

        constexpr bool ieq(const char *a, const char *b) noexcept
        {
            for (; *a != '\0' && *b != '\0'; ++a, ++b)
            {
                if (ascii_lower(*a) != ascii_lower(*b))
                {
                    return false;
                }
            }
            return *a == '\0' && *b == '\0';
        }

        // A simple scan is enough for short startup-only environment values.
        constexpr bool icontains(const char *hay, const char *needle) noexcept
        {
            for (;; ++hay)
            {
                const char *h = hay;
                const char *n = needle;
                while (*n != '\0' && *h != '\0' && ascii_lower(*h) == ascii_lower(*n))
                {
                    ++h;
                    ++n;
                }
                if (*n == '\0')
                {
                    return true;
                }
                if (*hay == '\0')
                {
                    return false;
                }
            }
        }

        // Match TERM families such as screen and screen-256color.
        constexpr bool istarts_with(const char *hay, const char *prefix) noexcept
        {
            for (; *prefix != '\0'; ++hay, ++prefix)
            {
                if (*hay == '\0' || ascii_lower(*hay) != ascii_lower(*prefix))
                {
                    return false;
                }
            }
            return true;
        }

        // Common TERM names that remain useful when ssh drops COLORTERM.
        inline constexpr const char *TRUECOLOR_TERMS[] = {
            "kitty", "wezterm", "alacritty", "ghostty", "foot", "contour",
        };
    } // namespace detail

    // Cap GNU screen at 256 colors; otherwise prefer COLORTERM, then TERM.
    constexpr TermColor classify_term_color(
        const char *colorterm, const char *term, TermColor unset_default, bool under_tmux, bool in_screen
    ) noexcept
    {
        const bool has_term = term != nullptr && *term != '\0';
        if (has_term && detail::ieq(term, "dumb"))
        {
            return TermColor::Dumb;
        }
        if (in_screen || (has_term && !under_tmux && detail::istarts_with(term, "screen")))
        {
            return TermColor::Palette256;
        }
        if (colorterm != nullptr && (detail::ieq(colorterm, "truecolor") || detail::ieq(colorterm, "24bit")))
        {
            return TermColor::TrueColor;
        }
        if (!has_term)
        {
            return unset_default;
        }
        if (detail::icontains(term, "-direct") || detail::icontains(term, "truecolor") ||
            detail::icontains(term, "24bit"))
        {
            return TermColor::TrueColor;
        }
        // std::any_of is not constexpr until C++20.
        for (const char *name : detail::TRUECOLOR_TERMS)
        {
            if (detail::icontains(term, name))
            {
                return TermColor::TrueColor;
            }
        }
        return TermColor::Palette256;
    }

    // Read the environment; unset TERM defaults to truecolor on Windows and 256 on POSIX.
    inline TermColor detect_term_color() noexcept
    {
        // Startup is single-threaded and the program never calls setenv.
        const char *colorterm = std::getenv("COLORTERM"); // NOLINT(concurrency-mt-unsafe)
        const char *term = std::getenv("TERM");           // NOLINT(concurrency-mt-unsafe)
        const char *tmux = std::getenv("TMUX");           // NOLINT(concurrency-mt-unsafe)
        const char *sty = std::getenv("STY");             // NOLINT(concurrency-mt-unsafe)
        const bool under_tmux = tmux != nullptr && *tmux != '\0';
        const bool in_screen = sty != nullptr && *sty != '\0';
#ifdef _WIN32
        constexpr TermColor unset_default = TermColor::TrueColor;
#else
        constexpr TermColor unset_default = TermColor::Palette256;
#endif
        return classify_term_color(colorterm, term, unset_default, under_tmux, in_screen);
    }

} // namespace platform
