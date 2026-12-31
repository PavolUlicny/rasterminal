#pragma once

#include "src/platform/control.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <string_view>

#ifdef _WIN32
#include <io.h>
#else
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
#ifdef _WIN32
        // Set once a crash handler takes over the terminal. The other threads run on for seconds
        // while Windows reports the crash, and what they write would land on the restored screen.
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): set by the handler
        inline std::atomic_bool terminal_writes_ended = {};
#else
        using TcgetattrFn = int (*)(int, termios *);
        using TcsetattrFn = int (*)(int, int, const termios *);

        inline bool set_output_flags(int flags, int fd) noexcept
        {
            int result = fcntl(fd, F_SETFL, flags);
            while (result < 0 && errno == EINTR)
            {
                result = fcntl(fd, F_SETFL, flags);
            }
            return result == 0;
        }

        inline int make_output_nonblocking(int fd) noexcept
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
#endif
    } // namespace detail

    // Disabling IXON restarts Linux output, but macOS may still require VSTART.
#ifdef _WIN32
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
                    if (terminal_writes_ended.load())
                    {
                        // Any return would let the caller go on to exit and cut the report short.
                        Sleep(INFINITE);
                    }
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

    // Cap GNU screen at 256 colors; otherwise prefer COLORTERM, then TERM. mintty has 24-bit color
    // but names itself in TERM_PROGRAM alone.
    constexpr TermColor classify_term_color(
        const char *colorterm,
        const char *term,
        TermColor unset_default,
        bool under_tmux,
        bool in_screen,
        const char *term_program = nullptr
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
        if (term_program != nullptr && detail::ieq(term_program, "mintty"))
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
        const bool truecolor = std::ranges::any_of(
            detail::TRUECOLOR_TERMS, [term](const char *name) { return detail::icontains(term, name); }
        );
        return truecolor ? TermColor::TrueColor : TermColor::Palette256;
    }

    enum class Multiplexer : std::uint8_t
    {
        No,
        Maybe,
        Yes,
    };

    // tmux or GNU screen by a TERM they set, which ssh carries. Their own variables only make it
    // likely: a terminal window started from inside one inherits them, and some users set an
    // xterm TERM inside tmux.
    inline Multiplexer multiplexer_from_environment() noexcept
    {
        // Startup is single-threaded and the program never calls setenv.
        const char *term = std::getenv("TERM"); // NOLINT(concurrency-mt-unsafe)
        const char *tmux = std::getenv("TMUX"); // NOLINT(concurrency-mt-unsafe)
        const char *sty = std::getenv("STY");   // NOLINT(concurrency-mt-unsafe)
        const auto set = [](const char *value) { return value != nullptr && *value != '\0'; };
        const auto starts = [term](std::string_view prefix)
        { return term != nullptr && std::string_view(term).starts_with(prefix); };
        if (starts("screen") || starts("tmux"))
        {
            return Multiplexer::Yes;
        }
        return set(tmux) || set(sty) ? Multiplexer::Maybe : Multiplexer::No;
    }

    inline bool any_set(std::initializer_list<const char *> names) noexcept
    {
        // Startup is single-threaded and the program never calls setenv.
        return std::ranges::any_of(
            names,
            [](const char *name)
            {
                const char *value = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
                return value != nullptr && *value != '\0';
            }
        );
    }

    // Whether the terminal is at the other end of an ssh connection.
    inline bool over_ssh() noexcept
    {
        return any_set({ "SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY" });
    }

    // Windows' console answers questions itself, also for a terminal at the other end of a connection.
#ifdef _WIN32
    inline constexpr bool CONSOLE_ANSWERS = true;
#else
    inline constexpr bool CONSOLE_ANSWERS = false;
#endif

    // Whether a multiplexer that the terminal names runs on this computer. ssh does not carry these, so
    // one at the terminal's end of the connection leaves them unset.
    inline bool multiplexer_is_here() noexcept
    {
        return any_set({ "TMUX", "STY", "ZELLIJ" });
    }

    // Read the environment; unset TERM defaults to truecolor on Windows and 256 on POSIX.
    inline TermColor detect_term_color() noexcept
    {
        // Startup is single-threaded and the program never calls setenv.
        const char *colorterm = std::getenv("COLORTERM");  // NOLINT(concurrency-mt-unsafe)
        const char *term = std::getenv("TERM");            // NOLINT(concurrency-mt-unsafe)
        const char *tmux = std::getenv("TMUX");            // NOLINT(concurrency-mt-unsafe)
        const char *sty = std::getenv("STY");              // NOLINT(concurrency-mt-unsafe)
        const char *program = std::getenv("TERM_PROGRAM"); // NOLINT(concurrency-mt-unsafe)
        const bool under_tmux = tmux != nullptr && *tmux != '\0';
        const bool in_screen = sty != nullptr && *sty != '\0';
#ifdef _WIN32
        constexpr TermColor unset_default = TermColor::TrueColor;
#else
        constexpr TermColor unset_default = TermColor::Palette256;
#endif
        return classify_term_color(colorterm, term, unset_default, under_tmux, in_screen, program);
    }

} // namespace platform
