#pragma once

#include "src/platform/shared_memory.h"
#include "src/platform/terminal_io.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <optional>
#include <string_view>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>

#include <cstdint>
#include <cwchar>
#include <string>
#endif

namespace platform
{
    inline bool enable_vt_input()
    {
#ifdef _WIN32
        HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
        DWORD mode = 0;
        return GetConsoleMode(hin, &mode) != 0 && SetConsoleMode(hin, mode | ENABLE_VIRTUAL_TERMINAL_INPUT) != 0;
#else
        return true;
#endif
    }
#ifdef _WIN32
    namespace detail
    {
        using GetConsoleModeFn = BOOL(WINAPI *)(HANDLE, LPDWORD);
        using GetConsoleOutputCPFn = UINT(WINAPI *)();
        using SetConsoleModeFn = BOOL(WINAPI *)(HANDLE, DWORD);
        using DiscardPendingInputFn = bool (*)() noexcept;

        inline bool discard_pending_standard_input() noexcept;

        // Written before the handler is registered and never changed while it is.
        inline HANDLE quick_edit_input = INVALID_HANDLE_VALUE;
        inline DWORD quick_edit_mode = 0;
        inline std::atomic_bool quick_edit_restore_pending = {};

        inline void restore_quick_edit() noexcept
        {
            if (quick_edit_restore_pending.exchange(false))
            {
                SetConsoleMode(quick_edit_input, quick_edit_mode);
            }
        }

        inline BOOL WINAPI restore_quick_edit_on_interrupt(DWORD event) noexcept
        {
            if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT)
            {
                restore_quick_edit();
            }
            // The default handler still terminates the process with STATUS_CONTROL_C_EXIT.
            return FALSE;
        }
    } // namespace detail
#else
    namespace detail
    {
        using TcflushFn = int (*)(int, int);
    } // namespace detail
#endif

    // A left click in a QuickEdit console starts a selection, and conhost holds every
    // console write until the selection ends. Mouse tracking routes clicks to the viewer
    // only after loading, so the guard clears QuickEdit from before loading until exit.
    class QuickEditGuard
    {
      public:
        QuickEditGuard() noexcept
        {
#ifdef _WIN32
            const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
            DWORD mode = 0;
            // Without ENABLE_EXTENDED_FLAGS the reported mode hides QuickEdit, so it could not be restored.
            constexpr DWORD quick_edit = ENABLE_EXTENDED_FLAGS | ENABLE_QUICK_EDIT_MODE;
            if (GetConsoleMode(input, &mode) == 0 || (mode & quick_edit) != quick_edit)
            {
                return;
            }
            detail::quick_edit_input = input;
            detail::quick_edit_mode = mode;
            detail::quick_edit_restore_pending.store(true);
            // Register first so Ctrl+C during loading cannot exit with QuickEdit off.
            if (SetConsoleCtrlHandler(detail::restore_quick_edit_on_interrupt, TRUE) == 0)
            {
                detail::quick_edit_restore_pending.store(false);
                return;
            }
            m_installed = true;
            // ConPTY asks its terminal for mouse reports while QuickEdit is off and
            // ENABLE_MOUSE_INPUT is on, so clearing both leaves that request unchanged.
            // Conhost can apply a mode and still fail, so the restore stays armed.
            SetConsoleMode(input, mode & ~static_cast<DWORD>(ENABLE_QUICK_EDIT_MODE | ENABLE_MOUSE_INPUT));
#endif
        }

        ~QuickEditGuard() noexcept
        {
#ifdef _WIN32
            if (m_installed)
            {
                detail::restore_quick_edit();
                SetConsoleCtrlHandler(detail::restore_quick_edit_on_interrupt, FALSE);
            }
#endif
        }

        QuickEditGuard(const QuickEditGuard &) = delete;
        QuickEditGuard &operator=(const QuickEditGuard &) = delete;
        QuickEditGuard(QuickEditGuard &&) = delete;
        QuickEditGuard &operator=(QuickEditGuard &&) = delete;

#ifdef _WIN32
      private:
        bool m_installed = false;
#endif
    };

    // Windows cannot restore console state after logoff or shutdown.
    class ConsoleStateGuard
    {
      public:
        ConsoleStateGuard() noexcept
        {
#ifdef _WIN32
            capture(GetConsoleMode, GetConsoleOutputCP);
#else
            capture();
#endif
        }

#ifdef _WIN32
        // A Windows console belongs to the process, so a session's descriptor selects nothing.
        explicit ConsoleStateGuard(int) noexcept { capture(GetConsoleMode, GetConsoleOutputCP); }

        ConsoleStateGuard(
            detail::GetConsoleModeFn get_mode,
            detail::GetConsoleOutputCPFn get_output_cp,
            detail::SetConsoleModeFn set_mode = SetConsoleMode,
            detail::DiscardPendingInputFn discard_pending_input = detail::discard_pending_standard_input
        ) noexcept
            : m_set_mode(set_mode), m_discard_pending_input(discard_pending_input)
        {
            capture(get_mode, get_output_cp);
        }
#else
        // A session's own terminal descriptor instead of standard input.
        explicit ConsoleStateGuard(int tty_fd) noexcept : m_fd(tty_fd) { capture(); }

        ConsoleStateGuard(
            detail::TcgetattrFn get_termios, detail::TcsetattrFn set_termios, detail::TcflushFn flush_input
        ) noexcept
            : m_get_termios(get_termios), m_set_termios(set_termios), m_flush_input(flush_input)
        {
            capture();
        }
#endif

        [[nodiscard]] bool valid() const noexcept { return m_snapshot_complete; }

        ~ConsoleStateGuard() noexcept
        {
#ifdef _WIN32
            if (!m_snapshot_complete)
            {
                return;
            }
            // Flush before restoring VT processing and the output code page.
            std::fflush(stdout);
            // Retry cleanup that disable_raw_mode could not finish.
            if (m_input_cleanup_pending)
            {
                retry_input_cleanup();
            }
            else
            {
                restore_input_mode();
            }
            SetConsoleMode(m_output, m_output_mode);
            SetConsoleOutputCP(m_output_cp);
            if (m_input_cp != 0)
            {
                SetConsoleCP(m_input_cp);
            }
#else
            if (m_restore_pending && !restore_raw_mode())
            {
                std::fputs("rasterminal: failed to restore terminal input mode\n", stderr);
            }
#endif
        }

#ifdef _WIN32
        bool restore_input_mode() noexcept
        {
            if (!m_snapshot_complete)
            {
                return false;
            }
            if (!m_input_mode_pending)
            {
                return true;
            }
            if (m_set_mode(m_input, m_input_mode) == 0)
            {
                return false;
            }
            m_input_mode_pending = false;
            return true;
        }

        void arm_input_restore() noexcept { m_input_mode_pending = m_snapshot_complete; }

        bool discard_typeahead() noexcept { return m_discard_pending_input(); }

        bool cleanup_input() noexcept
        {
            if (!m_snapshot_complete)
            {
                return false;
            }
            m_input_cleanup_pending = true;
            return retry_input_cleanup();
        }
#else
        bool enable_raw_mode() noexcept
        {
            if (!m_snapshot_complete)
            {
                return false;
            }

            termios raw = m_input_mode;
            // ICRNL would turn Enter into Ctrl+J. Under IEXTEN, macOS and the BSDs act on Ctrl+O
            // (discard all output), Ctrl+V and Ctrl+Y even without ICANON. ISIG and IXON stay.
            // VMIN=0 and VTIME=0 make idle reads return without changing file flags.
            raw.c_iflag &= ~static_cast<tcflag_t>(ICRNL);
            raw.c_lflag &= ~static_cast<tcflag_t>(ECHO | ICANON | IEXTEN);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;

            // tcsetattr can change settings before it reports failure.
            m_restore_pending = true;
            if (set_input_mode(raw))
            {
                termios applied = {};
                if (read_input_mode(applied) && input_settings_match(applied, raw))
                {
                    return true;
                }
            }
            restore_raw_mode_once();
            return false;
        }

        bool restore_raw_mode() noexcept
        {
            if (!m_snapshot_complete)
            {
                return false;
            }
            if (!m_restore_pending)
            {
                return true;
            }
            if (restore_raw_mode_once())
            {
                return true;
            }
            // Retry once because normal teardown has already sent escape cleanup.
            return restore_raw_mode_once();
        }

        bool refresh_input_mode() noexcept
        {
            if (!m_snapshot_complete || m_restore_pending)
            {
                return false;
            }
            termios current = {};
            if (!read_input_mode(current))
            {
                return false;
            }
            m_input_mode = current;
            return true;
        }

        // cppcheck-suppress unusedFunction
        [[nodiscard]] bool raw_mode_restore_pending() const noexcept { return m_restore_pending; }
#endif

        ConsoleStateGuard(const ConsoleStateGuard &) = delete;
        ConsoleStateGuard &operator=(const ConsoleStateGuard &) = delete;
        ConsoleStateGuard(ConsoleStateGuard &&) = delete;
        ConsoleStateGuard &operator=(ConsoleStateGuard &&) = delete;

      private:
        friend class TerminalRestore;

#ifdef _WIN32
        bool retry_input_cleanup() noexcept;

        void capture(detail::GetConsoleModeFn get_mode, detail::GetConsoleOutputCPFn get_output_cp) noexcept
        {
            m_snapshot_complete = false;
            const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
            const HANDLE output = GetStdHandle(STD_OUTPUT_HANDLE);
            DWORD input_mode = 0;
            DWORD output_mode = 0;
            if (get_mode(input, &input_mode) == 0 || get_mode(output, &output_mode) == 0)
            {
                return;
            }
            const UINT output_cp = get_output_cp();
            if (output_cp == 0)
            {
                return;
            }

            m_input = input;
            m_output = output;
            m_input_mode = input_mode;
            m_output_mode = output_mode;
            m_output_cp = output_cp;
            m_input_cp = GetConsoleCP();
            m_input_mode_pending = true;
            m_snapshot_complete = true;
        }

        HANDLE m_input = INVALID_HANDLE_VALUE;
        HANDLE m_output = INVALID_HANDLE_VALUE;
        DWORD m_input_mode = 0;
        DWORD m_output_mode = 0;
        bool m_input_mode_pending = false;
        bool m_input_cleanup_pending = false;
        UINT m_output_cp = 0;
        // 0 when the console did not report it, which leaves it alone.
        UINT m_input_cp = 0;
        detail::SetConsoleModeFn m_set_mode = SetConsoleMode;
        detail::DiscardPendingInputFn m_discard_pending_input = detail::discard_pending_standard_input;
#else
        bool read_input_mode(termios &mode) noexcept
        {
            int result = m_get_termios(m_fd, &mode);
            while (result != 0 && errno == EINTR)
            {
                result = m_get_termios(m_fd, &mode);
            }
            return result == 0;
        }

        void capture() noexcept { m_snapshot_complete = read_input_mode(m_input_mode); }

        static bool input_settings_match(const termios &actual, const termios &expected) noexcept
        {
            constexpr auto local = static_cast<tcflag_t>(ECHO | ICANON | IEXTEN);
            constexpr auto input = static_cast<tcflag_t>(ICRNL);
            return (actual.c_lflag & local) == (expected.c_lflag & local) &&
                   (actual.c_iflag & input) == (expected.c_iflag & input) && actual.c_cc[VMIN] == expected.c_cc[VMIN] &&
                   actual.c_cc[VTIME] == expected.c_cc[VTIME];
        }

        static tcflag_t persistent_local_flags(tcflag_t flags) noexcept
        {
#ifdef PENDIN
            // Flushing input can clear PENDIN, notably on macOS.
            flags &= ~static_cast<tcflag_t>(PENDIN);
#endif
            return flags;
        }

        static bool terminal_settings_match(const termios &actual, const termios &expected) noexcept
        {
            return actual.c_iflag == expected.c_iflag && actual.c_oflag == expected.c_oflag &&
                   actual.c_cflag == expected.c_cflag &&
                   persistent_local_flags(actual.c_lflag) == persistent_local_flags(expected.c_lflag) &&
                   std::memcmp(actual.c_cc, expected.c_cc, sizeof actual.c_cc) == 0 &&
                   cfgetispeed(&actual) == cfgetispeed(&expected) && cfgetospeed(&actual) == cfgetospeed(&expected);
        }

        bool restore_raw_mode_once() noexcept
        {
            return detail::with_sigttou_blocked(
                [this]()
                {
                    if (!set_input_mode(m_input_mode))
                    {
                        return false;
                    }
                    termios restored = {};
                    if (!read_input_mode(restored) || !terminal_settings_match(restored, m_input_mode))
                    {
                        return false;
                    }
                    m_restore_pending = false;
                    return true;
                }
            );
        }

        bool set_input_mode(const termios &mode) noexcept
        {
            // TCSAFLUSH can block under flow control, so flush input separately.
            int result = m_set_termios(m_fd, TCSANOW, &mode);
            while (result != 0 && errno == EINTR)
            {
                result = m_set_termios(m_fd, TCSANOW, &mode);
            }
            if (result != 0)
            {
                return false;
            }
            result = m_flush_input(m_fd, TCIFLUSH);
            while (result != 0 && errno == EINTR)
            {
                result = m_flush_input(m_fd, TCIFLUSH);
            }
            return result == 0;
        }

        int m_fd = STDIN_FILENO;
        termios m_input_mode = {};
        bool m_restore_pending = false;
        detail::TcgetattrFn m_get_termios = tcgetattr;
        detail::TcsetattrFn m_set_termios = tcsetattr;
        detail::TcflushFn m_flush_input = tcflush;
#endif
        bool m_snapshot_complete = false;
    };

#ifdef _WIN32
    namespace detail
    {
        // The code page Utf8ConsoleOutput replaced, or 0. Lock-free, so a handler may take it.
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): read by the handler
        inline std::atomic<UINT> replaced_output_cp = {};
        static_assert(std::atomic<UINT>::is_always_lock_free);

        inline void restore_output_cp() noexcept
        {
            const UINT code_page = replaced_output_cp.exchange(0);
            if (code_page != 0)
            {
                SetConsoleOutputCP(code_page);
            }
        }

        inline BOOL WINAPI restore_output_cp_on_event(DWORD event) noexcept
        {
            // With the app's interrupt hook installed, Ctrl+C ends the program normally and the
            // guard restores on the way out.
            if ((event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT) && console_input_thread.load() != nullptr)
            {
                return FALSE;
            }
            restore_output_cp();
            // The next handler, or the default one, still ends the process.
            return FALSE;
        }

        inline bool is_console(FILE *stream) noexcept
        {
            const intptr_t handle = _get_osfhandle(_fileno(stream));
            DWORD mode = 0;
            return handle != -1 && GetConsoleMode(reinterpret_cast<HANDLE>(handle), &mode) != 0;
        }
    } // namespace detail
#endif

    // Shows what the program writes to the console in UTF-8, the encoding of every message and
    // report, while it lives. The console's own code page garbles anything outside ASCII, so it
    // becomes UTF-8, and comes back at exit and when a console event ends the process, since the
    // console is shared with the shell. The CRT re-encodes text-mode console writes byte by byte
    // in its own locale, whatever the code page, so the console streams are binary meanwhile: the
    // bytes reach the console as written, and the console starts a new line on a lone \n itself.
    // It does that only with processed output, which another program may have left off, so that
    // goes on meanwhile too; a console event that ends the process leaves it on.
    // An unbuffered console stream can split a character across writes, which conhost joins
    // again (Wine's console does not). Nothing happens on POSIX or for streams that are not a
    // console.
    class Utf8ConsoleOutput
    {
      public:
#ifdef _WIN32
        explicit Utf8ConsoleOutput(FILE *out = stdout, FILE *err = stderr) noexcept
        {
            bool any_console = false;
            for (size_t i = 0; i < std::size(m_streams); ++i)
            {
                FILE *stream = i == 0 ? out : err;
                if (stream == nullptr || !detail::is_console(stream))
                {
                    continue;
                }
                any_console = true;
                std::fflush(stream);
                const auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream)));
                DWORD mode = 0;
                if (GetConsoleMode(handle, &mode) != 0 && (mode & ENABLE_PROCESSED_OUTPUT) == 0 &&
                    SetConsoleMode(handle, mode | ENABLE_PROCESSED_OUTPUT) != 0)
                {
                    m_mode_handles[i] = handle;
                    m_saved_modes[i] = mode;
                }
                const int previous = _setmode(_fileno(stream), _O_BINARY);
                if (previous != -1)
                {
                    m_streams[i] = stream;
                    m_modes[i] = previous;
                }
            }
            const UINT previous = any_console ? GetConsoleOutputCP() : 0;
            if (previous == 0 || previous == CP_UTF8)
            {
                return;
            }
            detail::replaced_output_cp.store(previous);
            if (SetConsoleCtrlHandler(detail::restore_output_cp_on_event, TRUE) == 0)
            {
                detail::replaced_output_cp.store(0);
                return;
            }
            if (SetConsoleOutputCP(CP_UTF8) == 0)
            {
                SetConsoleCtrlHandler(detail::restore_output_cp_on_event, FALSE);
                detail::replaced_output_cp.store(0);
                return;
            }
            m_previous_cp = previous;
        }

        ~Utf8ConsoleOutput() noexcept
        {
            for (size_t i = 0; i < std::size(m_streams); ++i)
            {
                if (m_streams[i] != nullptr)
                {
                    std::fflush(m_streams[i]);
                    _setmode(_fileno(m_streams[i]), m_modes[i]);
                }
            }
            // Backwards: when both streams share a console, the first one saved its mode.
            for (size_t i = std::size(m_mode_handles); i-- > 0;)
            {
                if (m_mode_handles[i] != nullptr)
                {
                    SetConsoleMode(m_mode_handles[i], m_saved_modes[i]);
                }
            }
            if (m_previous_cp == 0)
            {
                return;
            }
            SetConsoleCtrlHandler(detail::restore_output_cp_on_event, FALSE);
            // A handler that already ran restored it.
            if (detail::replaced_output_cp.exchange(0) != 0)
            {
                SetConsoleOutputCP(m_previous_cp);
            }
        }
#else
        Utf8ConsoleOutput() noexcept = default;
        ~Utf8ConsoleOutput() noexcept = default;
#endif

        Utf8ConsoleOutput(const Utf8ConsoleOutput &) = delete;
        Utf8ConsoleOutput &operator=(const Utf8ConsoleOutput &) = delete;
        Utf8ConsoleOutput(Utf8ConsoleOutput &&) = delete;
        Utf8ConsoleOutput &operator=(Utf8ConsoleOutput &&) = delete;

#ifdef _WIN32
      private:
        FILE *m_streams[2] = {};
        int m_modes[2] = {};
        HANDLE m_mode_handles[2] = {};
        DWORD m_saved_modes[2] = {};
        UINT m_previous_cp = 0;
#endif
    };

    inline bool init_console_output()
    {
#ifdef _WIN32
        HANDLE hout = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode = 0;
        // Processed output is a documented prerequisite for VT output.
        if (GetConsoleMode(hout, &mode) == 0)
        {
            return false;
        }
        if (SetConsoleMode(hout, mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING) == 0)
        {
            return false;
        }
        // ConsoleStateGuard captured the old code page before this call.
        return SetConsoleOutputCP(65001) != 0;
#else
        return true;
#endif
    }

    inline bool enable_raw_mode(ConsoleStateGuard *console_state = nullptr)
    {
#ifdef _WIN32
        if (!init_console_output())
        {
            return false;
        }
        HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
        DWORD mode = 0;
        // Disable cooked input so VT escapes reach the byte reader. Without VT input the console
        // sends keys as scan codes and drops mouse reports and replies. Window input queues a
        // record on a resize, which ends wait_for_input.
        constexpr DWORD added = ENABLE_PROCESSED_INPUT | ENABLE_WINDOW_INPUT | ENABLE_VIRTUAL_TERMINAL_INPUT;
        constexpr DWORD removed = ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT;
        if (GetConsoleMode(hin, &mode) == 0 || SetConsoleMode(hin, (mode | added) & ~removed) == 0)
        {
            return false;
        }
        if (console_state != nullptr)
        {
            console_state->arm_input_restore();
            // _getch encodes a key's character in the console's input code page, so a non-ASCII
            // key comes as UTF-8 only under 65001. The guard restores the old one.
            SetConsoleCP(65001);
        }
        // Drop typeahead as POSIX TCIFLUSH does, before a wake record can be queued.
        const bool discarded =
            console_state != nullptr ? console_state->discard_typeahead() : detail::discard_pending_standard_input();
        if (!discarded)
        {
            return false;
        }
        detail::arm_console_input_wake();
        return true;
#else
        // Do not set O_NONBLOCK: tty stdio fds may share an open description.
        return console_state != nullptr && console_state->enable_raw_mode();
#endif
    }

#ifdef _WIN32
    namespace detail
    {
        inline bool drain_console_input_records_nowait(HANDLE input, DWORD remaining) noexcept
        {
            using ReadConsoleInputExWFn = BOOL(WINAPI *)(HANDLE, PINPUT_RECORD, DWORD, LPDWORD, USHORT);
            const HMODULE kernel32 = GetModuleHandleW(L"kernel32.dll");
            const FARPROC address = kernel32 == nullptr ? nullptr : GetProcAddress(kernel32, "ReadConsoleInputExW");
            static_assert(sizeof address == sizeof(ReadConsoleInputExWFn));
            ReadConsoleInputExWFn read_nowait = nullptr;
            std::memcpy(&read_nowait, &address, sizeof read_nowait);
            if (read_nowait == nullptr)
            {
                return false;
            }

            INPUT_RECORD records[64];
            while (remaining > 0)
            {
                constexpr DWORD capacity = static_cast<DWORD>(sizeof records / sizeof *records);
                const DWORD requested = std::min(remaining, capacity);
                DWORD read = 0;
                constexpr USHORT read_nowait_flag = 0x0002;
                if (read_nowait(input, records, requested, &read, read_nowait_flag) == 0)
                {
                    return false;
                }
                // NOWAIT avoids blocking if another reader consumes the snapshot.
                if (read == 0)
                {
                    return true;
                }
                remaining -= read;
            }
            return true;
        }

        inline bool drain_console_input_snapshot(HANDLE input) noexcept
        {
            DWORD pending_records = 0;
            return GetNumberOfConsoleInputEvents(input, &pending_records) != 0 &&
                   drain_console_input_records_nowait(input, pending_records);
        }

        inline bool discard_pending_console_input(HANDLE standard_input, HANDLE writable_input) noexcept
        {
            if (writable_input == INVALID_HANDLE_VALUE)
            {
                // GENERIC_READ is enough for ReadConsoleInputEx to remove records.
                return drain_console_input_snapshot(standard_input);
            }
            return FlushConsoleInputBuffer(writable_input) != 0 || drain_console_input_snapshot(writable_input);
        }

        inline bool discard_pending_standard_input() noexcept
        {
            HANDLE input = CreateFileW(
                L"CONIN$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0,
                nullptr
            );
            const bool discarded = discard_pending_console_input(GetStdHandle(STD_INPUT_HANDLE), input);
            if (input != INVALID_HANDLE_VALUE)
            {
                CloseHandle(input);
            }
            return discarded;
        }
    } // namespace detail

    inline bool ConsoleStateGuard::retry_input_cleanup() noexcept
    {
        if (!restore_input_mode())
        {
            return false;
        }
        if (!m_discard_pending_input())
        {
            return false;
        }
        m_input_cleanup_pending = false;
        return true;
    }
#endif

    inline bool disable_raw_mode(ConsoleStateGuard *console_state = nullptr)
    {
#ifdef _WIN32
        detail::disarm_console_input_wake();
        if (console_state != nullptr)
        {
            // Leave failed cleanup armed for the guard's destructor.
            return console_state->cleanup_input();
        }
        return detail::discard_pending_standard_input();
#else
        return console_state != nullptr && console_state->restore_raw_mode();
#endif
    }

    inline bool resume_raw_mode(ConsoleStateGuard &console_state)
    {
#ifdef _WIN32
        return enable_raw_mode(&console_state);
#else
        return console_state.refresh_input_mode() && console_state.enable_raw_mode();
#endif
    }

    // The startup query needs replies unechoed and unbuffered (POSIX) and VT sequences in both
    // directions (Windows). Nothing visible changes. Only POSIX changes the guard.
    // cppcheck-suppress constParameterReference
    inline bool begin_query_mode(ConsoleStateGuard &console)
    {
#ifdef _WIN32
        return console.valid() && init_console_output() && enable_vt_input();
#else
        return console.enable_raw_mode();
#endif
    }

    inline bool end_query_mode(ConsoleStateGuard &console)
    {
#ifdef _WIN32
        return console.restore_input_mode();
#else
        return console.restore_raw_mode();
#endif
    }

    // The Windows console keeps its title outside the escape stream. Elsewhere set() returns
    // false and the caller sends the title as escapes.
    class ConsoleTitle
    {
      public:
        ConsoleTitle() = default;
        ~ConsoleTitle() = default;

        // NOLINTNEXTLINE(readability-convert-member-functions-to-static): Windows keeps the saved title
        bool set([[maybe_unused]] std::string_view utf8)
        {
#ifdef _WIN32
            if (utf8.size() > static_cast<size_t>(INT_MAX))
            {
                return false;
            }
            const int count = static_cast<int>(utf8.size());
            const int wide_count = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), count, nullptr, 0);
            std::wstring wide(static_cast<size_t>(wide_count), L'\0');
            if (count > 0 &&
                (wide_count <= 0 ||
                 MultiByteToWideChar(CP_UTF8, 0, utf8.data(), count, wide.data(), wide_count) != wide_count))
            {
                return false;
            }
            if (!m_saved)
            {
                // A zero return is also an empty title, which restores as empty.
                std::wstring previous(MAX_TITLE, L'\0');
                const DWORD copied = GetConsoleTitleW(previous.data(), static_cast<DWORD>(previous.size()));
                previous.resize(std::min<size_t>(copied, MAX_TITLE - 1));
                m_previous = std::move(previous);
                m_saved = true;
            }
            return SetConsoleTitleW(wide.c_str()) != 0;
#else
            return false;
#endif
        }

        void restore() noexcept
        {
#ifdef _WIN32
            if (m_saved)
            {
                SetConsoleTitleW(m_previous.c_str());
                m_saved = false;
            }
#endif
        }

        ConsoleTitle(const ConsoleTitle &) = delete;
        ConsoleTitle &operator=(const ConsoleTitle &) = delete;
        ConsoleTitle(ConsoleTitle &&) = delete;
        ConsoleTitle &operator=(ConsoleTitle &&) = delete;

#ifdef _WIN32
        // Restore handlers copy the saved title into a fixed slot of this many characters.
        static constexpr size_t MAX_TITLE = 1024;

      private:
        friend class TerminalRestore;
        std::wstring m_previous;
        bool m_saved = false;
#endif
    };

    namespace detail
    {
        // What a restore handler needs, prepared ahead because a handler may not allocate. The
        // owner fills the slot that is not published and then publishes it, so a handler never
        // reads a half-written slot.
        struct TerminalRestoreSlot
        {
            char bytes[256] = {};
            size_t size = 0;
#ifdef _WIN32
            HANDLE output_file = INVALID_HANDLE_VALUE;
            HANDLE input = INVALID_HANDLE_VALUE;
            HANDLE output = INVALID_HANDLE_VALUE;
            DWORD input_mode = 0;
            DWORD output_mode = 0;
            UINT output_cp = 0;
            UINT input_cp = 0;
            bool restore_modes = false;
            wchar_t title[ConsoleTitle::MAX_TITLE] = {};
            bool restore_title = false;
#else
            int out_fd = -1;
            int tty_fd = -1;
            termios mode = {};
            bool restore_mode = false;
#endif
        };

        // NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): read by restore handlers
        inline TerminalRestoreSlot terminal_restore_slots[2] = {};
        // The published slot, or -1. Lock-free, so a signal handler may use it.
        inline std::atomic_int terminal_restore_slot{ -1 };
        inline bool terminal_restore_installed = false;
#ifndef _WIN32
        // Set by the first thread that a fatal signal stops.
        inline std::atomic_bool restoring_on_signal = {};
        static_assert(std::atomic_bool::is_always_lock_free);
#endif
        // NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)
        static_assert(std::atomic_int::is_always_lock_free);

#ifdef _WIN32
        inline void restore_session_console() noexcept
        {
            const int slot = terminal_restore_slot.exchange(-1);
            if (slot >= 0)
            {
                const TerminalRestoreSlot &restore = terminal_restore_slots[slot];
                DWORD written = 0;
                WriteFile(restore.output_file, restore.bytes, static_cast<DWORD>(restore.size), &written, nullptr);
                if (restore.restore_modes)
                {
                    SetConsoleMode(restore.input, restore.input_mode);
                    SetConsoleMode(restore.output, restore.output_mode);
                    SetConsoleOutputCP(restore.output_cp);
                    if (restore.input_cp != 0)
                    {
                        SetConsoleCP(restore.input_cp);
                    }
                }
                if (restore.restore_title)
                {
                    SetConsoleTitleW(restore.title);
                }
            }
        }

        inline BOOL WINAPI restore_console_on_event(DWORD event) noexcept
        {
            // With the app's interrupt hook installed, Ctrl+C ends the loop and the session
            // restores on the way out.
            if ((event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT) && console_input_thread.load() != nullptr)
            {
                return FALSE;
            }
            restore_session_console();
            // The next handler, or the default one, still ends the process.
            return FALSE;
        }

        // The thread that crashed first, or 0.
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): read by crash handlers
        inline std::atomic<DWORD> crash_thread = {};

        // The order in which the event handlers run: the session saved the console state after
        // the other two had changed it.
        inline void restore_console_after_crash() noexcept
        {
            DWORD first = 0;
            const DWORD self = GetCurrentThreadId();
            if (!crash_thread.compare_exchange_strong(first, self) && first != self)
            {
                // Going on would end the process before the first thread has restored everything.
                // The first may pass again: an uncaught exception ends in an abort.
                Sleep(INFINITE);
            }
            terminal_writes_ended.store(true);
            restore_session_console();
            restore_quick_edit();
            restore_output_cp();
        }

        // The C runtime's filter, which turns an uncaught exception into std::terminate.
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): owned by CrashRestore
        inline LPTOP_LEVEL_EXCEPTION_FILTER previous_exception_filter = nullptr;

        inline LONG WINAPI restore_console_on_exception(EXCEPTION_POINTERS *exception) noexcept
        {
            restore_console_after_crash();
            const DWORD code = exception->ExceptionRecord->ExceptionCode;
            if (code == EXCEPTION_STACK_OVERFLOW)
            {
                // Windows Error Reporting walks the whole stack, which for LOAD_STACK_BYTES keeps
                // the shell waiting for up to half a minute.
                TerminateProcess(GetCurrentProcess(), code);
            }
            return previous_exception_filter != nullptr ? previous_exception_filter(exception)
                                                        : EXCEPTION_CONTINUE_SEARCH;
        }

        inline void restore_console_on_abort(int /*signal*/) noexcept
        {
            // The C runtime removes the handler before it calls it, and an abort on another thread
            // would end the process during the restore. One at the same instant still does.
            std::signal(SIGABRT, restore_console_on_abort);
            restore_console_after_crash();
        }
#else
        inline constexpr int RESTORE_SIGNALS[] = { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT, SIGTERM, SIGHUP };
        // NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): owned by TerminalRestore
        inline struct sigaction restore_previous_actions[std::size(RESTORE_SIGNALS)] = {};
        inline bool restore_handler_set[std::size(RESTORE_SIGNALS)] = {};
        // NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

        // A dying process waits at most about a second for a stalled terminal.
        inline void write_restore_bytes(int fd, const char *data, size_t size) noexcept
        {
            int waits = 0;
            while (size > 0 && waits < 20)
            {
                const ssize_t written = write(fd, data, size);
                if (written > 0)
                {
                    data += written;
                    size -= static_cast<size_t>(written);
                }
                else if (written < 0 && errno == EAGAIN)
                {
                    pollfd output = { fd, POLLOUT, 0 };
                    poll_descriptors(&output, 1, 50);
                    waits++;
                }
                else if (written == 0 || errno != EINTR)
                {
                    return;
                }
            }
        }

        // Async-signal-safe: only atomics, pause, tcsetattr, write, poll, shm_unlink (see
        // unlink_remembered_shm), sigaction and raise. Answers still on their way from the terminal reach
        // the shell, since a handler must not wait for a slow line.
        inline void restore_terminal_on_signal(int number) noexcept
        {
            // A second thread that crashes meanwhile would end the process before the first has
            // restored everything.
            while (restoring_on_signal.exchange(true))
            {
                pause();
            }
            // The handler returns after raise, and an unlink of a name already removed sets errno;
            // a successful raise leaves it alone.
            const int saved_errno = errno;
            const int slot = terminal_restore_slot.exchange(-1);
            if (slot >= 0)
            {
                const TerminalRestoreSlot &restore = terminal_restore_slots[slot];
                if (restore.restore_mode)
                {
                    // Clearing IXON restarts output stopped by Ctrl+S, as
                    // restart_terminal_output_for_cleanup does.
                    termios running = restore.mode;
                    running.c_iflag &= ~static_cast<tcflag_t>(IXON);
                    tcsetattr(restore.tty_fd, TCSANOW, &running);
                }
                write_restore_bytes(restore.out_fd, restore.bytes, restore.size);
                if (restore.restore_mode)
                {
                    tcsetattr(restore.tty_fd, TCSANOW, &restore.mode);
                }
            }
            unlink_remembered_shm();
            struct sigaction action = {};
            action.sa_handler = SIG_DFL;
            sigemptyset(&action.sa_mask);
            sigaction(number, &action, nullptr);
            // The signal stays blocked until this handler returns, then the default action runs.
            // A fault re-executes its instruction and arrives again by itself.
            errno = saved_errno;
            std::raise(number);
        }
#endif
    } // namespace detail

    // Restores the console when the process crashes: what Utf8ConsoleOutput, QuickEditGuard and
    // the session changed. Windows ends the process without calling any handler after heap
    // corruption, a fast-fail or an invalid argument to the C runtime. Nothing happens on POSIX,
    // where TerminalRestore takes the fatal signals. Make one on the main thread, before the
    // console changes.
    class CrashRestore
    {
      public:
#ifdef _WIN32
        CrashRestore() noexcept : m_previous_abort(std::signal(SIGABRT, detail::restore_console_on_abort))
        {
            detail::previous_exception_filter = SetUnhandledExceptionFilter(detail::restore_console_on_exception);
        }

        ~CrashRestore() noexcept
        {
            SetUnhandledExceptionFilter(detail::previous_exception_filter);
            if (m_previous_abort != SIG_ERR)
            {
                std::signal(SIGABRT, m_previous_abort);
            }
        }
#else
        CrashRestore() noexcept = default;
        ~CrashRestore() noexcept = default;
#endif

        CrashRestore(const CrashRestore &) = delete;
        CrashRestore &operator=(const CrashRestore &) = delete;
        CrashRestore(CrashRestore &&) = delete;
        CrashRestore &operator=(CrashRestore &&) = delete;

#ifdef _WIN32
      private:
        CrashHandlerStack m_stack;
        void (*m_previous_abort)(int);
#endif
    };

    // Restores a session's terminal when the process dies: from a fatal signal, SIGTERM or
    // SIGHUP on POSIX, and from a console control event or, under CrashRestore, a crash on
    // Windows. One instance per process installs handlers; arm() on any other instance does
    // nothing. On POSIX the thread that installs them also destroys the instance.
    class TerminalRestore
    {
      public:
        TerminalRestore() noexcept = default;

        ~TerminalRestore() noexcept
        {
            if (!m_installed)
            {
                return;
            }
            disarm();
#ifdef _WIN32
            SetConsoleCtrlHandler(detail::restore_console_on_event, FALSE);
#else
            for (size_t i = 0; i < std::size(detail::RESTORE_SIGNALS); i++)
            {
                if (detail::restore_handler_set[i])
                {
                    sigaction(detail::RESTORE_SIGNALS[i], &detail::restore_previous_actions[i], nullptr);
                    detail::restore_handler_set[i] = false;
                }
            }
#endif
            detail::terminal_restore_installed = false;
        }

        bool install() noexcept
        {
            if (detail::terminal_restore_installed)
            {
                return false;
            }
#ifdef _WIN32
            if (SetConsoleCtrlHandler(detail::restore_console_on_event, TRUE) == 0)
            {
                return false;
            }
#else
            struct sigaction action = {};
            action.sa_handler = detail::restore_terminal_on_signal;
            // A thread that overflowed its stack has no room left on it for the handler.
            action.sa_flags = SA_ONSTACK;
            // SIGTTOU stays blocked so tcsetattr works from a background process group.
            if (sigemptyset(&action.sa_mask) != 0 || sigaddset(&action.sa_mask, SIGTTOU) != 0)
            {
                return false;
            }
            if (!std::ranges::all_of(
                    detail::RESTORE_SIGNALS, [&action](int number) { return sigaddset(&action.sa_mask, number) == 0; }
                ))
            {
                return false;
            }
            m_crash_stack.emplace();
            for (size_t i = 0; i < std::size(detail::RESTORE_SIGNALS); i++)
            {
                struct sigaction &previous = detail::restore_previous_actions[i];
                // A signal ignored at startup (nohup) stays ignored.
                if (sigaction(detail::RESTORE_SIGNALS[i], nullptr, &previous) != 0 || previous.sa_handler == SIG_IGN)
                {
                    continue;
                }
                detail::restore_handler_set[i] = sigaction(detail::RESTORE_SIGNALS[i], &action, nullptr) == 0;
            }
#endif
            detail::terminal_restore_installed = true;
            m_installed = true;
            return true;
        }

        // Publishes what a handler restores: the bytes that undo the session's escapes, the
        // console state the guard saved and, on Windows, the title saved before set().
        void
        arm(const ConsoleStateGuard &console,
            [[maybe_unused]] const ConsoleTitle &title,
            [[maybe_unused]] int out_fd,
            std::string_view bytes) const noexcept
        {
            if (!m_installed)
            {
                return;
            }
            const int next = detail::terminal_restore_slot.load() == 0 ? 1 : 0;
            detail::TerminalRestoreSlot &slot = detail::terminal_restore_slots[next];
            slot.size = std::min(bytes.size(), sizeof slot.bytes);
            std::memcpy(slot.bytes, bytes.data(), slot.size);
#ifdef _WIN32
            slot.output_file = reinterpret_cast<HANDLE>(_get_osfhandle(out_fd));
            slot.restore_modes = console.m_snapshot_complete;
            slot.input = console.m_input;
            slot.output = console.m_output;
            slot.input_mode = console.m_input_mode;
            slot.output_mode = console.m_output_mode;
            slot.output_cp = console.m_output_cp;
            slot.input_cp = console.m_input_cp;
            slot.restore_title = title.m_saved;
            const size_t kept = std::min(title.m_previous.size(), ConsoleTitle::MAX_TITLE - 1);
            std::wmemcpy(slot.title, title.m_previous.c_str(), kept);
            slot.title[kept] = L'\0';
#else
            slot.out_fd = out_fd;
            slot.tty_fd = console.m_fd;
            slot.mode = console.m_input_mode;
            slot.restore_mode = console.m_snapshot_complete;
#endif
            detail::terminal_restore_slot.store(next);
        }

        void disarm() const noexcept
        {
            if (m_installed)
            {
                detail::terminal_restore_slot.store(-1);
            }
        }

        TerminalRestore(const TerminalRestore &) = delete;
        TerminalRestore &operator=(const TerminalRestore &) = delete;
        TerminalRestore(TerminalRestore &&) = delete;
        TerminalRestore &operator=(TerminalRestore &&) = delete;

      private:
        bool m_installed = false;
#ifndef _WIN32
        std::optional<CrashHandlerStack> m_crash_stack;
#endif
    };
} // namespace platform
