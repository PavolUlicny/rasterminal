#pragma once

#include "src/platform/wait_event.h"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#include <iterator>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <conio.h>
#include <cstdio>
#include <io.h>
#include <windows.h>
// Windows defines near and far as macros.
#undef near
#undef far
#else
#include <cerrno>
#include <fcntl.h>
#include <memory>
#include <new>
#include <poll.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/select.h>
#endif
#endif

namespace platform
{
#ifndef _WIN32
    // poll() for the terminal descriptors. macOS poll() answers POLLNVAL for /dev/tty, which the
    // session opens, so Apple waits with select() and reports only POLLIN and POLLOUT; a hang-up
    // shows as readiness and the next read or write sees it.
    inline int poll_descriptors(pollfd *fds, nfds_t count, int timeout_ms) noexcept
    {
#ifdef __APPLE__
        fd_set readable;
        fd_set writable;
        FD_ZERO(&readable);
        FD_ZERO(&writable);
        int top = -1;
        for (nfds_t i = 0; i < count; ++i)
        {
            fds[i].revents = 0;
            const int fd = fds[i].fd;
            if (fd < 0)
            {
                continue;
            }
            if (fd >= FD_SETSIZE)
            {
                errno = EINVAL;
                return -1;
            }
            if ((static_cast<unsigned>(fds[i].events) & static_cast<unsigned>(POLLIN)) != 0)
            {
                FD_SET(fd, &readable);
            }
            if ((static_cast<unsigned>(fds[i].events) & static_cast<unsigned>(POLLOUT)) != 0)
            {
                FD_SET(fd, &writable);
            }
            top = fd > top ? fd : top;
        }
        timeval timeout = { .tv_sec = timeout_ms / 1000, .tv_usec = (timeout_ms % 1000) * 1000 };
        const int ready = select(top + 1, &readable, &writable, nullptr, timeout_ms < 0 ? nullptr : &timeout);
        if (ready <= 0)
        {
            return ready;
        }
        int descriptors = 0;
        for (nfds_t i = 0; i < count; ++i)
        {
            const int fd = fds[i].fd;
            const bool in = fd >= 0 && FD_ISSET(fd, &readable);
            const bool out = fd >= 0 && FD_ISSET(fd, &writable);
            fds[i].revents = static_cast<short>((in ? POLLIN : 0) | (out ? POLLOUT : 0));
            descriptors += fds[i].revents != 0 ? 1 : 0;
        }
        return descriptors;
#else
        return ::poll(fds, count, timeout_ms);
#endif
    }
#endif

    namespace detail
    {
#ifdef _WIN32
        using InterruptFlag = std::atomic_bool;
#else
        using InterruptFlag = volatile std::sig_atomic_t;
#endif
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): shared by the control handler and main
        inline InterruptFlag interrupt_flag = {};
#ifndef _WIN32
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): main-thread signal requests
        inline volatile std::sig_atomic_t suspend_flag = 0;
#endif
    } // namespace detail

    [[nodiscard]] inline bool interrupt_requested() noexcept
    {
#ifdef _WIN32
        return detail::interrupt_flag.load(std::memory_order_acquire);
#else
        return detail::interrupt_flag != 0;
#endif
    }

    [[nodiscard]] inline bool suspend_requested() noexcept
    {
#ifdef _WIN32
        return false;
#else
        return detail::suspend_flag != 0;
#endif
    }

    [[nodiscard]] inline bool control_requested() noexcept
    {
        return interrupt_requested() || suspend_requested();
    }

    // What a read does once an interrupt was requested.
    enum class OnInterrupt : uint8_t
    {
        Stop,
        GoOn,
    };

    namespace detail
    {
#ifdef _WIN32
        inline std::atomic_bool console_input_wake_enabled = {};
        inline std::atomic_uint console_input_wake_handlers = {};
        // Only the thread whose handle is passed to cancellation may set this.
        inline std::atomic_bool console_input_read_active = {};
        // The thread that installed the interrupt handler, set while it is installed.
        inline std::atomic<HANDLE> console_input_thread = {};
        // The thread that reads the console in its place, while there is one.
        inline std::atomic<HANDLE> console_reader_thread = {};
        // Set by the interrupt handler to end wait_for_event. Resets itself, and stays open for the
        // life of the process.
        inline std::atomic<HANDLE> wake_event = {};

        using CancelSynchronousIoFn = BOOL(WINAPI *)(HANDLE);

        inline bool cancel_console_input_read(HANDLE input_thread, CancelSynchronousIoFn cancel) noexcept
        {
            if (input_thread == nullptr)
            {
                return false;
            }
            while (console_input_read_active.load())
            {
                if (cancel(input_thread) == 0)
                {
                    if (GetLastError() != ERROR_NOT_FOUND)
                    {
                        return false;
                    }
                    // The reader may start a console request after checking the flag.
                    Sleep(0);
                    continue;
                }
                // The cancel may hit a _getch mode request instead of the read. Waiting
                // makes a retry unlikely to hit the mode restore.
                const ULONGLONG settle_deadline = GetTickCount64() + 50;
                while (console_input_read_active.load() && GetTickCount64() < settle_deadline)
                {
                    Sleep(1);
                }
            }
            return true;
        }

        inline bool wake_console_input(HANDLE input, HANDLE input_thread) noexcept
        {
            INPUT_RECORD wake = {};
            wake.EventType = KEY_EVENT;
            wake.Event.KeyEvent.bKeyDown = TRUE;
            wake.Event.KeyEvent.wRepeatCount = 1;
            wake.Event.KeyEvent.wVirtualKeyCode = static_cast<WORD>('X');
            wake.Event.KeyEvent.uChar.UnicodeChar = L'x';
            DWORD written = 0;
            if (WriteConsoleInputW(input, &wake, 1, &written) != 0 && written == 1)
            {
                return true;
            }

            // Cancel _getch when integrity rules prevent queue writes.
            return cancel_console_input_read(input_thread, CancelSynchronousIo);
        }

        inline void wake_console_input() noexcept
        {
            HANDLE input = CreateFileW(
                L"CONIN$", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr
            );
            const bool close_input = input != INVALID_HANDLE_VALUE;
            if (!close_input)
            {
                input = GetStdHandle(STD_INPUT_HANDLE);
            }
            const HANDLE reader = console_reader_thread.load();
            wake_console_input(input, reader != nullptr ? reader : console_input_thread.load());

            if (close_input)
            {
                CloseHandle(input);
            }
        }

        inline void arm_console_input_wake() noexcept
        {
            console_input_wake_enabled.store(true);
        }

        inline bool read_console_byte(char &out, OnInterrupt on_interrupt = OnInterrupt::Stop) noexcept
        {
            const bool stops = on_interrupt == OnInterrupt::Stop;
            // Arm cancellation across the gap between _kbhit and _getch.
            console_input_read_active.store(true);
            if (stops && interrupt_flag.load())
            {
                console_input_read_active.store(false);
                return false;
            }
            const int value = _getch();
            console_input_read_active.store(false);
            if (value == EOF || (stops && interrupt_flag.load()))
            {
                return false;
            }
            out = static_cast<char>(value);
            return true;
        }

        inline void disarm_console_input_wake() noexcept
        {
            console_input_wake_enabled.store(false);
            // Wait for handlers that observed the armed state before flushing input.
            while (console_input_wake_handlers.load() != 0)
            {
                Sleep(0);
            }
        }

        inline BOOL WINAPI console_interrupt_handler(DWORD event) noexcept
        {
            // Decline close events because Windows may terminate before cleanup finishes.
            if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT)
            {
                return FALSE;
            }
            console_input_wake_handlers.fetch_add(1);
            // Count this handler before publishing the interrupt.
            interrupt_flag.store(true);
            if (const HANDLE wake = wake_event.load(); wake != nullptr)
            {
                SetEvent(wake);
            }
            if (console_input_wake_enabled.load())
            {
                // _kbhit can report input just before _getch blocks.
                wake_console_input();
            }
            console_input_wake_handlers.fetch_sub(1);
            return TRUE;
        }

        // Records that _kbhit does not count (focus, menu, resize, key releases, modifier
        // presses) keep the console handle signaled until _getch skips them on its way to the
        // next key, so until then every wait would return at once. The front records go when none
        // carries a character and _kbhit, which also counts extended keys, finds no key after the
        // peek; records only join at the back. Wine's _kbhit misses the last record, so the
        // character check alone keeps a lone key there.
        inline void discard_uncounted_console_input(HANDLE input) noexcept
        {
            INPUT_RECORD records[64];
            DWORD peeked = 0;
            if (PeekConsoleInputW(input, records, static_cast<DWORD>(std::size(records)), &peeked) == 0 || peeked == 0)
            {
                return;
            }
            for (DWORD i = 0; i < peeked; i++)
            {
                const KEY_EVENT_RECORD &key = records[i].Event.KeyEvent;
                if (records[i].EventType == KEY_EVENT && key.bKeyDown != 0 && key.uChar.UnicodeChar != 0)
                {
                    return;
                }
            }
            DWORD taken = 0;
            if (_kbhit() == 0)
            {
                ReadConsoleInputW(input, records, peeked, &taken);
            }
        }
#else
        // The signal handlers write a byte here so that a wait_for_event ends wherever the
        // handler runs. A process-directed signal can run on any thread that leaves it unblocked,
        // which a signal mask on the waiting thread does not cover. Both ends are nonblocking and
        // stay open for the life of the process.
        // NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): written by signal handlers
        inline std::atomic_int wake_read_fd{ -1 };
        inline std::atomic_int wake_write_fd{ -1 };
        // NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)
        static_assert(std::atomic_int::is_always_lock_free);

        // On failure errno says why.
        inline bool open_nonblocking_pipe(int (&fds)[2]) noexcept
        {
            if (pipe(fds) != 0)
            {
                return false;
            }
            const auto configure = [](int fd)
            {
                const int flags = fcntl(fd, F_GETFL);
                return flags >= 0 &&
                       fcntl(fd, F_SETFL, static_cast<int>(static_cast<unsigned>(flags) | O_NONBLOCK)) == 0 &&
                       fcntl(fd, F_SETFD, FD_CLOEXEC) == 0;
            };
            if (!std::ranges::all_of(fds, configure))
            {
                const int error = errno;
                close(fds[0]);
                close(fds[1]);
                errno = error;
                return false;
            }
            return true;
        }

        inline bool open_wake_pipe() noexcept
        {
            if (wake_write_fd.load() >= 0)
            {
                return true;
            }
            int fds[2] = { -1, -1 };
            if (!open_nonblocking_pipe(fds))
            {
                return false;
            }
            wake_read_fd.store(fds[0]);
            wake_write_fd.store(fds[1]);
            return true;
        }

        // Async-signal-safe. A full pipe already wakes the wait, so a failed write loses nothing.
        inline void notify_wait() noexcept
        {
            const int fd = wake_write_fd.load();
            if (fd < 0)
            {
                return;
            }
            const int saved_errno = errno;
            const char byte = 0;
            [[maybe_unused]] const ssize_t written = write(fd, &byte, 1);
            errno = saved_errno;
        }

        inline void drain_wake_pipe() noexcept
        {
            const int fd = wake_read_fd.load();
            char bytes[64];
            while (fd >= 0 && read(fd, bytes, sizeof bytes) > 0)
            {
            }
        }

        struct TerminationSignal
        {
            int number;
            uint32_t bit;
        };

        inline constexpr uint32_t TERMINATION_SIGINT = 1U;
        inline constexpr uint32_t TERMINATION_SIGTERM = 2U;
        inline constexpr uint32_t TERMINATION_SIGQUIT = 4U;
        inline constexpr uint32_t TERMINATION_SIGHUP = 8U;
        inline constexpr uint32_t ALL_TERMINATION_SIGNALS =
            TERMINATION_SIGINT | TERMINATION_SIGTERM | TERMINATION_SIGQUIT | TERMINATION_SIGHUP;
        inline constexpr TerminationSignal TERMINATION_SIGNALS[] = {
            { SIGINT, TERMINATION_SIGINT },
            { SIGTERM, TERMINATION_SIGTERM },
            { SIGQUIT, TERMINATION_SIGQUIT },
            { SIGHUP, TERMINATION_SIGHUP },
        };

        // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): set during startup and read at exit
        inline uint32_t termination_handler_mask = 0;

        // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): owned by interactive startup and teardown
        inline bool job_control_installed = false;
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): inherited continuation policy
        inline struct sigaction previous_continue_action = {};

        inline bool add_job_control_signals(sigset_t &signals) noexcept
        {
            return sigaddset(&signals, SIGTSTP) == 0 && sigaddset(&signals, SIGCONT) == 0;
        }

        inline void job_control_handler(int signal) noexcept
        {
            suspend_flag = signal == SIGTSTP ? 1 : 0;
            notify_wait();
        }

        inline bool set_suspend_handler(void (*handler)(int)) noexcept
        {
            struct sigaction action = {};
            action.sa_handler = handler;
            return sigemptyset(&action.sa_mask) == 0 && add_job_control_signals(action.sa_mask) &&
                   sigaction(SIGTSTP, &action, nullptr) == 0;
        }

        using SetSuspendHandlerFn = bool (*)(void (*)(int));
        using RaiseSignalFn = int (*)(int);

        inline bool suspend_handoff(
            SetSuspendHandlerFn set_handler = set_suspend_handler, RaiseSignalFn raise_signal = std::raise
        ) noexcept
        {
            sigset_t signals = {};
            sigset_t previous = {};
            if (sigemptyset(&signals) != 0 || !add_job_control_signals(signals) ||
                pthread_sigmask(SIG_BLOCK, &signals, &previous) != 0)
            {
                return false;
            }
            bool ok = true;
            if (suspend_requested() && !interrupt_requested())
            {
                // Unblock only SIGCONT so the queued stop cannot discard it.
                sigset_t preparing = {};
                ok = sigfillset(&preparing) == 0 && sigdelset(&preparing, SIGCONT) == 0 &&
                     pthread_sigmask(SIG_SETMASK, &preparing, nullptr) == 0;
                // Keep SIGTSTP queued and SIGCONT observable while restoring handlers.
                preparing = previous;
                ok = ok && add_job_control_signals(preparing) && sigdelset(&preparing, SIGCONT) == 0 &&
                     pthread_sigmask(SIG_SETMASK, &preparing, nullptr) == 0;
                if (ok && suspend_requested() && !interrupt_requested())
                {
                    ok = raise_signal(SIGTSTP) == 0;
                    // Block handled signals before deciding whether to stop.
                    sigset_t stopping = {};
                    const bool blocked =
                        sigfillset(&stopping) == 0 && pthread_sigmask(SIG_SETMASK, &stopping, nullptr) == 0;
                    ok = blocked && ok;
                    if (ok && suspend_requested() && !interrupt_requested())
                    {
                        ok = set_handler(SIG_DFL);
                        if (ok)
                        {
                            sigset_t pending_signals = {};
                            ok = sigpending(&pending_signals) == 0 && sigdelset(&stopping, SIGTSTP) == 0;
                            bool terminating = interrupt_requested();
                            for (const TerminationSignal &entry : TERMINATION_SIGNALS)
                            {
                                terminating = terminating || ((termination_handler_mask & entry.bit) != 0 &&
                                                              sigismember(&previous, entry.number) == 0 &&
                                                              sigismember(&pending_signals, entry.number) == 1);
                            }
                            if (ok && terminating)
                            {
                                // Discard the synthetic stop before delivering termination.
                                ok = set_handler(SIG_IGN);
                            }
                            else if (ok)
                            {
                                // Unblocking SIGTSTP delivers it unless SIGCONT cancels it.
                                ok = pthread_sigmask(SIG_SETMASK, &stopping, nullptr) == 0;
                                const bool reblocked = pthread_sigmask(SIG_BLOCK, &signals, nullptr) == 0;
                                ok = reblocked && ok;
                            }
                        }
                    }
                    else if (ok)
                    {
                        // Discard a synthetic stop canceled just before raise().
                        ok = set_handler(SIG_IGN);
                    }
                    suspend_flag = 0;
                    ok = set_handler(job_control_handler) && ok;
                }
            }
            const bool restored = pthread_sigmask(SIG_SETMASK, &previous, nullptr) == 0;
            return ok && restored;
        }

        inline bool install_job_control_handlers() noexcept
        {
            struct sigaction previous = {};
            if (sigaction(SIGTSTP, nullptr, &previous) != 0)
            {
                return false;
            }
            if (previous.sa_handler == SIG_IGN)
            {
                return true;
            }
            if (!open_wake_pipe() || sigaction(SIGCONT, nullptr, &previous_continue_action) != 0)
            {
                return false;
            }
            struct sigaction action = {};
            action.sa_handler = job_control_handler;
            if (sigemptyset(&action.sa_mask) != 0 || !add_job_control_signals(action.sa_mask))
            {
                return false;
            }
            // Even an ignored SIGCONT must cancel a deferred stop.
            if (sigaction(SIGCONT, &action, nullptr) != 0)
            {
                return false;
            }
            if (!set_suspend_handler(job_control_handler))
            {
                sigaction(SIGCONT, &previous_continue_action, nullptr);
                return false;
            }
            job_control_installed = true;
            return true;
        }

        inline bool add_termination_signals(sigset_t &signals, uint32_t mask) noexcept
        {
            for (const TerminationSignal &entry : TERMINATION_SIGNALS)
            {
                if ((mask & entry.bit) != 0 && sigaddset(&signals, entry.number) != 0)
                {
                    return false;
                }
            }
            return true;
        }

        inline bool termination_signal_set(sigset_t &signals, uint32_t mask = ALL_TERMINATION_SIGNALS) noexcept
        {
            return sigemptyset(&signals) == 0 && add_termination_signals(signals, mask);
        }

        inline void reset_termination_handlers(uint32_t mask) noexcept
        {
            struct sigaction action = {};
            action.sa_handler = SIG_DFL;
            sigemptyset(&action.sa_mask);
            for (const TerminationSignal &entry : TERMINATION_SIGNALS)
            {
                if ((mask & entry.bit) != 0)
                {
                    sigaction(entry.number, &action, nullptr);
                }
            }
        }

        inline int finish_termination_with_signals_blocked(
            int status, const sigset_t &previous_mask, uint32_t handler_mask
        ) noexcept
        {
            const int signal = static_cast<int>(interrupt_flag);
            // Keep late signals pending until their default handlers are restored.
            reset_termination_handlers(handler_mask);
            if (job_control_installed)
            {
                if (signal != 0)
                {
                    set_suspend_handler(SIG_DFL);
                }
                sigaction(SIGCONT, &previous_continue_action, nullptr);
            }
            if (signal == 0)
            {
                // The handler takes a SIGTSTP that came during the teardown. Later ones must stop the
                // process, which can still wait for a load.
                pthread_sigmask(SIG_SETMASK, &previous_mask, nullptr);
                if (job_control_installed)
                {
                    set_suspend_handler(SIG_DFL);
                }
                return status;
            }

            sigset_t delivery_mask = previous_mask;
            const bool mask_ready = add_termination_signals(delivery_mask, handler_mask) &&
                                    (!job_control_installed || add_job_control_signals(delivery_mask)) &&
                                    sigdelset(&delivery_mask, signal) == 0;
            if (mask_ready && pthread_sigmask(SIG_SETMASK, &delivery_mask, nullptr) == 0)
            {
                // Deliver the first termination signal before unblocking later ones.
                std::raise(signal);
            }
            return 128 + signal;
        }

        inline void signal_handler(int signal) noexcept
        {
            if (interrupt_flag == 0)
            {
                interrupt_flag = signal;
            }
            notify_wait();
        }

        // NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): owned by interactive startup and teardown
        inline bool resize_installed = false;
        inline struct sigaction previous_resize_action = {};
        // NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

        // The caller reads the new size itself; the byte only ends its wait.
        inline void resize_handler(int /*signal*/) noexcept
        {
            notify_wait();
        }

        inline void restore_resize_handler() noexcept
        {
            if (resize_installed)
            {
                sigaction(SIGWINCH, &previous_resize_action, nullptr);
                resize_installed = false;
            }
        }
#endif
    } // namespace detail

    inline bool install_interrupt_handler() noexcept
    {
#ifdef _WIN32
        // Clear inherited Ctrl+C suppression from CREATE_NEW_PROCESS_GROUP.
        if (SetConsoleCtrlHandler(nullptr, FALSE) == 0)
        {
            return false;
        }
        detail::interrupt_flag.store(false, std::memory_order_relaxed);
        detail::console_input_wake_enabled.store(false);
        detail::console_input_read_active.store(false);
        if (detail::wake_event.load() == nullptr)
        {
            detail::wake_event.store(CreateEventW(nullptr, FALSE, FALSE, nullptr));
        }
        HANDLE input_thread = nullptr;
        if (DuplicateHandle(
                GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &input_thread, THREAD_TERMINATE, FALSE, 0
            ) == 0)
        {
            return false;
        }
        detail::console_input_thread.store(input_thread);
        if (SetConsoleCtrlHandler(detail::console_interrupt_handler, TRUE) == 0)
        {
            detail::console_input_thread.store(nullptr);
            CloseHandle(input_thread);
            return false;
        }
        return true;
#else
        detail::interrupt_flag = 0;
        detail::termination_handler_mask = 0;
        if (!detail::open_wake_pipe())
        {
            return false;
        }
        struct sigaction action = {};
        action.sa_handler = detail::signal_handler;
        if (!detail::termination_signal_set(action.sa_mask))
        {
            return false;
        }
        for (const detail::TerminationSignal &entry : detail::TERMINATION_SIGNALS)
        {
            struct sigaction previous = {};
            if (sigaction(entry.number, nullptr, &previous) != 0)
            {
                return false;
            }
            if (previous.sa_handler == SIG_IGN)
            {
                continue;
            }
            if (sigaction(entry.number, &action, nullptr) != 0)
            {
                return false;
            }
            detail::termination_handler_mask |= entry.bit;
        }
        return true;
#endif
    }

    inline bool install_job_control_handler() noexcept
    {
#ifdef _WIN32
        return true;
#else
        return detail::install_job_control_handlers();
#endif
    }

    // A terminal resize ends wait_for_event. finish_termination puts the previous action back.
    // Windows reports a resize as console input instead.
    inline bool install_resize_handler() noexcept
    {
#ifdef _WIN32
        return true;
#else
        if (detail::resize_installed)
        {
            return true;
        }
        if (!detail::open_wake_pipe() || sigaction(SIGWINCH, nullptr, &detail::previous_resize_action) != 0)
        {
            return false;
        }
        struct sigaction action = {};
        action.sa_handler = detail::resize_handler;
        // A resize is no reason for a read or write elsewhere to fail with EINTR.
        action.sa_flags = SA_RESTART;
        if (sigemptyset(&action.sa_mask) != 0 || sigaction(SIGWINCH, &action, nullptr) != 0)
        {
            return false;
        }
        detail::resize_installed = true;
        return true;
#endif
    }

    // Blocks until fd has input or hangs up, or `stop` is set, which alone returns false. For a
    // thread that only reads: signal handlers end wait_for_event instead. Windows waits on the
    // console input instead of fd; its resize records and Ctrl+C's wake record (while the raw mode
    // arms it) end the wait too, and after Ctrl+C it no longer waits. Reads no input.
    inline bool wait_for_input([[maybe_unused]] int fd, const WaitEvent &stop) noexcept
    {
#ifdef _WIN32
        const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
        const HANDLE handles[2] = { stop.native(), input };
        if (WaitForSingleObject(stop.native(), 0) == WAIT_OBJECT_0)
        {
            return false;
        }
        if (interrupt_requested() || _kbhit() != 0)
        {
            return true;
        }
        if (WaitForMultipleObjects(2, handles, FALSE, INFINITE) == WAIT_OBJECT_0)
        {
            return false;
        }
        detail::discard_uncounted_console_input(input);
        return true;
#else
        pollfd fds[2] = { { fd, POLLIN, 0 }, { stop.native(), POLLIN, 0 } };
        while (poll_descriptors(fds, 2, -1) < 0 && errno == EINTR)
        {
        }
        return fds[1].revents == 0;
#endif
    }

    // Blocks until `event` is set, a handler installed here runs, or timeout_ms passes (negative:
    // no limit). False only on a timeout. A return can come before anything the caller watches has
    // changed, so the caller checks its input and requests after every return. For one thread,
    // which takes the handlers' wake.
    inline bool wait_for_event(const WaitEvent &event, int timeout_ms) noexcept
    {
#ifdef _WIN32
        // A timed wait ends on the system tick, 15.6 ms unless some process asks for less, which
        // would hold --max-fps to whole ticks. A high-resolution timer (Windows 10 1803 and later)
        // ends on time; older systems refuse the flag and keep the timed wait. Each waiting thread
        // keeps its timer until exit.
        thread_local const HANDLE timer =
            CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        HANDLE handles[3] = { event.native() };
        DWORD count = 1;
        if (const HANDLE wake = detail::wake_event.load(); wake != nullptr)
        {
            handles[count++] = wake;
        }
        DWORD timeout = timeout_ms < 0 ? INFINITE : static_cast<DWORD>(timeout_ms);
        const DWORD timer_index = count;
        LARGE_INTEGER due = {};
        // Negative is relative, in 100 ns units.
        due.QuadPart = -static_cast<LONGLONG>(timeout_ms) * 10'000;
        if (timeout_ms > 0 && timer != nullptr && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE) != 0)
        {
            handles[count++] = timer;
            timeout = INFINITE;
        }
        const DWORD result = WaitForMultipleObjects(count, handles, FALSE, timeout);
        return result != WAIT_TIMEOUT && (count == timer_index || result != WAIT_OBJECT_0 + timer_index);
#else
        pollfd fds[2] = { { event.native(), POLLIN, 0 }, { detail::wake_read_fd.load(), POLLIN, 0 } };
        // A handler's byte stays in the pipe until the drain after this poll, and the caller
        // checks its requests after the return, so a signal at any point before the poll ends it.
        // poll() skips a negative descriptor.
        const int ready = poll_descriptors(fds, 2, timeout_ms);
        detail::drain_wake_pipe();
        return ready != 0;
#endif
    }

    namespace detail
    {
#ifdef _WIN32
        using ReadConsoleInputFn = BOOL(WINAPI *)(HANDLE, PINPUT_RECORD, DWORD, LPDWORD);

        // What read_input_slice returns after reading `byte_count` bytes from the signaled
        // console: a record that is no byte is discarded, since it would keep the handle signaled.
        inline int finish_input_slice(
            HANDLE input, int byte_count, ReadConsoleInputFn read_input, OnInterrupt on_interrupt = OnInterrupt::Stop
        ) noexcept
        {
            if (byte_count != 0)
            {
                return byte_count;
            }
            if (on_interrupt == OnInterrupt::Stop && interrupt_requested())
            {
                return -1;
            }
            INPUT_RECORD record;
            DWORD read = 0;
            return read_input(input, &record, 1, &read) != 0 && read != 0 ? 0 : -1;
        }

        // The console API yields one byte at a time.
        inline int read_console_bytes(char *out, int cap, OnInterrupt on_interrupt) noexcept
        {
            int n = 0;
            while (n < cap && _kbhit())
            {
                if (!read_console_byte(out[n], on_interrupt))
                {
                    break;
                }
                n++;
            }
            return n;
        }
#else
        // POSIX lets EWOULDBLOCK differ from EAGAIN; where they are equal GCC rejects testing both.
        inline bool would_block(int error) noexcept
        {
#if EAGAIN == EWOULDBLOCK
            return error == EAGAIN;
#else
            return error == EAGAIN || error == EWOULDBLOCK;
#endif
        }
#endif
    } // namespace detail

    // The bytes waiting on terminal input fd, read without blocking: the count, 0 when none are
    // waiting, -1 when the input hung up or failed. Windows reads the console instead of fd.
    inline int read_waiting_input([[maybe_unused]] int fd, char *out, int cap) noexcept
    {
#ifdef _WIN32
        return detail::read_console_bytes(out, cap, OnInterrupt::Stop);
#else
        // poll() first, so a blocking descriptor cannot stall the caller. A read of 0 is an EOF
        // only when it repeats: Ctrl+Z or a mode change can flush the input between poll and
        // read, and the raw mode's VMIN of 0 makes the emptied terminal read as 0 too.
        bool read_nothing = false;
        for (;;)
        {
            pollfd pfd = { fd, POLLIN, 0 };
            const int ready = poll_descriptors(&pfd, 1, 0);
            if (ready < 0 && errno == EINTR)
            {
                continue;
            }
            if (ready < 0 || (static_cast<unsigned>(pfd.revents) & static_cast<unsigned>(POLLNVAL)) != 0)
            {
                return -1;
            }
            if (ready == 0)
            {
                return 0;
            }
            const ssize_t got = read(fd, out, static_cast<size_t>(cap));
            if (got > 0)
            {
                return static_cast<int>(got);
            }
            if (got == 0)
            {
                if (read_nothing)
                {
                    return -1;
                }
                read_nothing = true;
                continue;
            }
            if (errno == EINTR)
            {
                continue;
            }
            // Another reader of the terminal can take the bytes between poll and read.
            return detail::would_block(errno) ? 0 : -1;
        }
#endif
    }

    // Waits at most 50 ms, and at most timeout_ms, for input on fd, then reads what is there:
    // the count, 0 to call again (nothing yet, or a signal ended the wait), -1 to stop. The short
    // slices let the caller notice a control request that does not end a Windows wait. Windows
    // waits on the console instead of fd. An interrupt stops only the Windows read.
    inline int read_input_slice(
        [[maybe_unused]] int fd,
        char *out,
        int cap,
        int timeout_ms,
        [[maybe_unused]] OnInterrupt on_interrupt = OnInterrupt::Stop
    ) noexcept
    {
        constexpr int SLICE_MS = 50;
#ifdef _WIN32
        const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
        const DWORD rc = WaitForSingleObject(input, static_cast<DWORD>(std::min(timeout_ms, SLICE_MS)));
        if (rc == WAIT_TIMEOUT)
        {
            return 0;
        }
        if (rc != WAIT_OBJECT_0)
        {
            return -1;
        }
        return detail::finish_input_slice(
            input, detail::read_console_bytes(out, cap, on_interrupt), ReadConsoleInputW, on_interrupt
        );
#else
        pollfd pfd = { fd, POLLIN, 0 };
        const int ready = poll_descriptors(&pfd, 1, std::min(timeout_ms, SLICE_MS));
        if (ready < 0)
        {
            return errno == EINTR ? 0 : -1;
        }
        if (ready == 0)
        {
            return 0;
        }
        return read_waiting_input(fd, out, cap);
#endif
    }

    // Keeps stack for the crash handlers of the calling thread, so they can still run after it
    // overflows its own: a separate signal stack on POSIX, a reserved end of the thread's stack on
    // Windows, where the reserve stays until the thread ends. A thread that already has a signal
    // stack, as under AddressSanitizer, keeps it. Without memory the thread goes on without one.
    // Destroy it on the thread that made it.
    class CrashHandlerStack
    {
      public:
        CrashHandlerStack() noexcept
        {
#ifdef _WIN32
            ULONG bytes = SIZE;
            SetThreadStackGuarantee(&bytes);
#else
            stack_t current = {};
            if (sigaltstack(nullptr, &current) != 0 ||
                (static_cast<unsigned>(current.ss_flags) & static_cast<unsigned>(SS_DISABLE)) == 0)
            {
                return;
            }
            // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): make_unique would throw, and m_bytes owns it at once
            m_bytes.reset(new (std::nothrow) std::byte[SIZE]);
            if (m_bytes == nullptr)
            {
                return;
            }
            stack_t stack = {};
            stack.ss_sp = m_bytes.get();
            stack.ss_size = SIZE;
            m_installed = sigaltstack(&stack, nullptr) == 0;
#endif
        }

        ~CrashHandlerStack() noexcept
        {
#ifndef _WIN32
            if (m_installed)
            {
                stack_t none = {};
                none.ss_flags = SS_DISABLE;
                // macOS checks the size even here.
                none.ss_size = SIZE;
                sigaltstack(&none, nullptr);
            }
#endif
        }

        CrashHandlerStack(const CrashHandlerStack &) = delete;
        CrashHandlerStack &operator=(const CrashHandlerStack &) = delete;
        CrashHandlerStack(CrashHandlerStack &&) = delete;
        CrashHandlerStack &operator=(CrashHandlerStack &&) = delete;

      private:
        // On POSIX the kernel saves the vector registers here first, over 10 KiB with AMX, and
        // macOS refuses less than 32 KiB.
        static constexpr unsigned SIZE = 64U << 10U;
#ifndef _WIN32
        std::unique_ptr<std::byte[]> m_bytes;
        bool m_installed = false;
#endif
    };

    // Threads created while the guard lives block every signal but the faults they raise
    // themselves. The kernel hands a process signal to any thread that does not block it, and
    // the handlers here and the suspend handoff count on the main thread taking them. The set
    // does not depend on the installed handlers, since threads start before those go in.
    class WorkerSignalMask
    {
      public:
        WorkerSignalMask() noexcept
        {
#ifndef _WIN32
            sigset_t signals = {};
            m_valid = sigfillset(&signals) == 0;
            for (const int fault : { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGTRAP })
            {
                m_valid = m_valid && sigdelset(&signals, fault) == 0;
            }
            m_valid = m_valid && pthread_sigmask(SIG_BLOCK, &signals, &m_previous) == 0;
#endif
        }
        ~WorkerSignalMask() noexcept
        {
#ifndef _WIN32
            if (m_valid)
            {
                pthread_sigmask(SIG_SETMASK, &m_previous, nullptr);
            }
#endif
        }
        [[nodiscard]] bool valid() const noexcept { return m_valid; }
        WorkerSignalMask(const WorkerSignalMask &) = delete;
        WorkerSignalMask &operator=(const WorkerSignalMask &) = delete;
        WorkerSignalMask(WorkerSignalMask &&) = delete;
        WorkerSignalMask &operator=(WorkerSignalMask &&) = delete;

      private:
        bool m_valid = true;
#ifndef _WIN32
        sigset_t m_previous = {};
#endif
    };

    // Held by the one thread that reads the terminal in place of the main thread.
    class TerminalReaderThread
    {
      public:
        TerminalReaderThread() noexcept
        {
#ifdef _WIN32
            HANDLE self = nullptr;
            if (DuplicateHandle(
                    GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &self, THREAD_TERMINATE, FALSE, 0
                ) != 0)
            {
                detail::console_reader_thread.store(self);
            }
#else
            // A StackThread blocks it. A read by a background job would then fail instead of
            // stopping the job.
            sigset_t background = {};
            if (sigemptyset(&background) == 0 && sigaddset(&background, SIGTTIN) == 0)
            {
                pthread_sigmask(SIG_UNBLOCK, &background, nullptr);
            }
#endif
        }

        ~TerminalReaderThread() noexcept
        {
#ifdef _WIN32
            const HANDLE self = detail::console_reader_thread.exchange(nullptr);
            // A handler that took the handle may still use it.
            while (detail::console_input_wake_handlers.load() != 0)
            {
                Sleep(0);
            }
            if (self != nullptr)
            {
                CloseHandle(self);
            }
#endif
        }

        TerminalReaderThread(const TerminalReaderThread &) = delete;
        TerminalReaderThread &operator=(const TerminalReaderThread &) = delete;
        TerminalReaderThread(TerminalReaderThread &&) = delete;
        TerminalReaderThread &operator=(TerminalReaderThread &&) = delete;
    };

    // Ends a TerminalReaderThread's read that waits, until `done`. Windows alone can wait in one:
    // _kbhit counts records that hold no byte for _getch.
    inline void end_terminal_read([[maybe_unused]] const std::atomic_bool &done) noexcept
    {
#ifdef _WIN32
        while (!done.load())
        {
            // Counted as a handler, so the handle stays open.
            detail::console_input_wake_handlers.fetch_add(1);
            detail::cancel_console_input_read(detail::console_reader_thread.load(), CancelSynchronousIo);
            detail::console_input_wake_handlers.fetch_sub(1);
            Sleep(1);
        }
#endif
    }

    // Call after releasing terminal state; resume only in the foreground.
    inline bool suspend_process([[maybe_unused]] int tty_fd) noexcept
    {
#ifdef _WIN32
        return true;
#else
        for (;;)
        {
            if (!detail::suspend_handoff())
            {
                return false;
            }
            while (!control_requested())
            {
                const pid_t foreground = tcgetpgrp(tty_fd);
                if (foreground < 0)
                {
                    return false;
                }
                if (foreground == getpgrp())
                {
                    return true;
                }
                poll(nullptr, 0, 50);
            }
            if (interrupt_requested())
            {
                return true;
            }
        }
#endif
    }

    // Whether Ctrl+Z can suspend the process to its shell. A Windows console has no job control.
#ifdef _WIN32
    inline constexpr bool JOB_CONTROL = false;
#else
    inline constexpr bool JOB_CONTROL = true;
#endif

    // Stops the process as Ctrl+Z would, whether or not the job-control handlers are installed,
    // and returns once it runs in the foreground of tty_fd again. Call after releasing terminal
    // state. False when tty_fd is not the controlling terminal, which leaves nothing to wait for.
    inline bool stop_for_job_control([[maybe_unused]] int tty_fd) noexcept
    {
#ifdef _WIN32
        return true;
#else
        if (detail::job_control_installed)
        {
            // The handler turns SIGTSTP into a request; the handoff stops with the default action.
            detail::suspend_flag = 1;
            return suspend_process(tty_fd);
        }
        // An inherited SIG_IGN makes this a no-op, as Ctrl+Z would be.
        if (std::raise(SIGTSTP) != 0)
        {
            return false;
        }
        while (!interrupt_requested())
        {
            const pid_t foreground = tcgetpgrp(tty_fd);
            if (foreground < 0)
            {
                return false;
            }
            if (foreground == getpgrp())
            {
                return true;
            }
            poll(nullptr, 0, 50);
        }
        return true;
#endif
    }

    // Re-raise after terminal guards unwind; return a fallback status on failure.
    [[nodiscard]] inline int finish_termination(int status) noexcept
    {
#ifdef _WIN32
        // The default console handler exits with this code for both Ctrl+C and Ctrl+Break.
        // Shells read it as a signed or unsigned 32-bit value, so the wrap to int is intended.
        return interrupt_requested() ? static_cast<int>(STATUS_CONTROL_C_EXIT) : status;
#else
        detail::restore_resize_handler();
        const uint32_t handler_mask = detail::termination_handler_mask;
        if (handler_mask == 0 && !detail::job_control_installed)
        {
            return status;
        }
        sigset_t signals = {};
        sigset_t previous_mask = {};
        const bool blocked = detail::termination_signal_set(signals, handler_mask) &&
                             (!detail::job_control_installed || detail::add_job_control_signals(signals)) &&
                             pthread_sigmask(SIG_BLOCK, &signals, &previous_mask) == 0;
        if (blocked)
        {
            return detail::finish_termination_with_signals_blocked(status, previous_mask, handler_mask);
        }
        const int signal = static_cast<int>(detail::interrupt_flag);
        if (signal == 0)
        {
            return status;
        }
        if (std::signal(signal, SIG_DFL) == SIG_ERR)
        {
            return 128 + signal;
        }
        std::raise(signal);
        return 128 + signal;
#endif
    }

    // Ctrl+C and Ctrl+Break end the process again. finish_termination does this for signals.
    inline void remove_interrupt_handler() noexcept
    {
#ifdef _WIN32
        SetConsoleCtrlHandler(detail::console_interrupt_handler, FALSE);
        while (detail::console_input_wake_handlers.load() != 0)
        {
            Sleep(0);
        }
        HANDLE input_thread = detail::console_input_thread.exchange(nullptr);
        if (input_thread != nullptr)
        {
            CloseHandle(input_thread);
        }
#endif
    }

    class InterruptHandlerGuard
    {
      public:
        ~InterruptHandlerGuard() noexcept { remove_interrupt_handler(); }

        InterruptHandlerGuard() noexcept = default;
        InterruptHandlerGuard(const InterruptHandlerGuard &) = delete;
        InterruptHandlerGuard &operator=(const InterruptHandlerGuard &) = delete;
        InterruptHandlerGuard(InterruptHandlerGuard &&) = delete;
        InterruptHandlerGuard &operator=(InterruptHandlerGuard &&) = delete;
    };

} // namespace platform
