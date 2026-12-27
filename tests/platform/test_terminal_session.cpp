#include "tests/test.h"
#include "tests/platform/test_util.h"
#include "tests/platform/test_termios_util.h"
#include "src/platform/console.h"
#include "src/platform/control.h"
#include "src/platform/stack_thread.h"
#include "src/platform/terminal_io.h"
#include "src/terminal/query.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>
#endif

using platform_test::ScopedFd;
#ifndef _WIN32
using platform_test::continue_stopped;
using platform_test::overflow_stack;
using platform_test::reset_termios_calls;
using platform_test::scripted_tcgetattr;
using platform_test::scripted_tcsetattr;
using platform_test::termios_calls;
using platform_test::termios_equal;
#endif

#ifndef _WIN32
namespace
{
    struct ScopedPosixSession
    {
        pid_t pid;
        pid_t app_group = -1;
        int *master_fd = nullptr;

        explicit ScopedPosixSession(pid_t leader, int *master = nullptr) : pid(leader), master_fd(master) {}
        ~ScopedPosixSession()
        {
            if (master_fd != nullptr && *master_fd >= 0 && pid > 0)
            {
                // Hang up before reaping children blocked on undrained output.
                close(*master_fd);
                *master_fd = -1;
            }
            if (app_group > 0)
            {
                kill(-app_group, SIGKILL);
            }
            if (pid <= 0)
            {
                return;
            }
            kill(-pid, SIGKILL);
            int status = 0;
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR)
            {
            }
        }

        ScopedPosixSession(const ScopedPosixSession &) = delete;
        ScopedPosixSession &operator=(const ScopedPosixSession &) = delete;
        ScopedPosixSession(ScopedPosixSession &&) = delete;
        ScopedPosixSession &operator=(ScopedPosixSession &&) = delete;
    };

    void drain_pty_output(int fd, std::string &output)
    {
        char buffer[4096];
        ssize_t received = 0;
        while ((received = read(fd, buffer, sizeof buffer)) > 0)
        {
            output.append(buffer, static_cast<size_t>(received));
        }
    }

    struct PtyProcessResult
    {
        int status;
        int termios_restored;
    };

    template <typename Predicate> void await_pty(int master, std::string &output, Predicate ready)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < deadline)
        {
            drain_pty_output(master, output);
            if (ready())
            {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        ASSERT_FAIL("timed out waiting for PTY job-control transition");
    }

    // FreeBSD's posix_openpt takes no flags beyond O_RDWR, O_NOCTTY and O_CLOEXEC.
    int open_nonblocking_master()
    {
        const int fd = posix_openpt(O_RDWR | O_NOCTTY);
        const int flags = fd >= 0 ? fcntl(fd, F_GETFL) : -1;
        if (flags < 0 || fcntl(fd, F_SETFL, static_cast<int>(static_cast<unsigned>(flags) | O_NONBLOCK)) != 0)
        {
            if (fd >= 0)
            {
                test_close(fd);
            }
            return -1;
        }
        return fd;
    }

    void flush_test_output_before_fork()
    {
        // TSan flushes streams even in _exit.
        ASSERT_EQ(std::fflush(stdout), 0);
        ASSERT_EQ(std::fflush(stderr), 0);
    }
} // namespace

namespace
{
    // Overflows the stack of the main thread or of two StackThreads at once in a child with an armed
    // TerminalRestore: the bytes the handler wrote, and the signal that ended the child.
    void overflow_with_restore(bool main_thread, std::string &restored, int &signal_number)
    {
        int fds[2] = { -1, -1 };
        ASSERT_EQ(pipe(fds), 0);
        const ScopedFd read_end(fds[0]);
        ScopedFd write_end(fds[1]);
        // A full pipe is a terminal that is still busy with a frame, which the handler waits out.
        // A second crashing thread must not end the process meanwhile.
        ASSERT_EQ(fcntl(write_end.fd, F_SETFL, O_NONBLOCK), 0);
        const std::string frame(4096, 'f');
        while (write(write_end.fd, frame.data(), frame.size()) > 0)
        {
        }
        flush_test_output_before_fork();
        const pid_t child = fork();
        ASSERT_TRUE(child >= 0);
        if (child == 0)
        {
            // An unlimited main stack would take all the memory first.
            rlimit stack = {};
            const rlim_t limit = rlim_t{ 8 } << 20U;
            if (getrlimit(RLIMIT_STACK, &stack) != 0)
            {
                _exit(120);
            }
            stack.rlim_cur = std::min(stack.rlim_max, limit);
            platform::TerminalRestore restore;
            if (setrlimit(RLIMIT_STACK, &stack) != 0 || !restore.install())
            {
                _exit(121);
            }
            const platform::ConsoleStateGuard console(-1);
            const platform::ConsoleTitle title;
            restore.arm(console, title, fds[1], "restored");
            if (main_thread)
            {
                _exit(static_cast<int>(overflow_stack(0) & 1U));
            }
            platform_test::CrashTogether together;
            const auto crash = [&together]
            {
                together.wait();
                return overflow_stack(0);
            };
            platform::StackJob<size_t> first(size_t{ 1 } << 20U, crash);
            platform::StackJob<size_t> second(size_t{ 1 } << 20U, crash);
            _exit(static_cast<int>((first.result().get() + second.result().get()) & 1U));
        }
        test_close(write_end.fd);
        write_end.fd = -1;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        char buffer[4096];
        ssize_t got = 0;
        while ((got = read(read_end.fd, buffer, sizeof buffer)) > 0 || (got < 0 && errno == EINTR))
        {
            restored.append(buffer, static_cast<size_t>(std::max<ssize_t>(got, 0)));
        }
        int status = 0;
        while (waitpid(child, &status, 0) < 0 && errno == EINTR)
        {
        }
        restored.erase(0, restored.find_last_of('f') + 1);
        signal_number = WIFSIGNALED(status) ? WTERMSIG(status) : 0;
    }
} // namespace

TEST(platform, a_stack_overflow_restores_the_terminal)
{
    for (const bool main_thread : { true, false })
    {
        std::string restored;
        int signal_number = 0;
        overflow_with_restore(main_thread, restored, signal_number);
        ASSERT_TRUE(restored == "restored");
        // Which of the two a guard page raises depends on the system.
        ASSERT_TRUE(signal_number == SIGSEGV || signal_number == SIGBUS);
    }
}

TEST(platform, finish_termination_delivers_signal_pending_at_cleanup_boundary)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        sigset_t signal = {};
        sigset_t signals = {};
        sigset_t previous_mask = {};
        if (sigemptyset(&signal) != 0 || sigaddset(&signal, SIGTERM) != 0 ||
            pthread_sigmask(SIG_UNBLOCK, &signal, nullptr) != 0 || !platform::install_interrupt_handler() ||
            !platform::detail::termination_signal_set(signals) ||
            pthread_sigmask(SIG_BLOCK, &signals, &previous_mask) != 0 || std::raise(SIGTERM) != 0)
        {
            _exit(120);
        }
        _exit(platform::detail::finish_termination_with_signals_blocked(
            0, previous_mask, platform::detail::termination_handler_mask
        ));
    }

    int status = 0;
    pid_t waited = 0;
    while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
    {
    }
    ASSERT_EQ(waited, child);
    ASSERT_TRUE(WIFSIGNALED(status));
    ASSERT_EQ(WTERMSIG(status), SIGTERM);
}

TEST(platform, finish_termination_preserves_caller_signal_mask)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        sigset_t signal = {};
        if (sigemptyset(&signal) != 0 || sigaddset(&signal, SIGTERM) != 0 ||
            pthread_sigmask(SIG_BLOCK, &signal, nullptr) != 0 || !platform::install_interrupt_handler() ||
            std::raise(SIGTERM) != 0)
        {
            _exit(120);
        }

        platform::detail::interrupt_flag = 0;
        if (platform::finish_termination(17) != 17)
        {
            _exit(121);
        }
        sigset_t restored_mask = {};
        if (pthread_sigmask(SIG_BLOCK, nullptr, &restored_mask) != 0 || sigismember(&restored_mask, SIGTERM) != 1)
        {
            _exit(122);
        }
        _exit(0);
    }

    int status = 0;
    pid_t waited = 0;
    while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
    {
    }
    ASSERT_EQ(waited, child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
}

TEST(platform, finish_termination_restores_the_resize_action)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        struct sigaction current = {};
        if (std::signal(SIGWINCH, SIG_DFL) == SIG_ERR || !platform::install_resize_handler() ||
            sigaction(SIGWINCH, nullptr, &current) != 0 || current.sa_handler != platform::detail::resize_handler)
        {
            _exit(120);
        }
        if (platform::finish_termination(17) != 17 || sigaction(SIGWINCH, nullptr, &current) != 0 ||
            current.sa_handler != SIG_DFL)
        {
            _exit(121);
        }
        _exit(0);
    }

    int status = 0;
    pid_t waited = 0;
    while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
    {
    }
    ASSERT_EQ(waited, child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
}

TEST(platform, finish_termination_consumes_pending_suspend_during_clean_exit)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        sigset_t signals = {};
        sigset_t previous_mask = {};
        // The runner may start the tests with SIGTSTP ignored, which the handler install keeps.
        if (std::signal(SIGTSTP, SIG_DFL) == SIG_ERR || std::signal(SIGCONT, SIG_DFL) == SIG_ERR ||
            sigemptyset(&signals) != 0 || !platform::detail::add_job_control_signals(signals) ||
            pthread_sigmask(SIG_UNBLOCK, &signals, nullptr) != 0 || !platform::install_interrupt_handler() ||
            !platform::install_job_control_handler() || pthread_sigmask(SIG_BLOCK, &signals, &previous_mask) != 0 ||
            std::raise(SIGTSTP) != 0)
        {
            _exit(120);
        }
        const int status = platform::detail::finish_termination_with_signals_blocked(
            17, previous_mask, platform::detail::termination_handler_mask
        );
        struct sigaction action = {};
        const bool restored = sigaction(SIGTSTP, nullptr, &action) == 0 && action.sa_handler == SIG_DFL;
        _exit(status == 17 && platform::suspend_requested() && restored ? 0 : 121);
    }

    int status = 0;
    pid_t waited = 0;
    while ((waited = waitpid(child, &status, WUNTRACED)) < 0 && errno == EINTR)
    {
    }
    const int observed_status = status;
    if (waited == child && WIFSTOPPED(status))
    {
        kill(child, SIGKILL);
        while (waitpid(child, &status, 0) < 0 && errno == EINTR)
        {
        }
    }
    ASSERT_EQ(waited, child);
    ASSERT_TRUE(WIFEXITED(observed_status));
    ASSERT_EQ(WEXITSTATUS(observed_status), 0);
}

TEST(platform, finish_termination_preserves_inherited_ignored_signal)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        if (std::signal(SIGHUP, SIG_IGN) == SIG_ERR || !platform::install_interrupt_handler())
        {
            _exit(120);
        }
        struct sigaction disposition = {};
        if (sigaction(SIGHUP, nullptr, &disposition) != 0 || disposition.sa_handler != SIG_IGN)
        {
            _exit(121);
        }
        if (platform::finish_termination(17) != 17)
        {
            _exit(122);
        }

        if (sigaction(SIGHUP, nullptr, &disposition) != 0 || disposition.sa_handler != SIG_IGN)
        {
            _exit(123);
        }
        _exit(0);
    }

    int status = 0;
    pid_t waited = 0;
    while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
    {
    }
    ASSERT_EQ(waited, child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
}

TEST(platform, finish_termination_delivers_recorded_signal_before_later_pending_signal)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        sigset_t signals = {};
        sigset_t previous_mask = {};
        if (!platform::detail::termination_signal_set(signals) ||
            pthread_sigmask(SIG_UNBLOCK, &signals, nullptr) != 0 || !platform::install_interrupt_handler() ||
            std::raise(SIGTERM) != 0 || pthread_sigmask(SIG_BLOCK, &signals, &previous_mask) != 0 ||
            std::raise(SIGINT) != 0)
        {
            _exit(120);
        }
        _exit(platform::detail::finish_termination_with_signals_blocked(
            0, previous_mask, platform::detail::termination_handler_mask
        ));
    }

    int status = 0;
    pid_t waited = 0;
    while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
    {
    }
    ASSERT_EQ(waited, child);
    ASSERT_TRUE(WIFSIGNALED(status));
    ASSERT_EQ(WTERMSIG(status), SIGTERM);
}

TEST(platform, terminal_cleanup_restart_restores_captured_termios_and_signal_mask)
{
    reset_termios_calls();
    auto &calls = termios_calls();
    calls.current.c_iflag |= static_cast<tcflag_t>(IXON | ICRNL);
    calls.current.c_oflag |= OPOST;
    calls.current.c_lflag |= ISIG;
    const termios captured = calls.current;

    sigset_t before = {};
    sigset_t after = {};
    ASSERT_EQ(pthread_sigmask(SIG_SETMASK, nullptr, &before), 0);
    ASSERT_TRUE(platform::restart_terminal_output_for_cleanup(scripted_tcgetattr, scripted_tcsetattr));
    ASSERT_EQ(pthread_sigmask(SIG_SETMASK, nullptr, &after), 0);

    ASSERT_EQ(calls.get_calls, 1);
    ASSERT_EQ(calls.set_calls, 2);
    ASSERT_EQ(calls.set_calls_with_sigttou_blocked, 2);
    ASSERT_EQ(calls.writes[0].c_iflag & static_cast<tcflag_t>(IXON), static_cast<tcflag_t>(0));
    ASSERT_TRUE(termios_equal(calls.writes[1], captured));
    ASSERT_TRUE(termios_equal(calls.current, captured));
    ASSERT_EQ(sigismember(&after, SIGTTOU), sigismember(&before, SIGTTOU));
}

TEST(platform, terminal_cleanup_survives_xoff_without_losing_bytes)
{
    ScopedFd master(open_nonblocking_master());
    ASSERT_TRUE(master.fd >= 0);
    ASSERT_EQ(grantpt(master.fd), 0);
    ASSERT_EQ(unlockpt(master.fd), 0);
    const char *path = ptsname(master.fd); // NOLINT(concurrency-mt-unsafe)
    ASSERT_TRUE(path != nullptr);
    ScopedFd slave(open(path, O_RDWR | O_NOCTTY | O_NONBLOCK));
    ASSERT_TRUE(slave.fd >= 0);

    termios configured = {};
    ASSERT_EQ(tcgetattr(slave.fd, &configured), 0);
    configured.c_iflag |= IXON;
    configured.c_iflag &= ~static_cast<tcflag_t>(IXANY);
    configured.c_lflag &= ~static_cast<tcflag_t>(ECHO);
    ASSERT_EQ(tcsetattr(slave.fd, TCSANOW, &configured), 0);
    const termios captured = configured;

    // The terminal handles input in order, so once the slave reads the newline the stop is in effect.
    const char stop[] = { static_cast<char>(configured.c_cc[VSTOP]), '\n' };
    ASSERT_EQ(write(master.fd, stop, sizeof stop), static_cast<ssize_t>(sizeof stop));
    char line = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (read(slave.fd, &line, 1) != 1 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(line, '\n');
    const ssize_t blocked_write = write(slave.fd, "x", 1);
    // Output must remain hidden until cleanup releases XOFF.
    ASSERT_TRUE(
        blocked_write == 0 || blocked_write == 1 || (blocked_write < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
    );
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::string output;
    drain_pty_output(master.fd, output);
    ASSERT_TRUE(output.empty());

    ASSERT_TRUE(platform::restart_terminal_output_for_cleanup(slave.fd));
    platform::OutputSpan span = { "cleanup", 7 };
    ASSERT_TRUE(platform::write_terminal_cleanup(slave.fd, &span, 1, 50) == platform::OutputStatus::Written);

    const std::string expected = blocked_write == 1 ? "xcleanup" : "cleanup";
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    drain_pty_output(master.fd, output);
    if (output.size() < expected.size())
    {
        // macOS does not restart queued output when IXON changes.
        const char start = static_cast<char>(configured.c_cc[VSTART]);
        ASSERT_EQ(write(master.fd, &start, 1), 1);
    }
    await_pty(master.fd, output, [&]() { return output.size() >= expected.size(); });
    ASSERT_TRUE(output == expected);
    termios restored = {};
    ASSERT_EQ(tcgetattr(slave.fd, &restored), 0);
    ASSERT_TRUE(termios_equal(restored, captured));
}

TEST(platform, raw_mode_restoration_in_background_preserves_signal_mask)
{
    ScopedFd master(posix_openpt(O_RDWR | O_NOCTTY));
    ASSERT_TRUE(master.fd >= 0);
    ASSERT_EQ(grantpt(master.fd), 0);
    ASSERT_EQ(unlockpt(master.fd), 0);
    const char *path = ptsname(master.fd); // NOLINT(concurrency-mt-unsafe)
    ASSERT_TRUE(path != nullptr);
    ScopedFd slave(open(path, O_RDWR | O_NOCTTY));
    ASSERT_TRUE(slave.fd >= 0);
    flush_test_output_before_fork();
    const pid_t supervisor = fork();
    ASSERT_TRUE(supervisor >= 0);
    if (supervisor == 0)
    {
        if (setsid() < 0 || ioctl(slave.fd, TIOCSCTTY, 0) < 0 || dup2(slave.fd, STDIN_FILENO) < 0 ||
            std::signal(SIGTTOU, SIG_IGN) == SIG_ERR)
        {
            _exit(120);
        }
        const pid_t foreground = getpgrp();
        for (const bool initially_blocked : { false, true })
        {
            const pid_t worker = fork();
            if (worker < 0)
            {
                _exit(121);
            }
            if (worker == 0)
            {
                std::signal(SIGALRM, SIG_DFL);
                alarm(3);
                if (setpgid(0, 0) < 0 || tcsetpgrp(STDIN_FILENO, getpgrp()) < 0)
                {
                    _exit(122);
                }
                platform::ConsoleStateGuard state;
                if (!state.valid() || !state.enable_raw_mode() || tcsetpgrp(STDIN_FILENO, foreground) < 0 ||
                    std::signal(SIGTTOU, SIG_DFL) == SIG_ERR)
                {
                    _exit(123);
                }
                sigset_t signals = {};
                sigset_t after = {};
                if (sigemptyset(&signals) != 0 || sigaddset(&signals, SIGTTOU) != 0 ||
                    pthread_sigmask(initially_blocked ? SIG_BLOCK : SIG_UNBLOCK, &signals, nullptr) != 0 ||
                    !state.restore_raw_mode() || state.raw_mode_restore_pending() ||
                    pthread_sigmask(SIG_SETMASK, nullptr, &after) != 0 ||
                    sigismember(&after, SIGTTOU) != (initially_blocked ? 1 : 0))
                {
                    _exit(124);
                }
                _exit(0);
            }
            int status = 0;
            pid_t waited = 0;
            while ((waited = waitpid(worker, &status, WUNTRACED)) < 0 && errno == EINTR)
            {
            }
            if (waited != worker || !WIFEXITED(status))
            {
                kill(worker, SIGKILL);
                while (waitpid(worker, &status, 0) < 0 && errno == EINTR)
                {
                }
                _exit(125);
            }
            if (WEXITSTATUS(status) != 0)
            {
                _exit(WEXITSTATUS(status));
            }
        }
        _exit(0);
    }
    int status = 0;
    pid_t waited = 0;
    while ((waited = waitpid(supervisor, &status, 0)) < 0 && errno == EINTR)
    {
    }
    ASSERT_EQ(waited, supervisor);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
}

TEST(platform, query_interruption_survives_canceled_suspend)
{
    TermGraphics interrupted;
    terminal::detail::collect_query_replies(
        [](char *, int, int timeout_ms)
        {
            if (timeout_ms == 0)
            {
                // Cancel the stop after the query aborts during the drain.
                platform::detail::job_control_handler(SIGCONT);
                return -1;
            }
            platform::detail::job_control_handler(SIGTSTP);
            return 0;
        },
        interrupted, [](const char *, int) {}
    );
    ASSERT_TRUE(interrupted.interrupted);
    ASSERT_FALSE(platform::control_requested());

    TermGraphics retried;
    terminal::detail::collect_query_replies(
        [](char *out, int cap, int timeout_ms)
        {
            if (timeout_ms == 0)
            {
                return -1;
            }
            constexpr char reply[] = "\033_Gi=31;OK\033\\\033[0n";
            constexpr int length = sizeof reply - 1;
            ASSERT_TRUE(cap >= length);
            std::memcpy(out, reply, length);
            return length;
        },
        retried, [](const char *, int) {}
    );
    ASSERT_FALSE(retried.interrupted);
    ASSERT_TRUE(retried.kitty);
}

TEST(platform, query_continues_when_suspend_is_canceled_before_observation)
{
    TermGraphics completed;
    terminal::detail::collect_query_replies(
        [](char *out, int cap, int timeout_ms)
        {
            if (timeout_ms == 0)
            {
                return -1;
            }
            platform::detail::job_control_handler(SIGTSTP);
            platform::detail::job_control_handler(SIGCONT);
            constexpr char reply[] = "\033[?62;4c\033[0n";
            constexpr int length = sizeof reply - 1;
            ASSERT_TRUE(cap >= length);
            std::memcpy(out, reply, length);
            return length;
        },
        completed, [](const char *, int) {}
    );
    ASSERT_FALSE(completed.interrupted);
    ASSERT_TRUE(completed.sixel);
    ASSERT_FALSE(platform::control_requested());
}

TEST(platform, job_control_workers_inherit_blocked_signals)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        for (const int signal : { SIGINT, SIGTERM, SIGQUIT, SIGHUP, SIGTSTP, SIGCONT })
        {
            if (std::signal(signal, SIG_DFL) == SIG_ERR)
            {
                _exit(119);
            }
        }
        if (!platform::install_interrupt_handler() || !platform::install_job_control_handler())
        {
            _exit(120);
        }
        sigset_t before = {};
        if (pthread_sigmask(SIG_SETMASK, nullptr, &before) != 0)
        {
            _exit(121);
        }
        bool worker_blocked = false;
        std::thread worker;
        {
            const platform::WorkerSignalMask guard;
            if (!guard.valid())
            {
                _exit(122);
            }
            worker = std::thread(
                [&]()
                {
                    sigset_t mask = {};
                    worker_blocked = pthread_sigmask(SIG_SETMASK, nullptr, &mask) == 0;
                    for (const int signal : { SIGINT, SIGTERM, SIGQUIT, SIGHUP, SIGTSTP, SIGCONT })
                    {
                        worker_blocked = worker_blocked && sigismember(&mask, signal) == 1;
                    }
                }
            );
        }
        worker.join();
        sigset_t after = {};
        if (!worker_blocked || pthread_sigmask(SIG_SETMASK, nullptr, &after) != 0)
        {
            _exit(123);
        }
        for (const int signal : { SIGINT, SIGTERM, SIGQUIT, SIGHUP, SIGTSTP, SIGCONT })
        {
            if (sigismember(&before, signal) != sigismember(&after, signal))
            {
                _exit(124);
            }
        }
        _exit(0);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
}

TEST(platform, job_control_requests_are_separate_and_continue_cancels_stop)
{
    platform::detail::suspend_flag = 0;
    platform::detail::job_control_handler(SIGTSTP);
    ASSERT_TRUE(platform::suspend_requested());
    ASSERT_FALSE(platform::interrupt_requested());
    platform::detail::job_control_handler(SIGCONT);
    ASSERT_FALSE(platform::suspend_requested());
}

namespace
{
    bool checked_handoff_handler(void (*handler)(int))
    {
        if (handler == platform::detail::job_control_handler)
        {
            sigset_t pending = {};
            sigset_t mask = {};
            if (sigpending(&pending) != 0 || pthread_sigmask(SIG_SETMASK, nullptr, &mask) != 0 ||
                sigismember(&pending, SIGTSTP) != 0 || sigismember(&mask, SIGTSTP) != 1)
            {
                return false;
            }
        }
        return platform::detail::set_suspend_handler(handler);
    }
} // namespace

TEST(platform, job_control_handoff_preserves_continuation_at_each_stop_boundary)
{
    enum class ContinueAt : uint8_t
    {
        BeforeHandoff,
        BeforeRaise,
        AfterRaise,
        DefaultHandler,
        AfterStop,
    };
    for (const ContinueAt when : { ContinueAt::BeforeHandoff, ContinueAt::BeforeRaise, ContinueAt::AfterRaise,
                                   ContinueAt::DefaultHandler, ContinueAt::AfterStop })
    {
        for (const bool ignored_continue : { false, true })
        {
            const bool expect_stop = when == ContinueAt::AfterStop;
            flush_test_output_before_fork();
            const pid_t child = fork();
            ASSERT_TRUE(child >= 0);
            if (child == 0)
            {
                // Keep the group non-orphaned so a stray SIGTSTP stops it.
                if (setpgid(0, 0) != 0 || std::signal(SIGALRM, SIG_DFL) == SIG_ERR ||
                    std::signal(SIGTSTP, SIG_DFL) == SIG_ERR ||
                    std::signal(SIGCONT, ignored_continue ? SIG_IGN : SIG_DFL) == SIG_ERR)
                {
                    _exit(120);
                }
                alarm(5);
                sigset_t mask = {};
                if (sigemptyset(&mask) != 0 || sigaddset(&mask, SIGUSR1) != 0 ||
                    pthread_sigmask(SIG_SETMASK, &mask, nullptr) != 0 || !platform::install_job_control_handler() ||
                    std::raise(SIGTSTP) != 0)
                {
                    _exit(121);
                }
                if (when == ContinueAt::BeforeHandoff)
                {
                    if (sigaddset(&mask, SIGCONT) != 0 || pthread_sigmask(SIG_SETMASK, &mask, nullptr) != 0 ||
                        std::raise(SIGCONT) != 0)
                    {
                        _exit(122);
                    }
                }
                platform::detail::RaiseSignalFn raise_signal = std::raise;
                platform::detail::SetSuspendHandlerFn set_handler = checked_handoff_handler;
                if (when == ContinueAt::BeforeRaise)
                {
                    raise_signal = [](int signal) { return std::raise(SIGCONT) == 0 ? std::raise(signal) : -1; };
                }
                else if (when == ContinueAt::AfterRaise)
                {
                    raise_signal = [](int signal) { return std::raise(signal) == 0 ? std::raise(SIGCONT) : -1; };
                }
                else if (when == ContinueAt::DefaultHandler)
                {
                    set_handler = [](void (*handler)(int))
                    { return checked_handoff_handler(handler) && (handler != SIG_DFL || std::raise(SIGCONT) == 0); };
                }
                if (!platform::detail::suspend_handoff(set_handler, raise_signal) || platform::suspend_requested())
                {
                    _exit(123);
                }
                sigset_t restored = {};
                struct sigaction action = {};
                if (pthread_sigmask(SIG_SETMASK, nullptr, &restored) != 0 ||
                    sigaction(SIGTSTP, nullptr, &action) != 0 ||
                    action.sa_handler != platform::detail::job_control_handler ||
                    sigaction(SIGCONT, nullptr, &action) != 0 ||
                    action.sa_handler != platform::detail::job_control_handler)
                {
                    _exit(124);
                }
                for (const int signal : { SIGTSTP, SIGCONT, SIGUSR1, SIGUSR2, SIGINT, SIGTERM, SIGQUIT, SIGHUP })
                {
                    if (sigismember(&mask, signal) != sigismember(&restored, signal))
                    {
                        _exit(125);
                    }
                }
                _exit(0);
            }
            int status = 0;
            pid_t waited = 0;
            while ((waited = waitpid(child, &status, WUNTRACED)) < 0 && errno == EINTR)
            {
            }
            const bool stopped = waited == child && WIFSTOPPED(status);
            const int stop_signal = stopped ? WSTOPSIG(status) : 0;
            if (stopped)
            {
                // Terminate instead of masking a lost continuation.
                static_cast<void>(expect_stop ? continue_stopped(child) : kill(child, SIGKILL));
                while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
                {
                }
            }
            ASSERT_EQ(waited, child);
            ASSERT_EQ(stopped, expect_stop);
            if (stopped)
            {
                ASSERT_EQ(stop_signal, SIGTSTP);
            }
            ASSERT_TRUE(WIFEXITED(status));
            ASSERT_EQ(WEXITSTATUS(status), 0);
        }
    }
}

TEST(platform, job_control_handoff_preserves_termination_at_default_handler)
{
    for (const int termination : { SIGINT, SIGTERM, SIGQUIT, SIGHUP })
    {
        for (const bool initially_blocked : { false, true })
        {
            flush_test_output_before_fork();
            const pid_t child = fork();
            ASSERT_TRUE(child >= 0);
            if (child == 0)
            {
                // Keep the group non-orphaned so SIGTSTP produces a real stop.
                sigset_t mask = {};
                if (setpgid(0, 0) != 0 || sigemptyset(&mask) != 0 || sigaddset(&mask, SIGUSR1) != 0 ||
                    (initially_blocked && sigaddset(&mask, termination) != 0) ||
                    pthread_sigmask(SIG_SETMASK, &mask, nullptr) != 0 || std::signal(termination, SIG_DFL) == SIG_ERR ||
                    std::signal(SIGTSTP, SIG_DFL) == SIG_ERR || !platform::install_interrupt_handler() ||
                    !platform::install_job_control_handler() || std::raise(SIGTSTP) != 0)
                {
                    _exit(120);
                }
                static int injected_signal = 0;
                injected_signal = termination;
                const bool completed = platform::detail::suspend_handoff(
                    [](void (*handler)(int)) {
                        return checked_handoff_handler(handler) &&
                               (handler != SIG_DFL || std::raise(injected_signal) == 0);
                    }
                );
                sigset_t restored = {};
                if (!completed || platform::suspend_requested() ||
                    platform::detail::interrupt_flag != (initially_blocked ? 0 : termination) ||
                    pthread_sigmask(SIG_SETMASK, nullptr, &restored) != 0)
                {
                    _exit(121);
                }
                for (const int signal : { SIGTSTP, SIGCONT, SIGUSR1, SIGINT, SIGTERM, SIGQUIT, SIGHUP })
                {
                    if (sigismember(&mask, signal) != sigismember(&restored, signal))
                    {
                        _exit(122);
                    }
                }
                _exit(0);
            }
            int status = 0;
            pid_t waited = 0;
            while ((waited = waitpid(child, &status, WUNTRACED)) < 0 && errno == EINTR)
            {
            }
            const bool stopped = waited == child && WIFSTOPPED(status);
            if (stopped)
            {
                static_cast<void>(initially_blocked ? continue_stopped(child) : kill(child, SIGKILL));
                while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
                {
                }
            }
            ASSERT_EQ(waited, child);
            ASSERT_EQ(stopped, initially_blocked);
            ASSERT_TRUE(WIFEXITED(status));
            ASSERT_EQ(WEXITSTATUS(status), 0);
        }
    }
}

TEST(platform, job_control_install_preserves_ignored_stop)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        if (std::signal(SIGTSTP, SIG_IGN) == SIG_ERR || !platform::install_job_control_handler())
        {
            _exit(1);
        }
        struct sigaction action = {};
        _exit(
            sigaction(SIGTSTP, nullptr, &action) == 0 && action.sa_handler == SIG_IGN &&
                    !platform::detail::job_control_installed
                ? 0
                : 2
        );
    }
    int status = 0;
    pid_t waited = 0;
    while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
    {
    }
    ASSERT_EQ(waited, child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
}

TEST(platform, job_control_preserves_ignored_continue_through_cleanup)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        if (std::signal(SIGTSTP, SIG_DFL) == SIG_ERR || std::signal(SIGCONT, SIG_IGN) == SIG_ERR ||
            !platform::install_job_control_handler())
        {
            _exit(120);
        }
        struct sigaction action = {};
        if (sigaction(SIGCONT, nullptr, &action) != 0 || action.sa_handler != platform::detail::job_control_handler ||
            platform::finish_termination(0) != 0)
        {
            _exit(121);
        }
        _exit(sigaction(SIGCONT, nullptr, &action) == 0 && action.sa_handler == SIG_IGN ? 0 : 122);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
}

#endif

TEST(platform, version_reply_is_read_once_complete)
{
    bool seen = false;
    std::string version;
    const std::string reply = "\033[?62c\033P>|tmux 3.4\033\\\033[0n";
    terminal::detail::scan_version_reply(reply.data(), static_cast<int>(reply.size()) - 6, seen, version);
    ASSERT_FALSE(seen);
    terminal::detail::scan_version_reply(reply.data(), static_cast<int>(reply.size()), seen, version);
    ASSERT_TRUE(seen);
    ASSERT_TRUE(version == "tmux 3.4");
    const std::string none = "\033[0n";
    seen = false;
    terminal::detail::scan_version_reply(none.data(), static_cast<int>(none.size()), seen, version);
    ASSERT_FALSE(seen);
}
