#include "tests/test.h"
#include "tests/platform/test_util.h"
#include "tests/platform/test_termios_util.h"
#include "src/platform/console.h"
#include "src/platform/control.h"
#include "src/platform/terminal_io.h"
#include "src/terminal/query.h"

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>
#endif

using platform_test::ScopedFd;
using platform_test::ScopedStdoutCapture;
#ifndef _WIN32
using platform_test::reset_termios_calls;
using platform_test::scripted_tcgetattr;
using platform_test::scripted_tcsetattr;
using platform_test::termios_calls;
using platform_test::termios_equal;
#endif

#ifndef _WIN32
namespace
{
    struct TerminalWriteScript
    {
        int64_t counts[6] = {};
        int errors[6] = {};
        int calls = 0;
        int suspend_at = -1;
        bool write_through = false;
        char output[256] = {};
        size_t size = 0;
    };

    TerminalWriteScript &terminal_write_script()
    {
        static TerminalWriteScript script;
        return script;
    }

    int64_t scripted_terminal_write(const char *data, size_t size)
    {
        auto &script = terminal_write_script();
        if (script.calls >= 6)
        {
            errno = EINVAL;
            return -1;
        }
        const int call = script.calls++;
        const int64_t count = script.counts[call];
        if (count > 0)
        {
            const auto bytes = static_cast<size_t>(count);
            if (bytes > size || bytes > sizeof script.output - script.size)
            {
                errno = EINVAL;
                return -1;
            }
            if (script.write_through && platform::detail::write_terminal_bytes(data, bytes) != count)
            {
                return -1;
            }
            std::memcpy(script.output + script.size, data, bytes);
            script.size += bytes;
        }
        if (call == script.suspend_at)
        {
            platform::detail::job_control_handler(SIGTSTP);
        }
        errno = script.errors[call];
        return count;
    }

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

    bool read_pipe_value(int fd, void *value, size_t size)
    {
        auto *bytes = static_cast<unsigned char *>(value);
        size_t received = 0;
        while (received < size)
        {
            const ssize_t result = read(fd, bytes + received, size - received);
            if (result > 0)
            {
                received += static_cast<size_t>(result);
            }
            else if (result == 0 || errno != EINTR)
            {
                return false;
            }
        }
        return true;
    }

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

    void require_exclusive_terminal(int fd, const char *path)
    {
        ASSERT_TRUE(ioctl(fd, TIOCEXCL) == 0);
        ScopedFd reopened(open(path, O_WRONLY | O_NOCTTY | O_NONBLOCK));
        if (reopened.fd < 0)
        {
            ASSERT_EQ(errno, EBUSY);
            return;
        }
        // Some PTY drivers let owners bypass exclusivity, so also remove permissions.
        ASSERT_TRUE(fchmod(fd, 0) == 0);
        ScopedFd denied(open(path, O_WRONLY | O_NOCTTY | O_NONBLOCK));
        if (denied.fd >= 0 && geteuid() == 0)
        {
            SKIP("root opens the terminal past TIOCEXCL and its mode here");
        }
        ASSERT_TRUE(denied.fd < 0);
        ASSERT_EQ(errno, EACCES);
    }

    int terminal_status_flags(int fd)
    {
        const int flags = fcntl(fd, F_GETFL, 0);
        ASSERT_TRUE(flags >= 0);
        // Ignore Darwin's internal file-status flags such as FWASWRITTEN.
        return flags & (O_ACCMODE | O_APPEND | O_NONBLOCK | O_SYNC | O_ASYNC);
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
        _exit(status == 17 && platform::suspend_requested() ? 0 : 121);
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

TEST(platform, terminal_write_retries_partial_writes_and_repeated_eintr)
{
    terminal_write_script() = {};
    auto &script = terminal_write_script();
    script.counts[0] = 2;
    script.counts[1] = -1;
    script.errors[1] = EINTR;
    script.counts[2] = -1;
    script.errors[2] = EINTR;
    script.counts[3] = 4;
    ASSERT_TRUE(platform::write_terminal("abcdef", 6, false, scripted_terminal_write));
    ASSERT_EQ(script.calls, 4);
    ASSERT_EQ(script.size, static_cast<size_t>(6));
    ASSERT_TRUE(std::memcmp(script.output, "abcdef", 6) == 0);
}

TEST(platform, terminal_write_cancels_with_paused_output_before_syscall_and_during_wait)
{
    for (const bool before_syscall : { true, false })
    {
        ScopedFd master(open_nonblocking_master());
        ASSERT_TRUE(master.fd >= 0);
        ASSERT_EQ(grantpt(master.fd), 0);
        ASSERT_EQ(unlockpt(master.fd), 0);
        const char *path = ptsname(master.fd); // NOLINT(concurrency-mt-unsafe)
        ASSERT_TRUE(path != nullptr);
        ScopedFd slave(open(path, O_RDWR | O_NOCTTY | O_NONBLOCK));
        ASSERT_TRUE(slave.fd >= 0);
        // NOLINTNEXTLINE(concurrency-mt-unsafe): parent owns PTY flow control
        ASSERT_EQ(tcflow(slave.fd, TCOOFF), 0);
        // Exhaust bytes that macOS queues while paused.
        const std::string padding(4096, 'x');
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        ssize_t written = 0;
        while (std::chrono::steady_clock::now() < deadline)
        {
            written = write(slave.fd, padding.data(), padding.size());
            if (written < 0 && errno != EINTR)
            {
                break;
            }
        }
        ASSERT_TRUE(written < 0 && errno == EAGAIN);
        const int flags = fcntl(slave.fd, F_GETFL, 0);
        ASSERT_TRUE(flags >= 0);
        const int blocking_flags = static_cast<int>(static_cast<unsigned>(flags) & ~static_cast<unsigned>(O_NONBLOCK));
        ASSERT_EQ(fcntl(slave.fd, F_SETFL, blocking_flags), 0);
        int ready[2] = { -1, -1 };
        ASSERT_EQ(pipe(ready), 0);
        ScopedFd ready_read(ready[0]);
        ScopedFd ready_write(ready[1]);
        flush_test_output_before_fork();
        const pid_t child = fork();
        ASSERT_TRUE(child >= 0);
        if (child == 0)
        {
            if (std::signal(SIGALRM, SIG_DFL) == SIG_ERR)
            {
                _exit(120);
            }
            alarm(3);
            sigset_t mask = {};
            sigemptyset(&mask);
            if (pthread_sigmask(SIG_SETMASK, &mask, nullptr) != 0 ||
                std::signal(SIGTSTP, platform::detail::job_control_handler) == SIG_ERR ||
                dup2(slave.fd, STDOUT_FILENO) < 0)
            {
                _exit(121);
            }
            platform::detail::suspend_flag = 0;
            static bool inject_before = false;
            static int notify_fd = -1;
            inject_before = before_syscall;
            notify_fd = ready_write.fd;
            const bool completed = platform::write_terminal(
                "x", 1, true,
                [](const char *data, size_t size) -> int64_t
                {
                    if (inject_before)
                    {
                        std::raise(SIGTSTP);
                    }
                    else if (notify_fd >= 0)
                    {
                        constexpr char marker = 'w';
                        if (write(notify_fd, &marker, 1) != 1)
                        {
                            _exit(122);
                        }
                        notify_fd = -1;
                    }
                    return platform::detail::write_terminal_bytes(data, size);
                }
            );
            _exit(
                !completed && platform::suspend_requested() && fcntl(STDOUT_FILENO, F_GETFL, 0) == blocking_flags ? 0
                                                                                                                  : 123
            );
        }
        close(ready_write.fd);
        ready_write.fd = -1;
        if (!before_syscall)
        {
            char marker = 0;
            const bool notified = read_pipe_value(ready_read.fd, &marker, 1);
            if (notified)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                kill(child, SIGTSTP);
            }
        }
        int status = 0;
        pid_t waited = 0;
        while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
        {
        }
        ASSERT_EQ(waited, child);
        ASSERT_TRUE(WIFEXITED(status));
        ASSERT_EQ(WEXITSTATUS(status), 0);
        ASSERT_EQ(fcntl(slave.fd, F_GETFL, 0), blocking_flags);
    }
}

TEST(platform, cancelable_terminal_write_restores_flags_after_success_and_error)
{
    ScopedStdoutCapture capture;
    ASSERT_TRUE(capture.valid);
    const int original_flags = fcntl(STDOUT_FILENO, F_GETFL, 0);
    ASSERT_TRUE(original_flags >= 0);
    for (const int flags : { original_flags, original_flags | O_NONBLOCK })
    {
        ASSERT_EQ(fcntl(STDOUT_FILENO, F_SETFL, flags), 0);
        for (const bool success : { true, false })
        {
            terminal_write_script() = {};
            auto &script = terminal_write_script();
            script.counts[0] = 2;
            script.counts[1] = -1;
            script.errors[1] = success ? EINTR : EIO;
            script.counts[2] = 4;
            ASSERT_EQ(platform::write_terminal("abcdef", 6, true, scripted_terminal_write), success);
            ASSERT_EQ(fcntl(STDOUT_FILENO, F_GETFL, 0), flags);
        }
    }
}

TEST(platform, mouse_cleanup_resets_interrupted_escape_before_releasing_ownership)
{
    for (const char *partial : { "", "\033", "\033_Ga=T,m=1;AAAA", "\033Pq", "\033[?1002" })
    {
        ScopedStdoutCapture capture;
        ASSERT_TRUE(capture.valid);
        ASSERT_TRUE(platform::write_terminal(partial));
        const bool mouse_pending = !platform::disable_mouse();
        ASSERT_FALSE(mouse_pending);
        // Mouse resets must follow the terminated partial escape.
        ASSERT_TRUE(capture.read() == std::string(partial) + "\033\\\033[?1002l\033[?1006l");
    }
}

TEST(platform, terminal_reacquisition_skips_mouse_and_queries_for_pending_control)
{
    ScopedStdoutCapture capture;
    ASSERT_TRUE(capture.valid);
    platform::detail::suspend_flag = 1;
    bool canceled = false;
    const bool mouse_ready = platform::enable_mouse(true, &canceled);
    platform::request_cell_size();
    platform::request_sixel_geometry();
    platform::detail::suspend_flag = 0;
    ASSERT_FALSE(mouse_ready);
    ASSERT_TRUE(canceled);
    ASSERT_TRUE(capture.read().empty());
}

TEST(platform, terminal_cleanup_preserves_shared_flags_on_exclusive_terminal)
{
    ScopedFd master(open_nonblocking_master());
    ASSERT_TRUE(master.fd >= 0);
    ASSERT_TRUE(grantpt(master.fd) == 0);
    ASSERT_TRUE(unlockpt(master.fd) == 0);
    const char *path = ptsname(master.fd); // NOLINT(concurrency-mt-unsafe)
    ASSERT_TRUE(path != nullptr);
    ScopedFd slave(open(path, O_RDWR | O_NOCTTY));
    ASSERT_TRUE(slave.fd >= 0);
    require_exclusive_terminal(slave.fd, path);
    const int original_flags = terminal_status_flags(slave.fd);
    ASSERT_TRUE(original_flags >= 0);
    for (const int flags : { original_flags, original_flags | O_NONBLOCK })
    {
        ASSERT_EQ(fcntl(slave.fd, F_SETFL, flags), 0);
        {
            ScopedStdoutCapture capture;
            ASSERT_TRUE(capture.valid);
            ASSERT_TRUE(dup2(slave.fd, STDOUT_FILENO) >= 0);
            ASSERT_TRUE(platform::write_terminal_cleanup("cleanup"));
            ASSERT_EQ(terminal_status_flags(slave.fd), flags);
        }
        std::string output;
        await_pty(master.fd, output, [&]() { return output.size() >= 7; });
        ASSERT_TRUE(output == "cleanup");
    }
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

    const char stop = static_cast<char>(configured.c_cc[VSTOP]);
    ASSERT_EQ(write(master.fd, &stop, 1), 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const ssize_t blocked_write = write(slave.fd, "x", 1);
    // Output must remain hidden until cleanup releases XOFF.
    ASSERT_TRUE(
        blocked_write == 0 || blocked_write == 1 || (blocked_write < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
    );
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::string output;
    drain_pty_output(master.fd, output);
    ASSERT_TRUE(output.empty());

    ScopedStdoutCapture capture;
    ASSERT_TRUE(capture.valid);
    ASSERT_TRUE(dup2(slave.fd, STDOUT_FILENO) >= 0);
    ASSERT_TRUE(platform::restart_terminal_output_for_cleanup());
    ASSERT_TRUE(platform::write_terminal_cleanup("cleanup"));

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

TEST(platform, terminal_cleanup_bounds_full_pipe_writes_and_restores_flags)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        std::signal(SIGALRM, SIG_DFL);
        alarm(3);
        int fds[2] = { -1, -1 };
        if (pipe(fds) != 0 || fcntl(fds[1], F_SETFL, O_NONBLOCK) != 0)
        {
            _exit(120);
        }
        char padding[4096] = {};
        while (write(fds[1], padding, sizeof padding) > 0)
        {
        }
        if (errno != EAGAIN || fcntl(fds[1], F_SETFL, 0) != 0 || dup2(fds[1], STDOUT_FILENO) < 0)
        {
            _exit(121);
        }
        const int flags = fcntl(fds[1], F_GETFL, 0);
        sigset_t before = {};
        sigset_t after = {};
        if (pthread_sigmask(SIG_SETMASK, nullptr, &before) != 0 || platform::write_terminal_cleanup("cleanup") ||
            fcntl(fds[1], F_GETFL, 0) != flags || pthread_sigmask(SIG_SETMASK, nullptr, &after) != 0 ||
            sigismember(&before, SIGTTOU) != sigismember(&after, SIGTTOU))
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

TEST(platform, terminal_final_cleanup_waits_out_a_stall_beyond_the_suspension_budget)
{
    flush_test_output_before_fork();
    const pid_t child = fork();
    ASSERT_TRUE(child >= 0);
    if (child == 0)
    {
        std::signal(SIGALRM, SIG_DFL);
        alarm(3);
        int fds[2] = { -1, -1 };
        if (pipe(fds) != 0 || fcntl(fds[1], F_SETFL, O_NONBLOCK) != 0)
        {
            _exit(120);
        }
        char padding[4096] = {};
        while (write(fds[1], padding, sizeof padding) > 0)
        {
        }
        if (errno != EAGAIN || fcntl(fds[1], F_SETFL, 0) != 0 || dup2(fds[1], STDOUT_FILENO) < 0)
        {
            _exit(121);
        }
        const int flags = fcntl(fds[1], F_GETFL, 0);
        // Four times the suspension budget, well inside the exit budget.
        std::thread consumer(
            [reader = fds[0]]()
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                char buffer[4096];
                while (read(reader, buffer, sizeof buffer) == static_cast<ssize_t>(sizeof buffer))
                {
                }
            }
        );
        const bool written = platform::write_terminal_final_cleanup("cleanup");
        consumer.join();
        if (!written || fcntl(fds[1], F_GETFL, 0) != flags)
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

TEST(platform, terminal_write_stops_on_permanent_error_or_no_progress)
{
    for (const int64_t result : { int64_t{ -1 }, int64_t{ 0 } })
    {
        terminal_write_script() = {};
        auto &script = terminal_write_script();
        script.counts[0] = 2;
        script.counts[1] = result;
        script.errors[1] = EIO;
        ASSERT_FALSE(platform::write_terminal("abcdef", 6, false, scripted_terminal_write));
        ASSERT_EQ(script.calls, 2);
        ASSERT_EQ(script.size, static_cast<size_t>(2));
        ASSERT_TRUE(std::memcmp(script.output, "ab", 2) == 0);
    }
}

TEST(platform, terminal_write_abandons_frame_but_finishes_cleanup_for_control_request)
{
    terminal_write_script() = {};
    auto &script = terminal_write_script();
    script.counts[0] = 8;
    script.suspend_at = 0;
    constexpr char frame[] = "\033[?2026hframe\033[?2026l";
    const bool frame_written = platform::write_terminal(frame, sizeof frame - 1, true, scripted_terminal_write);
    const int frame_calls = script.calls;
    script.counts[1] = -1;
    script.errors[1] = EINTR;
    script.counts[2] = 8;
    constexpr char cleanup[] = "\033[?2026l";
    const bool cleanup_written = platform::write_terminal(cleanup, sizeof cleanup - 1, false, scripted_terminal_write);
    platform::detail::suspend_flag = 0;
    ASSERT_FALSE(frame_written);
    ASSERT_EQ(frame_calls, 1);
    ASSERT_TRUE(cleanup_written);
    ASSERT_EQ(script.calls, 3);
    ASSERT_EQ(script.size, static_cast<size_t>(16));
    ASSERT_TRUE(std::memcmp(script.output, "\033[?2026h\033[?2026l", 16) == 0);
}

TEST(platform, graphics_query_write_records_control_cancellation_at_each_prefix)
{
    constexpr char partial_query[] = "\033[?1049h\033_Gi=31,";
    // Include shell-screen recovery before alternate-screen entry.
    for (size_t split = 0; split < sizeof partial_query; ++split)
    {
        ScopedStdoutCapture recovery;
        ASSERT_TRUE(recovery.valid);
        terminal_write_script() = {};
        auto &script = terminal_write_script();
        script.counts[0] = static_cast<int64_t>(split);
        script.suspend_at = 0;
        script.write_through = true;
        if (split == 0)
        {
            platform::detail::suspend_flag = 1;
        }
        constexpr char pending_output[] = "pending output";
        std::fputs(pending_output, stdout);
        const TermGraphics result = platform::query_term_graphics(
            [](char *, int, int)
            {
                ASSERT_FAIL("query read ran after its write was canceled");
                return -1;
            },
            scripted_terminal_write
        );
        platform::detail::suspend_flag = 0;
        ASSERT_TRUE(result.interrupted);
        ASSERT_FALSE(result.failed);
        ASSERT_EQ(script.calls, split == 0 ? 0 : 1);
        ASSERT_EQ(script.size, split);
        ASSERT_TRUE(std::memcmp(script.output, partial_query, split) == 0);
        ASSERT_TRUE(platform::exit_alt_screen());
        ASSERT_TRUE(
            recovery.read() ==
            std::string(pending_output) + std::string(partial_query, split) + "\033\\\033\\\033[?1049l"
        );
    }
}

TEST(platform, graphics_query_write_failure_is_not_missing_protocol_support)
{
    for (const size_t split : { size_t{ 0 }, size_t{ 2 }, size_t{ 12 } })
    {
        ScopedStdoutCapture recovery;
        ASSERT_TRUE(recovery.valid);
        terminal_write_script() = {};
        auto &script = terminal_write_script();
        const int failure = split == 0 ? 0 : 1;
        script.counts[0] = static_cast<int64_t>(split);
        script.counts[failure] = -1;
        script.errors[failure] = EIO;
        script.write_through = true;
        const TermGraphics result = platform::query_term_graphics(
            [](char *, int, int)
            {
                ASSERT_FAIL("query read ran after an output failure");
                return -1;
            },
            scripted_terminal_write
        );
        ASSERT_TRUE(result.failed);
        ASSERT_FALSE(result.interrupted);
        ASSERT_EQ(script.size, split);
        ASSERT_TRUE(recovery.read() == std::string(script.output, script.size) + "\033\\");
    }
}

TEST(platform, query_interruption_survives_canceled_suspend)
{
    ScopedStdoutCapture output;
    ASSERT_TRUE(output.valid);
    const TermGraphics interrupted = platform::query_term_graphics(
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
        }
    );
    ASSERT_TRUE(interrupted.interrupted);
    ASSERT_FALSE(platform::control_requested());

    const TermGraphics retried = platform::query_term_graphics(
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
        }
    );
    ASSERT_FALSE(retried.interrupted);
    ASSERT_TRUE(retried.kitty);
    const std::string queries = output.read();
    const size_t first = queries.find("\033[5n");
    ASSERT_TRUE(first != std::string::npos);
    ASSERT_TRUE(queries.find("\033[5n", first + 1) != std::string::npos);
}

TEST(platform, query_continues_when_suspend_is_canceled_before_observation)
{
    ScopedStdoutCapture output;
    ASSERT_TRUE(output.valid);
    const TermGraphics completed = platform::query_term_graphics(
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
        }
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
                kill(child, expect_stop ? SIGCONT : SIGKILL);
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
                kill(child, initially_blocked ? SIGCONT : SIGKILL);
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
