#include "tests/test.h"
#include "tests/platform/test_util.h"
#include "src/platform/control.h"
#include "src/terminal/input.h"
#include "src/terminal/input_feed.h"
#include "src/terminal/input_queue.h"
#include "src/terminal/input_reader.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace
{
    using Clock = std::chrono::steady_clock;
    using std::chrono::milliseconds;
    using Type = terminal::InputEvent::Type;

    // A deadline only a wait that sleeps through its wakeup reaches. A woken wait must end
    // before half of it, which leaves room for sanitizer builds on slow runners.
    constexpr std::chrono::seconds LONG_WAIT{ 10 };

    // The next event, which the thread may still have to read.
    terminal::InputEvent next_event(terminal::InputReader &reader, Clock::duration limit = LONG_WAIT)
    {
        const Clock::time_point give_up = Clock::now() + limit;
        terminal::InputEvent event = reader.poll();
        while (event.type == Type::None && Clock::now() < give_up)
        {
            reader.wait(give_up);
            event = reader.poll();
        }
        return event;
    }

    void expect_q(terminal::InputReader &reader)
    {
        const terminal::InputEvent event = next_event(reader);
        ASSERT_EQ(event.type, Type::Key);
        ASSERT_EQ(event.key.key, static_cast<uint32_t>('q'));
    }
} // namespace

// The loop sleeps through a slow frame while the terminal sends more than the queue takes. Nothing
// is lost, and the thread that waits for room still ends when it is told to.
TEST(input_queue, a_full_queue_holds_the_writer_until_there_is_room)
{
    terminal::InputQueue queue;
    const std::string block(size_t{ 256 } << 10U, 'x');
    const size_t blocks = (terminal::InputQueue::LIMIT / block.size()) + 2;
    std::atomic<size_t> pushed = 0;
    std::atomic_bool refused = false;
    std::thread writer(
        [&]
        {
            while (queue.push(block, Clock::now()))
            {
                ++pushed;
            }
            refused = true;
        }
    );
    const Clock::time_point give_up = Clock::now() + LONG_WAIT;
    std::string part(block.size(), ' ');
    size_t taken = 0;
    while (taken < blocks * block.size() && Clock::now() < give_up)
    {
        Clock::time_point at;
        const int count = queue.take(part.data(), static_cast<int>(part.size()), at);
        taken += static_cast<size_t>(count);
        if (count == 0)
        {
            static_cast<void>(queue.wait(10));
        }
    }
    queue.stop_waiting();
    writer.join();
    ASSERT_TRUE(refused);
    ASSERT_TRUE(taken >= blocks * block.size());
    ASSERT_TRUE((pushed * block.size()) - taken <= terminal::InputQueue::LIMIT + block.size());
    queue.clear();
    Clock::time_point at;
    ASSERT_EQ(queue.take(part.data(), 1, at), 0);
    ASSERT_TRUE(queue.push("q", Clock::now()));
}

#ifndef _WIN32
namespace
{
    // A pipe, a feed that reads it, and the reader behind that.
    struct Piped
    {
        int read_fd = -1;
        int write_fd = -1;
        terminal::InputFeed feed;
        terminal::InputReader reader;

        Piped() : feed(open_pipe()), reader(feed.queue(), false)
        {
            if (read_fd >= 0)
            {
                feed.start();
            }
        }
        ~Piped()
        {
            feed.stop();
            for (const int fd : { read_fd, write_fd })
            {
                if (fd >= 0)
                {
                    test_close(fd);
                }
            }
        }
        Piped(const Piped &) = delete;
        Piped &operator=(const Piped &) = delete;
        Piped(Piped &&) = delete;
        Piped &operator=(Piped &&) = delete;

        [[nodiscard]] bool push(const std::string &bytes) const
        {
            return write(write_fd, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size());
        }

      private:
        int open_pipe()
        {
            int fds[2] = { -1, -1 };
            if (pipe(fds) == 0)
            {
                read_fd = fds[0];
                write_fd = fds[1];
            }
            return read_fd;
        }
    };

    constexpr int WATCHED_SIGNALS[] = { SIGINT, SIGTSTP, SIGCONT, SIGWINCH };
    constexpr int WAKING_SIGNALS[] = { SIGINT, SIGTSTP, SIGWINCH };

    bool watched_set(sigset_t &signals)
    {
        if (sigemptyset(&signals) != 0)
        {
            return false;
        }
        for (const int signal : WATCHED_SIGNALS)
        {
            if (sigaddset(&signals, signal) != 0)
            {
                return false;
            }
        }
        return true;
    }

    void clear_requests()
    {
        platform::detail::interrupt_flag = 0;
        platform::detail::suspend_flag = 0;
    }

    // Runs `body` in a child with the interactive loop's handlers installed, so they never reach
    // this process. The child's exit status is the result: 0 passes, any other names a step.
    int with_loop_handlers(int (*body)())
    {
        // Buffered output would be written twice.
        std::fflush(stdout);
        std::fflush(stderr);
        const pid_t child = fork();
        if (child < 0)
        {
            return 200;
        }
        if (child == 0)
        {
            sigset_t watched = {};
            for (const int signal : WATCHED_SIGNALS)
            {
                if (std::signal(signal, SIG_DFL) == SIG_ERR)
                {
                    _exit(100);
                }
            }
            if (!watched_set(watched) || pthread_sigmask(SIG_UNBLOCK, &watched, nullptr) != 0 ||
                !platform::install_interrupt_handler() || !platform::install_job_control_handler() ||
                !platform::install_resize_handler())
            {
                _exit(101);
            }
            // Without the handler SIGTSTP would stop the child.
            if (!platform::detail::job_control_installed)
            {
                _exit(102);
            }
            _exit(body());
        }
        int status = 0;
        pid_t waited = 0;
        while ((waited = waitpid(child, &status, 0)) < 0 && errno == EINTR)
        {
        }
        if (waited != child)
        {
            return 201;
        }
        return WIFEXITED(status) ? WEXITSTATUS(status) : 202;
    }

    // Each signal comes from another thread while this one waits.
    int signals_end_the_wait()
    {
        Piped in;
        if (in.read_fd < 0)
        {
            return 1;
        }
        int step = 10;
        for (const int signal : WAKING_SIGNALS)
        {
            Clock::time_point before_kill;
            std::thread sender(
                [signal, &before_kill]
                {
                    std::this_thread::sleep_for(milliseconds(50));
                    before_kill = Clock::now();
                    kill(getpid(), signal);
                }
            );
            const Clock::time_point begin = Clock::now();
            in.reader.wait(begin + LONG_WAIT);
            const Clock::time_point end = Clock::now();
            sender.join();
            const bool recorded = signal == SIGINT    ? platform::interrupt_requested()
                                  : signal == SIGTSTP ? platform::suspend_requested()
                                                      : true;
            clear_requests();
            // Ending before the signal was sent is as wrong as sleeping through it. The sender's
            // sleep can start before `begin` is read, so the bound is its own clock reading.
            if (!recorded || end < before_kill || end - begin >= LONG_WAIT / 2)
            {
                return step;
            }
            step++;
        }
        return 0;
    }

    // The handler runs on another thread while this one blocks the signal, before the wait
    // starts: the loop has already checked its requests and must not sleep through this one.
    int a_signal_before_the_wait_ends_it()
    {
        Piped in;
        sigset_t watched = {};
        if (in.read_fd < 0 || !watched_set(watched) || pthread_sigmask(SIG_BLOCK, &watched, nullptr) != 0)
        {
            return 1;
        }
        int step = 10;
        for (const int signal : WAKING_SIGNALS)
        {
            std::thread raiser(
                [signal, &watched]
                {
                    if (pthread_sigmask(SIG_UNBLOCK, &watched, nullptr) == 0)
                    {
                        std::raise(signal);
                    }
                }
            );
            raiser.join();
            Clock::time_point begin = Clock::now();
            in.reader.wait(begin + LONG_WAIT);
            const Clock::duration first = Clock::now() - begin;
            // The wait consumed the wake, so the next one lasts until its deadline.
            begin = Clock::now();
            in.reader.wait(begin + milliseconds(30));
            const Clock::duration second = Clock::now() - begin;
            clear_requests();
            if (first >= LONG_WAIT / 2 || second < milliseconds(30))
            {
                return step;
            }
            step++;
        }
        return 0;
    }

    // A controlling terminal for a child that leads its session, which it must not lose before it
    // is done.
    int take_terminal()
    {
        const int master = posix_openpt(O_RDWR | O_NOCTTY);
        if (setsid() < 0 || master < 0 || grantpt(master) != 0 || unlockpt(master) != 0)
        {
            return -1;
        }
        const char *name = ptsname(master); // NOLINT(concurrency-mt-unsafe): the child has one thread
        const int terminal = name == nullptr ? -1 : open(name, O_RDWR | O_NOCTTY);
        if (terminal < 0 || ioctl(terminal, TIOCSCTTY, 0) != 0 || write(master, "q\n", 2) != 2)
        {
            return -1;
        }
        return terminal;
    }

    // A job in the background that reads the terminal is stopped, as it is without the thread.
    int a_background_read_stops_the_job()
    {
        const int terminal = take_terminal();
        if (terminal < 0)
        {
            return 1;
        }
        const pid_t job = fork();
        if (job == 0)
        {
            setpgid(0, 0);
            std::signal(SIGTTIN, SIG_DFL);
            terminal::InputFeed feed(terminal);
            feed.start();
            terminal::InputReader reader(feed.queue(), false);
            // The job reports what it read instead of being stopped.
            _exit(10 + static_cast<int>(next_event(reader).type));
        }
        setpgid(job, job);
        int status = 0;
        const pid_t waited = waitpid(job, &status, WUNTRACED);
        kill(job, SIGKILL);
        const bool stopped = waited == job && WIFSTOPPED(status) && WSTOPSIG(status) == SIGTTIN;
        if (stopped)
        {
            waitpid(job, nullptr, 0);
            return 0;
        }
        return WIFEXITED(status) ? WEXITSTATUS(status) : 2;
    }
} // namespace

TEST(input_feed, wait_ends_when_input_arrives)
{
    Piped in;
    ASSERT_TRUE(in.read_fd >= 0);
    Clock::time_point before_write;
    Clock::time_point written;
    std::thread writer(
        [&]
        {
            std::this_thread::sleep_for(milliseconds(100));
            before_write = Clock::now();
            if (in.push("q"))
            {
                written = Clock::now();
            }
        }
    );
    const Clock::time_point begin = Clock::now();
    in.reader.wait(begin + LONG_WAIT);
    const Clock::time_point end = Clock::now();
    writer.join();
    ASSERT_TRUE(written != Clock::time_point{});
    ASSERT_TRUE(end >= before_write);
    ASSERT_TRUE(end - begin < LONG_WAIT / 2);
    // The wait read nothing.
    expect_q(in.reader);
}

// The time is the terminal's, not the loop's, which looks only after the frame it draws.
TEST(input_feed, bytes_are_stamped_while_the_loop_is_busy)
{
    Piped in;
    ASSERT_TRUE(in.read_fd >= 0);
    ASSERT_TRUE(in.push("\033[0n"));
    in.reader.wait(Clock::now() + LONG_WAIT);
    std::this_thread::sleep_for(milliseconds(1));
    const Clock::time_point busy_until = Clock::now();
    const terminal::InputEvent event = next_event(in.reader);
    ASSERT_EQ(event.type, Type::Status);
    ASSERT_TRUE(event.at < busy_until);
}

TEST(input_feed, eof_gives_closed_after_the_bytes_before_it)
{
    Piped in;
    ASSERT_TRUE(in.read_fd >= 0);
    ASSERT_TRUE(in.push("q\033[1"));
    test_close(in.write_fd);
    in.write_fd = -1;
    expect_q(in.reader);
    ASSERT_EQ(next_event(in.reader).type, Type::Closed);
    ASSERT_EQ(in.reader.poll().type, Type::Closed);
}

// Ctrl+Z flushes a terminal's input, which can happen after poll reported it. An empty datagram
// is the same to the thread: poll reports it, read returns 0, and nothing is waiting after it.
TEST(input_feed, input_flushed_before_the_read_does_not_give_closed)
{
    int fds[2] = { -1, -1 };
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_DGRAM, 0, fds), 0);
    const platform_test::ScopedFd in(fds[0]);
    const platform_test::ScopedFd out(fds[1]);
    char bytes[8] = {};
    ASSERT_EQ(send(out.fd, "", 0, 0), 0);
    ASSERT_EQ(platform::read_input_slice(in.fd, bytes, sizeof bytes, 1000), 0);
    terminal::InputFeed feed(in.fd);
    feed.start();
    terminal::InputReader reader(feed.queue(), false);
    ASSERT_EQ(send(out.fd, "", 0, 0), 0);
    // The thread wakes the loop once for it.
    reader.wait(Clock::now() + LONG_WAIT);
    ASSERT_EQ(reader.poll().type, Type::None);
    ASSERT_EQ(send(out.fd, "q", 1, 0), 1);
    expect_q(reader);
}

TEST(input_feed, a_closed_descriptor_gives_closed)
{
    int fds[2] = { -1, -1 };
    ASSERT_EQ(pipe(fds), 0);
    // Out of the way of the descriptors the feed opens for itself, which would take its number.
    const int high = fcntl(fds[0], F_DUPFD, 200);
    test_close(fds[0]);
    test_close(fds[1]);
    ASSERT_TRUE(high >= 0);
    test_close(high);
    // poll() reports the stale descriptor as POLLNVAL.
    terminal::InputFeed feed(high);
    feed.start();
    terminal::InputReader reader(feed.queue(), false);
    ASSERT_EQ(next_event(reader).type, Type::Closed);
}

// Nothing reads between stop and start, so what came then is there for whoever reads next, and what
// the feed held before is gone.
TEST(input_feed, starts_again_after_a_stop)
{
    Piped in;
    ASSERT_TRUE(in.read_fd >= 0);
    ASSERT_TRUE(in.push("x"));
    in.reader.wait(Clock::now() + LONG_WAIT);
    in.feed.stop();
    in.feed.stop();
    ASSERT_TRUE(in.push("q"));
    in.feed.start();
    in.feed.start();
    terminal::InputReader reader(in.feed.queue(), false);
    expect_q(reader);
}

TEST(input_feed, stops_while_it_waits_for_room)
{
    Piped in;
    ASSERT_TRUE(in.read_fd >= 0);
    const std::string block(size_t{ 32 } << 10U, 'x');
    const size_t enough = (terminal::InputQueue::LIMIT / block.size()) + 4;
    std::atomic<size_t> pushed = 0;
    std::thread writer(
        [&]
        {
            // Ends when the reading end closes.
            while (in.push(block))
            {
                ++pushed;
            }
        }
    );
    const Clock::time_point give_up = Clock::now() + LONG_WAIT;
    size_t before = SIZE_MAX;
    // No more goes through once the queue and the pipe are full.
    while (Clock::now() < give_up && (pushed * block.size() < terminal::InputQueue::LIMIT || pushed != before))
    {
        before = pushed;
        std::this_thread::sleep_for(milliseconds(50));
    }
    const Clock::time_point begin = Clock::now();
    in.feed.stop();
    const Clock::duration took = Clock::now() - begin;
    const size_t held = pushed;
    std::signal(SIGPIPE, SIG_IGN); // NOLINT(cert-err33-c): restored below
    test_close(in.read_fd);
    in.read_fd = -1;
    writer.join();
    std::signal(SIGPIPE, SIG_DFL); // NOLINT(cert-err33-c)
    ASSERT_TRUE(took < LONG_WAIT / 2);
    ASSERT_TRUE(held <= enough);
}

TEST(input_feed, interrupt_suspend_and_resize_end_the_wait)
{
    ASSERT_EQ(with_loop_handlers(signals_end_the_wait), 0);
}

TEST(input_feed, a_signal_before_the_wait_ends_it_at_once)
{
    ASSERT_EQ(with_loop_handlers(a_signal_before_the_wait_ends_it), 0);
}

TEST(input_feed, a_background_job_is_stopped)
{
    ASSERT_EQ(with_loop_handlers(a_background_read_stops_the_job), 0);
}
#else
namespace
{
    // The process console as standard input, made for the test when the process has none.
    struct ScopedConsoleInput
    {
        HANDLE saved = GetStdHandle(STD_INPUT_HANDLE);
        HANDLE input = INVALID_HANDLE_VALUE;
        bool allocated = false;

        ScopedConsoleInput()
        {
            input = open();
            if (input == INVALID_HANDLE_VALUE && AllocConsole() != 0)
            {
                allocated = true;
                input = open();
            }
            if (input != INVALID_HANDLE_VALUE && SetStdHandle(STD_INPUT_HANDLE, input) == 0)
            {
                CloseHandle(input);
                input = INVALID_HANDLE_VALUE;
            }
        }
        ~ScopedConsoleInput()
        {
            SetStdHandle(STD_INPUT_HANDLE, saved);
            if (input != INVALID_HANDLE_VALUE)
            {
                CloseHandle(input);
            }
            if (allocated)
            {
                FreeConsole();
            }
        }
        ScopedConsoleInput(const ScopedConsoleInput &) = delete;
        ScopedConsoleInput &operator=(const ScopedConsoleInput &) = delete;
        ScopedConsoleInput(ScopedConsoleInput &&) = delete;
        ScopedConsoleInput &operator=(ScopedConsoleInput &&) = delete;

        bool queue(const INPUT_RECORD &record) const
        {
            DWORD written = 0;
            return WriteConsoleInputW(input, &record, 1, &written) != 0 && written == 1;
        }

      private:
        static HANDLE open()
        {
            return CreateFileW(
                L"CONIN$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0,
                nullptr
            );
        }
    };
} // namespace

TEST(input_feed, windows_wait_ends_on_a_console_key_and_on_its_timeout)
{
    const ScopedConsoleInput console;
    if (console.input == INVALID_HANDLE_VALUE)
    {
        SKIP("no console");
    }
    ASSERT_TRUE(FlushConsoleInputBuffer(console.input) != 0);
    terminal::InputFeed feed(0);
    feed.start();
    terminal::InputReader reader(feed.queue(), false);

    // Wine under `script` turns the end of the suite's standard input into a NUL keystroke, key
    // records without a character, queued when the console is first read. They may end
    // one wait early; the next must run to its deadline.
    Clock::time_point begin = Clock::now();
    reader.wait(begin + milliseconds(50));
    if (Clock::now() < begin + milliseconds(50))
    {
        static_cast<void>(reader.poll());
        begin = Clock::now();
        reader.wait(begin + milliseconds(50));
    }
    ASSERT_TRUE(Clock::now() >= begin + milliseconds(50));

    // A focus record alone wakes the wait once and is dropped, so the next wait runs to its
    // deadline instead of returning at once forever.
    INPUT_RECORD focus = {};
    focus.EventType = FOCUS_EVENT;
    focus.Event.FocusEvent.bSetFocus = TRUE;
    ASSERT_TRUE(console.queue(focus));
    begin = Clock::now();
    reader.wait(begin + std::chrono::seconds(5));
    ASSERT_TRUE(Clock::now() - begin < std::chrono::seconds(1));
    ASSERT_EQ(reader.poll().type, Type::None);
    begin = Clock::now();
    reader.wait(begin + milliseconds(50));
    ASSERT_TRUE(Clock::now() >= begin + milliseconds(50));

    // A press and its release, as a keyboard sends them.
    INPUT_RECORD key = {};
    key.EventType = KEY_EVENT;
    key.Event.KeyEvent.bKeyDown = TRUE;
    key.Event.KeyEvent.wRepeatCount = 1;
    key.Event.KeyEvent.wVirtualKeyCode = static_cast<WORD>('Q');
    key.Event.KeyEvent.uChar.UnicodeChar = L'q';
    ASSERT_TRUE(console.queue(key));
    key.Event.KeyEvent.bKeyDown = FALSE;
    ASSERT_TRUE(console.queue(key));
    expect_q(reader);
}

// Stopping must not wait for a key, and a stopped feed leaves the console to the next reader.
TEST(input_feed, windows_stop_leaves_the_console_alone)
{
    const ScopedConsoleInput console;
    if (console.input == INVALID_HANDLE_VALUE)
    {
        SKIP("no console");
    }
    ASSERT_TRUE(FlushConsoleInputBuffer(console.input) != 0);
    terminal::InputFeed feed(0);
    for (int i = 0; i < 20; i++)
    {
        feed.start();
        const Clock::time_point begin = Clock::now();
        feed.stop();
        ASSERT_TRUE(Clock::now() - begin < std::chrono::seconds(2));
    }
    INPUT_RECORD key = {};
    key.EventType = KEY_EVENT;
    key.Event.KeyEvent.bKeyDown = TRUE;
    key.Event.KeyEvent.wRepeatCount = 1;
    key.Event.KeyEvent.wVirtualKeyCode = static_cast<WORD>('Q');
    key.Event.KeyEvent.uChar.UnicodeChar = L'q';
    ASSERT_TRUE(console.queue(key));
    std::this_thread::sleep_for(milliseconds(50));
    DWORD waiting = 0;
    ASSERT_TRUE(GetNumberOfConsoleInputEvents(console.input, &waiting) != 0);
    ASSERT_TRUE(waiting >= 1);
    feed.start();
    terminal::InputReader reader(feed.queue(), false);
    expect_q(reader);
}

// Windows 10 puts an answer in front of the rest of one that is still being read.
TEST(input_feed, windows_answers_close_together_stay_whole)
{
    const ScopedConsoleInput console;
    const HANDLE output = CreateFileW(
        L"CONOUT$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr
    );
    DWORD mode = 0;
    if (console.input == INVALID_HANDLE_VALUE || GetConsoleMode(output, &mode) == 0 ||
        SetConsoleMode(output, mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING) == 0)
    {
        SKIP("no console that answers");
    }
    ASSERT_TRUE(FlushConsoleInputBuffer(console.input) != 0);
    terminal::InputFeed feed(0);
    feed.start();
    terminal::InputReader reader(feed.queue(), false);
    DWORD written = 0;
    ASSERT_TRUE(WriteFile(output, "\033[c", 3, &written, nullptr) != 0);
    // Wine's console never answers.
    const bool answers = next_event(reader, std::chrono::seconds(2)).type == Type::DeviceAttributes;
    for (int i = 0; answers && i < 1000; i++)
    {
        ASSERT_TRUE(WriteFile(output, "\033[c", 3, &written, nullptr) != 0);
        // The gaps cover the moment the first answer is read.
        const Clock::time_point second = Clock::now() + std::chrono::microseconds(i);
        while (Clock::now() < second)
        {
        }
        ASSERT_TRUE(WriteFile(output, "\033[c", 3, &written, nullptr) != 0);
        ASSERT_EQ(next_event(reader).type, Type::DeviceAttributes);
        ASSERT_EQ(next_event(reader).type, Type::DeviceAttributes);
    }
    feed.stop();
    SetConsoleMode(output, mode);
    CloseHandle(output);
    if (!answers)
    {
        SKIP("no console that answers");
    }
}
#endif
