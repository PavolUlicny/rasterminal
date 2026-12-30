#include "tests/test.h"
#include "src/terminal/session.h"
#include "src/platform/control.h"

// The session runs on a pseudo-terminal pair here; Windows consoles have no equivalent.
#ifndef _WIN32
#include "tests/platform/test_termios_util.h"
#include "tests/platform/test_util.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

using platform_test::continue_stopped;
using platform_test::ScopedFd;
using platform_test::termios_equal;

namespace
{
    constexpr auto NOT_FOUND = std::string::npos;

    struct Pty
    {
        ScopedFd master{ -1 };
        ScopedFd slave{ -1 };
        std::string path;

        Pty()
        {
            master.fd = posix_openpt(O_RDWR | O_NOCTTY);
            ASSERT_TRUE(master.fd >= 0);
            ASSERT_EQ(grantpt(master.fd), 0);
            ASSERT_EQ(unlockpt(master.fd), 0);
            const char *name = ptsname(master.fd); // NOLINT(concurrency-mt-unsafe): no other thread opens PTYs
            ASSERT_TRUE(name != nullptr);
            path = name;
            slave.fd = open(name, O_RDWR | O_NOCTTY);
            ASSERT_TRUE(slave.fd >= 0);
            winsize size = {};
            size.ws_row = 24;
            size.ws_col = 80;
            size.ws_xpixel = 800;
            size.ws_ypixel = 480;
            ASSERT_EQ(ioctl(slave.fd, TIOCSWINSZ, &size), 0);
        }
    };

    void set_window(int fd, unsigned short cols, unsigned short rows, unsigned short cell_w, unsigned short cell_h)
    {
        winsize size = {};
        size.ws_col = cols;
        size.ws_row = rows;
        size.ws_xpixel = static_cast<unsigned short>(cols * cell_w);
        size.ws_ypixel = static_cast<unsigned short>(rows * cell_h);
        ASSERT_EQ(ioctl(fd, TIOCSWINSZ, &size), 0);
    }

    void expect_cell(const terminal::Session &session, uint32_t width, uint32_t height)
    {
        const terminal::Size size = session.size();
        if (size.cell.width != width || size.cell.height != height)
        {
            ASSERT_FAIL(
                "cell " + std::to_string(size.cell.width) + "x" + std::to_string(size.cell.height) + ", expected " +
                std::to_string(width) + "x" + std::to_string(height)
            );
        }
    }

    // Through the master, which reports the slave's settings on Linux and macOS, so the check
    // still works after the slave side is revoked. Without PENDIN, which BSD sets whenever ICANON
    // turns on and clears at the next read or flush.
    termios mode_of(int master)
    {
        termios mode = {};
        ASSERT_EQ(tcgetattr(master, &mode), 0);
#ifdef PENDIN
        mode.c_lflag &= ~static_cast<tcflag_t>(PENDIN);
#endif
        return mode;
    }

    // Collects everything the session writes and answers the startup query once, when its status
    // request arrives, the way a terminal would.
    class Responder
    {
      public:
        Responder(int master, std::string reply, bool answer = true)
            : m_master(master), m_reply(std::move(reply)), m_answer(answer), m_thread([this] { run(); })
        {
        }

        ~Responder() { stop(); }

        Responder(const Responder &) = delete;
        Responder &operator=(const Responder &) = delete;
        Responder(Responder &&) = delete;
        Responder &operator=(Responder &&) = delete;

        void stop()
        {
            m_stop = true;
            if (m_thread.joinable())
            {
                m_thread.join();
            }
        }

        [[nodiscard]] std::string output() const
        {
            const std::scoped_lock lock(m_mutex);
            return m_output;
        }

        template <typename Ready> std::string wait_for(Ready ready) const
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (std::chrono::steady_clock::now() < deadline)
            {
                std::string out = output();
                if (ready(out))
                {
                    return out;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            ASSERT_FAIL("timed out waiting for terminal output");
        }

        std::string wait_for_text(const std::string &text, size_t from = 0) const
        {
            return wait_for([&text, from](const std::string &out) { return out.find(text, from) != NOT_FOUND; });
        }

        std::string wait_for_size(size_t size) const
        {
            return wait_for([size](const std::string &out) { return out.size() >= size; });
        }

      private:
        void run()
        {
            std::vector<char> buffer(1 << 16);
            while (!m_stop)
            {
                pollfd input = { m_master, POLLIN, 0 };
                if (poll(&input, 1, 10) <= 0 || (static_cast<unsigned>(input.revents) & POLLIN) == 0)
                {
                    // Linux reports POLLHUP while no slave is open; wait for one instead of spinning.
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                const ssize_t got = read(m_master, buffer.data(), buffer.size());
                if (got <= 0)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                const std::scoped_lock lock(m_mutex);
                m_output.append(buffer.data(), static_cast<size_t>(got));
                if (m_answer && !m_answered && m_output.find("\033[5n") != NOT_FOUND)
                {
                    m_answered = true;
                    size_t sent = 0;
                    while (sent < m_reply.size())
                    {
                        const ssize_t written = write(m_master, m_reply.data() + sent, m_reply.size() - sent);
                        if (written <= 0 && errno != EINTR)
                        {
                            break;
                        }
                        sent += written > 0 ? static_cast<size_t>(written) : 0;
                    }
                }
            }
        }

        int m_master;
        std::string m_reply;
        bool m_answer;
        bool m_answered = false;
        std::atomic_bool m_stop = false;
        mutable std::mutex m_mutex;
        std::string m_output;
        std::thread m_thread;
    };

    constexpr char DA1_WITHOUT_SIXEL[] = "\033[?62;22c";
    constexpr char DSR_OK[] = "\033[0n";

    // A terminal with everything: kitty graphics by PNG, cell size 10x20, synchronized output, pixel
    // mouse, kitty keyboard flags before DA1, sixel in DA1 and both XTSMGRAPHICS items.
    std::string full_reply()
    {
        return std::string("\033_Gi=33;OK\033\\\033_Gi=34;EBADPNG:x\033\\") + "\033[6;20;10t" + "\033[?2026;2$y" +
               "\033[?1016;1$y" + "\033[?1u" + "\033[?62;4;22c" + "\033[?2;0;1000;600S" + "\033[?1;0;256S" + DSR_OK;
    }

    std::string plain_reply(const std::string &before_da1 = "")
    {
        return before_da1 + DA1_WITHOUT_SIXEL + DSR_OK;
    }

    // Splits terminal output into escape sequences and drops plain text.
    std::vector<std::string> escapes(const std::string &bytes)
    {
        std::vector<std::string> found;
        size_t i = 0;
        while (i < bytes.size())
        {
            if (bytes[i] != '\033' || i + 1 >= bytes.size())
            {
                i++;
                continue;
            }
            size_t end = i + 2;
            const char kind = bytes[i + 1];
            if (kind == '[')
            {
                while (end < bytes.size() && (bytes[end] < 0x40 || bytes[end] > 0x7E))
                {
                    end++;
                }
                end++;
            }
            else if (kind == ']' || kind == '_' || kind == 'P')
            {
                const size_t terminator = bytes.find("\033\\", i + 2);
                end = terminator == NOT_FOUND ? bytes.size() : terminator + 2;
            }
            end = std::min(end, bytes.size());
            found.push_back(bytes.substr(i, end - i));
            i = end;
        }
        return found;
    }

    // The escape that undoes a mode change, or nothing for an escape with no state to undo.
    std::string undo_of(const std::string &escape)
    {
        if (escape.starts_with("\033[?") && (escape.back() == 'h' || escape.back() == 'l'))
        {
            return escape.substr(0, escape.size() - 1) + (escape.back() == 'h' ? "l" : "h");
        }
        if (escape.starts_with("\033[>") && escape.back() == 'u')
        {
            return "\033[<u";
        }
        if (escape == "\033[22;0t")
        {
            return "\033[23;0t";
        }
        return {};
    }

    size_t index_of(const std::vector<std::string> &list, const std::string &item)
    {
        const auto found = std::ranges::find(list, item);
        return found == list.end() ? NOT_FOUND : static_cast<size_t>(found - list.begin());
    }

    size_t count_of(const std::string &text, const std::string &needle)
    {
        size_t count = 0;
        for (size_t at = text.find(needle); at != NOT_FOUND; at = text.find(needle, at + 1))
        {
            count++;
        }
        return count;
    }

    // The startup query leaves the alternate screen after the replies come, so it may still be in
    // flight when the session's constructor returns. Returns where the output after it starts.
    size_t after_query(const Responder &responder)
    {
        constexpr std::string_view leave = "\033[?1049l";
        const std::string out = responder.wait_for_text(std::string(leave));
        return out.find(leave) + leave.size();
    }

    // Writes a frame and returns everything since `from` up to it, which proves no earlier call
    // left bytes still in flight.
    std::string until_marker(terminal::Session &session, const Responder &responder, size_t from, const char *marker)
    {
        ASSERT_EQ(session.write(marker), terminal::WriteResult::Written);
        const std::string out = responder.wait_for_text(marker, from);
        const size_t at = out.find(marker, from);
        // A synchronized frame begins just before the marker.
        const size_t sync = out.rfind("\033[?2026h", at);
        if (sync == NOT_FOUND || sync < from)
        {
            return out.substr(from, at - from);
        }
        // Leaves nothing of the frame in flight for a caller that measures the output next.
        responder.wait_for_text("\033[?2026l", at);
        return out.substr(from, sync - from);
    }

    struct ScopedChild
    {
        pid_t pid;
        explicit ScopedChild(pid_t child) : pid(child) {}
        ~ScopedChild()
        {
            if (pid > 0)
            {
                kill(pid, SIGKILL);
                int status = 0;
                while (waitpid(pid, &status, 0) < 0 && errno == EINTR)
                {
                }
            }
        }
        ScopedChild(const ScopedChild &) = delete;
        ScopedChild &operator=(const ScopedChild &) = delete;
        ScopedChild(ScopedChild &&) = delete;
        ScopedChild &operator=(ScopedChild &&) = delete;
    };

    pid_t fork_child()
    {
        // The child exits with _exit, which never flushes stdio buffers it shares with the parent.
        ASSERT_EQ(std::fflush(stdout), 0);
        ASSERT_EQ(std::fflush(stderr), 0);
        const pid_t pid = fork();
        ASSERT_TRUE(pid >= 0);
        return pid;
    }

    int wait_status(ScopedChild &child, int options)
    {
        int status = 0;
        pid_t waited = 0;
        while ((waited = waitpid(child.pid, &status, options)) < 0 && errno == EINTR)
        {
        }
        ASSERT_EQ(waited, child.pid);
        if (!WIFSTOPPED(status))
        {
            child.pid = -1;
        }
        return status;
    }

    template <typename T> T read_value(int fd)
    {
        pollfd input = { fd, POLLIN, 0 };
        ASSERT_EQ(poll(&input, 1, 10000), 1);
        T value{};
        ASSERT_EQ(read(fd, &value, sizeof value), static_cast<ssize_t>(sizeof value));
        return value;
    }

    char read_signal(int fd)
    {
        return read_value<char>(fd);
    }

    void send_signal(int fd, char byte)
    {
        if (write(fd, &byte, 1) != 1)
        {
            _exit(110);
        }
    }

    // A process whose controlling terminal is `pty`, started by a session leader that stays until
    // the test ends, as a shell does: FreeBSD drops the output the terminal has not read yet when
    // the leader exits.
    class TerminalChild
    {
      public:
        template <typename Body> TerminalChild(const Pty &pty, Body body)
        {
            int report[2] = { -1, -1 };
            ASSERT_EQ(pipe(report), 0);
            m_report.fd = report[0];
            const ScopedFd report_write(report[1]);
            m_leader.pid = fork_child();
            if (m_leader.pid == 0)
            {
                lead(pty, report_write.fd, body);
            }
            m_pid = read_value<pid_t>(m_report.fd);
        }

        void terminate() const { ASSERT_EQ(kill(m_pid, SIGTERM), 0); }
        [[nodiscard]] int wait_status() const { return read_value<int>(m_report.fd); }

      private:
        template <typename Body> [[noreturn]] static void lead(const Pty &pty, int report, Body body)
        {
            alarm(30);
            if (setsid() < 0)
            {
                _exit(100);
            }
            const int tty = open(pty.path.c_str(), O_RDWR);
            if (tty < 0 || ioctl(tty, TIOCSCTTY, 0) != 0)
            {
                _exit(101);
            }
            const pid_t pid = fork();
            if (pid == 0)
            {
                alarm(10);
                if (std::signal(SIGTERM, SIG_DFL) == SIG_ERR)
                {
                    _exit(102);
                }
                try
                {
                    body();
                }
                catch (...)
                {
                    _exit(103);
                }
                _exit(104);
            }
            int status = 0;
            if (pid < 0 || write(report, &pid, sizeof pid) != static_cast<ssize_t>(sizeof pid) ||
                waitpid(pid, &status, 0) != pid ||
                write(report, &status, sizeof status) != static_cast<ssize_t>(sizeof status))
            {
                _exit(105);
            }
            for (;;)
            {
                pause();
            }
        }

        ScopedFd m_report{ -1 };
        ScopedChild m_leader{ -1 };
        pid_t m_pid = -1;
    };
} // namespace

TEST(session, query_reports_every_capability_and_changes_nothing)
{
    Pty pty;
    const termios before = mode_of(pty.master.fd);
    Responder responder(pty.master.fd, full_reply());
    const terminal::Session session(pty.slave.fd, pty.slave.fd);
    const terminal::Capabilities &caps = session.capabilities();
    ASSERT_TRUE(caps.kitty_graphics);
    ASSERT_FALSE(caps.kitty_shared_memory);
    ASSERT_TRUE(caps.sixel);
    ASSERT_EQ(caps.sixel_registers, 256U);
    ASSERT_EQ(caps.sixel_max_width, 1000U);
    ASSERT_EQ(caps.sixel_max_height, 600U);
    ASSERT_TRUE(caps.synchronized_output);
    ASSERT_TRUE(caps.kitty_keyboard);
    ASSERT_TRUE(caps.pixel_mouse);
    ASSERT_EQ(caps.cell.width, 10U);
    ASSERT_EQ(caps.cell.height, 20U);

    // A terminal prints requests it does not know (Terminal.app shows the kitty APC payloads), so
    // the query runs on the alternate screen; it returns to the normal screen, where load errors
    // print, after the last reply.
    const std::string query = responder.output().substr(0, after_query(responder));
    ASSERT_EQ(query.find("\033[?1049h"), static_cast<size_t>(0));
    ASSERT_TRUE(query.rfind("\033[?1049l") > query.find("\033[5n"));
    ASSERT_TRUE(query.find("\033[?2026$p") != NOT_FOUND);
    ASSERT_TRUE(query.find("\033[?1016$p") != NOT_FOUND);
    const size_t flags = query.find("\033[?u");
    const size_t da1 = query.find("\033[c");
    ASSERT_TRUE(flags != NOT_FOUND && da1 != NOT_FOUND && flags < da1);
    ASSERT_TRUE(termios_equal(before, mode_of(pty.master.fd)));
    // This terminal never opened the object of the shared-memory question, so nobody else removes it.
    ASSERT_TRUE(query.find("\033_Gi=32,") != NOT_FOUND);
    const std::string probe = "/rasterminal-" + std::to_string(getpid()) + "-q";
    ASSERT_EQ(shm_open(probe.c_str(), O_RDONLY, 0), -1);
    ASSERT_EQ(errno, ENOENT);

    const terminal::Size size = session.size();
    ASSERT_EQ(size.cols, 80U);
    ASSERT_EQ(size.rows, 24U);
    ASSERT_EQ(size.cell.width, 10U);
    ASSERT_EQ(size.cell.height, 20U);
}

TEST(session, kitty_keyboard_needs_the_flags_reply_before_da1)
{
    for (const bool flags_first : { true, false })
    {
        Pty pty;
        const std::string reply = flags_first ? std::string("\033[?1u") + DA1_WITHOUT_SIXEL + DSR_OK
                                              : std::string(DA1_WITHOUT_SIXEL) + "\033[?1u" + DSR_OK;
        Responder responder(pty.master.fd, reply);
        const terminal::Session session(pty.slave.fd, pty.slave.fd);
        ASSERT_EQ(session.capabilities().kitty_keyboard, flags_first);
    }
}

TEST(session, pixel_mouse_needs_a_set_or_reset_mode_report)
{
    // DECRPM: 0 is unknown, 1 set, 2 reset, 3 permanently set and 4 permanently reset.
    for (const int value : { 0, 1, 2, 3, 4 })
    {
        Pty pty;
        Responder responder(pty.master.fd, plain_reply("\033[?1016;" + std::to_string(value) + "$y"));
        const terminal::Session session(pty.slave.fd, pty.slave.fd);
        ASSERT_EQ(session.capabilities().pixel_mouse, value == 1 || value == 2);
        ASSERT_FALSE(session.capabilities().synchronized_output);
    }
}

TEST(session, query_without_a_reply_gives_up_after_the_timeout)
{
    Pty pty;
    const termios before = mode_of(pty.master.fd);
    Responder responder(pty.master.fd, "", false);
    const auto start = std::chrono::steady_clock::now();
    const terminal::Session session(pty.slave.fd, pty.slave.fd);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ASSERT_TRUE(elapsed >= std::chrono::milliseconds(900));
    ASSERT_TRUE(elapsed < std::chrono::seconds(5));
    const terminal::Capabilities &caps = session.capabilities();
    ASSERT_FALSE(
        caps.kitty_graphics || caps.sixel || caps.synchronized_output || caps.kitty_keyboard || caps.pixel_mouse
    );
    ASSERT_EQ(caps.cell.width, 0U);
    ASSERT_TRUE(termios_equal(before, mode_of(pty.master.fd)));
    // Without a cell reply the window's pixel size divides into cells.
    ASSERT_EQ(session.size().cell.width, 10U);
    ASSERT_EQ(session.size().cell.height, 20U);
}

// The window's pixels can include padding, so a reply beats them until they change, as a font
// zoom changes them; a reply that comes after the change wins again.
TEST(session, a_cell_size_reply_holds_until_the_window_pixels_per_cell_change)
{
    Pty pty;
    set_window(pty.slave.fd, 80, 24, 11, 21);
    Responder responder(pty.master.fd, full_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    expect_cell(session, 10, 20);
    // A new grid at the same pixels per cell keeps the reply.
    set_window(pty.slave.fd, 70, 20, 11, 21);
    expect_cell(session, 10, 20);
    ASSERT_EQ(session.size().cols, 70U);
    ASSERT_EQ(session.size().pixel_width, 770U);
    ASSERT_EQ(session.size().pixel_height, 420U);

    set_window(pty.slave.fd, 60, 18, 13, 25);
    expect_cell(session, 13, 25);
    session.set_cell_size({ 12, 24 });
    expect_cell(session, 12, 24);
    set_window(pty.slave.fd, 50, 15, 13, 25);
    expect_cell(session, 12, 24);
}

// iTerm2 3.7.10 on a Retina display answers in points, half its window's device pixels, which
// its images are drawn in; padding never shrinks a reply that far.
TEST(session, a_cell_size_reply_in_points_gives_way_to_the_window_pixels)
{
    Pty pty;
    set_window(pty.slave.fd, 80, 24, 20, 40);
    Responder responder(pty.master.fd, full_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    expect_cell(session, 20, 40);
    // Padding: a reply a little under the window's cell still holds.
    session.set_cell_size({ 19, 38 });
    expect_cell(session, 19, 38);
}

// foot 1.16 answers without its scale factor, here 1.3, too close to the window's cell to stand out.
TEST(session, a_terminal_known_to_answer_wrong_uses_the_window_pixels)
{
    for (const bool wrong : { true, false })
    {
        Pty pty;
        set_window(pty.slave.fd, 80, 24, 13, 26);
        Responder responder(
            pty.master.fd, std::string(wrong ? "\033P>|foot(1.16.2)\033\\" : "\033P>|foot(1.17.0)\033\\") + full_reply()
        );
        const terminal::Session session(pty.slave.fd, pty.slave.fd);
        expect_cell(session, wrong ? 13 : 10, wrong ? 26 : 20);
    }
}

// Without window pixels nothing contradicts the last reply.
TEST(session, without_window_pixels_the_last_reply_stays)
{
    Pty pty;
    set_window(pty.slave.fd, 80, 24, 0, 0);
    Responder responder(pty.master.fd, full_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    expect_cell(session, 10, 20);
    set_window(pty.slave.fd, 60, 18, 0, 0);
    expect_cell(session, 10, 20);
    ASSERT_EQ(session.size().pixel_width, 0U);
    session.set_cell_size({ 12, 24 });
    expect_cell(session, 12, 24);
}

TEST(session, request_cell_size_sends_the_startup_request)
{
    Pty pty;
    Responder responder(pty.master.fd, plain_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    expect_cell(session, 10, 20);
    size_t from = responder.output().size();
    session.enter(false);
    until_marker(session, responder, from, "entered");
    from = responder.output().size();
    ASSERT_EQ(session.request_cell_size(), terminal::WriteResult::Written);
    ASSERT_TRUE(until_marker(session, responder, from, "asked") == "\033[16t");
    session.set_cell_size({ 12, 24 });
    expect_cell(session, 12, 24);
}

// The Ctrl+C that ends the viewer stays set while it exits, and must not cancel the image removal
// leave sends ahead of the undo bytes.
TEST(session, leave_sends_its_bytes_under_a_pending_interrupt)
{
    Pty pty;
    Responder responder(pty.master.fd, full_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    size_t from = after_query(responder);
    session.enter(true);
    until_marker(session, responder, from, "entered");
    from = responder.output().size();
    constexpr std::string_view remove = "\033_Ga=d\033\\";
    platform::detail::interrupt_flag = 1;
    session.leave(remove);
    platform::detail::interrupt_flag = 0;
    const std::string out = responder.wait_for_text("\033[?1049l", from);
    const size_t removed = out.find(remove, from);
    ASSERT_TRUE(removed != NOT_FOUND && removed < out.find("\033[?1049l", from));
}

TEST(session, leave_undoes_every_escape_of_enter_in_reverse_order)
{
    Pty pty;
    const termios before = mode_of(pty.master.fd);
    Responder responder(pty.master.fd, full_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    session.leave();
    size_t from = after_query(responder);
    ASSERT_TRUE(until_marker(session, responder, from, "nothing").empty());

    from = responder.output().size();
    session.enter(true);
    session.enter(true);
    const std::string entered = until_marker(session, responder, from, "entered");
    ASSERT_FALSE(termios_equal(before, mode_of(pty.master.fd)));

    from = responder.output().size();
    session.leave();
    session.leave();
    const std::string left = until_marker(session, responder, from, "left");
    ASSERT_TRUE(termios_equal(before, mode_of(pty.master.fd)));

    std::vector<std::string> applied = escapes(entered);
    std::vector<std::string> undone = escapes(left);
    // The status query whose reply shows that no key release is still on its way.
    ASSERT_EQ(undone.back(), "\033[5n");
    undone.pop_back();
    ASSERT_EQ(index_of(applied, "\033[?1049h"), static_cast<size_t>(0));
    // Kitty keyboard flags live on the alternate screen's own stack.
    ASSERT_TRUE(index_of(applied, "\033[>31u") > index_of(applied, "\033[?1049h"));
    // The flags query after the push changes nothing to undo.
    ASSERT_EQ(index_of(applied, "\033[?u"), index_of(applied, "\033[>31u") + 1);
    applied.erase(applied.begin() + static_cast<std::ptrdiff_t>(index_of(applied, "\033[?u")));
    ASSERT_TRUE(index_of(applied, "\033[?1004h") != NOT_FOUND);
    ASSERT_TRUE(index_of(undone, "\033[<u") < index_of(undone, "\033[?1049l"));
    ASSERT_TRUE(index_of(applied, "\033[?1016h") != NOT_FOUND);

    // No frame was cut short, so no reset comes before the undo escapes (kitty logs a lone ST as a
    // parse error).
    ASSERT_EQ(undone.size(), applied.size());
    for (size_t i = 0; i < applied.size(); i++)
    {
        const std::string undo = undo_of(applied[i]);
        ASSERT_FALSE(undo.empty());
        ASSERT_TRUE(undone[undone.size() - 1 - i] == undo);
    }
}

// GNU screen has no alternate screen by default, so the picture would stay above the shell.
TEST(session, leave_clears_the_picture_only_inside_a_multiplexer)
{
    for (const bool inside : { true, false })
    {
        Pty pty;
        Responder responder(pty.master.fd, plain_reply(inside ? "\033P>|tmux 3.4\033\\" : ""));
        terminal::Session session(pty.slave.fd, pty.slave.fd);
        ASSERT_EQ(session.capabilities().multiplexer == terminal::Multiplexer::TmuxOrScreen, inside);
        size_t from = after_query(responder);
        session.enter(false);
        until_marker(session, responder, from, "entered");
        from = responder.output().size();
        session.leave();
        const std::string left = until_marker(session, responder, from, "left");
        ASSERT_EQ(left.find("\033[H\033[2J\033[?1049l") != NOT_FOUND, inside);
        ASSERT_EQ(left.find("\033[2J") != NOT_FOUND, inside);
    }
}

TEST(session, mouse_modes_follow_the_request_and_the_reply)
{
    {
        Pty pty;
        Responder responder(pty.master.fd, full_reply());
        terminal::Session session(pty.slave.fd, pty.slave.fd);
        const size_t from = responder.output().size();
        session.enter(false);
        const std::string entered = until_marker(session, responder, from, "entered");
        for (const char *mode : { "\033[?1000h", "\033[?1002h", "\033[?1003h", "\033[?1006h", "\033[?1016h" })
        {
            ASSERT_TRUE(entered.find(mode) == NOT_FOUND);
        }
    }
    {
        Pty pty;
        Responder responder(pty.master.fd, plain_reply("\033[?1016;0$y"));
        terminal::Session session(pty.slave.fd, pty.slave.fd);
        const size_t from = responder.output().size();
        session.enter(true);
        const std::string entered = until_marker(session, responder, from, "entered");
        ASSERT_TRUE(entered.find("\033[?1002h") != NOT_FOUND);
        ASSERT_TRUE(entered.find("\033[?1006h") != NOT_FOUND);
        ASSERT_TRUE(entered.find("\033[?1016h") == NOT_FOUND);
        // No kitty keyboard reply, so no flags to push.
        ASSERT_TRUE(entered.find("\033[>") == NOT_FOUND);
    }
}

TEST(session, title_is_saved_once_set_twice_and_restored_on_leave)
{
    Pty pty;
    Responder responder(pty.master.fd, full_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    size_t from = after_query(responder);
    session.set_title("first");
    ASSERT_TRUE(until_marker(session, responder, from, "waiting").empty());

    from = responder.output().size();
    session.enter(false);
    // Control characters could end the OSC early and inject escapes.
    session.set_title("second\033]0;evil\a\xc2\x9c");
    const std::string entered = until_marker(session, responder, from, "entered");
    from = responder.output().size();
    session.leave();
    const std::string left = until_marker(session, responder, from, "left");

    ASSERT_EQ(count_of(entered, "\033[22;0t"), static_cast<size_t>(1));
    ASSERT_EQ(count_of(entered, "\033]2;"), static_cast<size_t>(2));
    const size_t second = entered.find("\033]2;second]0;evil\033\\");
    ASSERT_TRUE(second != NOT_FOUND);
    ASSERT_TRUE(entered.find("\033]2;first\033\\") < second);
    ASSERT_TRUE(entered.find('\a') == NOT_FOUND);
    ASSERT_TRUE(entered.find("\xc2\x9c") == NOT_FOUND);
    ASSERT_EQ(count_of(left, "\033[23;0t"), static_cast<size_t>(1));
    ASSERT_TRUE(left.find("\033[23;0t") < left.find("\033[?1049l"));
}

TEST(session, write_wraps_frames_in_synchronized_output_only_when_supported)
{
    for (const bool synchronized : { true, false })
    {
        Pty pty;
        Responder responder(pty.master.fd, plain_reply(synchronized ? "\033[?2026;2$y" : ""));
        terminal::Session session(pty.slave.fd, pty.slave.fd);
        ASSERT_EQ(session.capabilities().synchronized_output, synchronized);
        const size_t from = after_query(responder);
        ASSERT_EQ(session.write(""), terminal::WriteResult::Written);
        ASSERT_EQ(session.write("frame"), terminal::WriteResult::Written);
        const std::string expected = synchronized ? "\033[?2026hframe\033[?2026l" : "frame";
        const std::string out = responder.wait_for_size(from + expected.size());
        ASSERT_TRUE(out.substr(from) == expected);
    }
}

// mintty has no synchronized output and takes older marks of its own.
TEST(session, write_wraps_frames_in_the_marks_a_terminal_is_known_for)
{
    Pty pty;
    Responder responder(pty.master.fd, plain_reply("\033[>77;30701;0c"));
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    const size_t from = after_query(responder);
    ASSERT_EQ(session.write("frame"), terminal::WriteResult::Written);
    const std::string expected = "\033P=1;420s\033\\frame\033P=2s\033\\";
    const std::string out = responder.wait_for_size(from + expected.size());
    ASSERT_TRUE(out.substr(from) == expected);
}

TEST(session, write_delivers_every_byte_through_short_writes)
{
    Pty pty;
    Responder responder(pty.master.fd, plain_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    // Far beyond a PTY buffer, so the kernel takes it in many partial writes.
    std::string frame(size_t{ 4 } << 20U, '\0');
    for (size_t i = 0; i < frame.size(); i++)
    {
        frame[i] = static_cast<char>('a' + (i % 26));
    }
    const size_t from = after_query(responder);
    ASSERT_EQ(session.write(frame), terminal::WriteResult::Written);
    const std::string out = responder.wait_for_size(from + frame.size());
    ASSERT_TRUE(out.size() == from + frame.size());
    ASSERT_TRUE(out.compare(from, frame.size(), frame) == 0);
}

TEST(session, write_reports_a_hung_up_terminal_as_closed)
{
    Pty pty;
    Responder responder(pty.master.fd, plain_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    responder.stop();
    close(pty.master.fd);
    pty.master.fd = -1;
    ASSERT_EQ(session.write("frame"), terminal::WriteResult::Closed);
    ASSERT_EQ(session.write("frame"), terminal::WriteResult::Closed);
}

TEST(session, write_waits_out_a_ctrl_s_stop)
{
#ifdef __linux__
    Pty pty;
    Responder responder(pty.master.fd, plain_reply());
    terminal::Session session(pty.slave.fd, pty.slave.fd);
    const char stop = '\x13';
    ASSERT_EQ(write(pty.master.fd, &stop, 1), static_cast<ssize_t>(1));
    // A stopped Linux PTY reports no room for output.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    pollfd output = { pty.slave.fd, POLLOUT, 0 };
    while (poll(&output, 1, 0) != 0 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(poll(&output, 1, 0), 0);

    const size_t from = responder.output().size();
    std::atomic_int result{ -1 };
    std::thread writer([&session, &result] { result = static_cast<int>(session.write("frame")); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const int while_stopped = result.load();
    const std::string before_start = responder.output();
    const char start = '\x11';
    const bool restarted = write(pty.master.fd, &start, 1) == 1;
    writer.join();
    ASSERT_TRUE(restarted);
    ASSERT_EQ(while_stopped, -1);
    ASSERT_TRUE(before_start.find("frame", from) == NOT_FOUND);
    ASSERT_EQ(result.load(), static_cast<int>(terminal::WriteResult::Written));
    responder.wait_for_text("frame", from);
#else
    SKIP("macOS queues writes while Ctrl+S holds the output, so there is no refused write to wait out");
#endif
}

TEST(session, sigterm_restores_the_terminal_before_the_process_dies)
{
    Pty pty;
    const termios before = mode_of(pty.master.fd);
    int ready[2] = { -1, -1 };
    ASSERT_EQ(pipe(ready), 0);
    ScopedFd ready_read(ready[0]);
    ScopedFd ready_write(ready[1]);
    const TerminalChild child(
        pty,
        [&ready_write]
        {
            terminal::Session session;
            session.enter(true);
            send_signal(ready_write.fd, 'r');
            for (;;)
            {
                pause();
            }
        }
    );
    close(ready_write.fd);
    ready_write.fd = -1;
    Responder responder(pty.master.fd, full_reply());
    ASSERT_EQ(read_signal(ready_read.fd), 'r');
    const size_t entered = responder.wait_for_text("\033[?1002h").find("\033[?1002h");
    child.terminate();
    const int status = child.wait_status();
    ASSERT_TRUE(WIFSIGNALED(status));
    ASSERT_EQ(WTERMSIG(status), SIGTERM);
    const std::string out = responder.wait_for_text("\033[?1049l", entered);
    ASSERT_TRUE(out.find("\033[?1002l", entered) < out.find("\033[?1049l", entered));
    ASSERT_TRUE(termios_equal(before, mode_of(pty.master.fd)));
}

// The query waits for replies on the alternate screen, in raw mode; a terminal that never answers
// leaves time for a SIGTERM there.
TEST(session, sigterm_during_the_query_leaves_the_alternate_screen)
{
    Pty pty;
    const termios before = mode_of(pty.master.fd);
    // Query after query, since each gives up after a second and a loaded machine may signal later.
    const TerminalChild child(
        pty,
        []
        {
            for (;;)
            {
                const terminal::Session session;
            }
        }
    );
    Responder responder(pty.master.fd, full_reply(), false);
    const size_t asked = responder.wait_for_text("\033[5n").find("\033[5n");
    child.terminate();
    const int status = child.wait_status();
    ASSERT_TRUE(WIFSIGNALED(status));
    ASSERT_EQ(WTERMSIG(status), SIGTERM);
    responder.wait_for_text("\033[?1049l", asked);
    ASSERT_TRUE(termios_equal(before, mode_of(pty.master.fd)));
}

TEST(session, suspend_restores_the_terminal_while_stopped_and_enters_again)
{
    Pty pty;
    const termios before = mode_of(pty.master.fd);
    int ready[2] = { -1, -1 };
    ASSERT_EQ(pipe(ready), 0);
    ScopedFd ready_read(ready[0]);
    ScopedFd ready_write(ready[1]);
    const pid_t pid = fork_child();
    if (pid == 0)
    {
        alarm(10);
        // A process group of its own whose parent is in this session, so SIGTSTP stops it.
        if (setpgid(0, 0) != 0 || std::signal(SIGTSTP, SIG_DFL) == SIG_ERR)
        {
            _exit(100);
        }
        try
        {
            terminal::Session session(pty.slave.fd, pty.slave.fd);
            session.enter(true);
            send_signal(ready_write.fd, 'r');
            session.suspend({});
            send_signal(ready_write.fd, 'c');
            session.leave();
        }
        catch (...)
        {
            _exit(102);
        }
        _exit(0);
    }
    ScopedChild child(pid);
    close(ready_write.fd);
    ready_write.fd = -1;
    Responder responder(pty.master.fd, full_reply());
    ASSERT_EQ(read_signal(ready_read.fd), 'r');
    const int stopped = wait_status(child, WUNTRACED);
    ASSERT_TRUE(WIFSTOPPED(stopped));
    const size_t entered = after_query(responder);
    std::string out = responder.wait_for_text("\033[?1049l", entered);
    ASSERT_TRUE(out.find("\033[<u", entered) < out.find("\033[?1049l", entered));
    ASSERT_TRUE(termios_equal(before, mode_of(pty.master.fd)));

    const size_t resumed = out.find("\033[?1049l", entered) + 1;
    ASSERT_EQ(continue_stopped(pid), 0);
    ASSERT_EQ(read_signal(ready_read.fd), 'c');
    const int status = wait_status(child, 0);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
    out = responder.wait_for_text("\033[?1049l", resumed);
    const size_t again = out.find("\033[?1049h", resumed);
    ASSERT_TRUE(again != NOT_FOUND);
    ASSERT_TRUE(out.find("\033[>31u", resumed) > again);
    ASSERT_TRUE(termios_equal(before, mode_of(pty.master.fd)));
}
#endif
