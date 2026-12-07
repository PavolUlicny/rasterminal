#pragma once

#include "src/platform/console.h"
#include "src/platform/control.h"
#include "src/platform/shared_memory.h"
#include "src/platform/terminal_io.h"
#include "src/terminal/graphics.h"
#include "src/terminal/input.h"
#include "src/terminal/kitty_query.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

namespace platform
{
    namespace detail
    {
        // Query replies are small; leave headroom for incidental input.
        constexpr int GRAPHICS_REPLY_BUF = 512;
        inline constexpr char QUERY_CELL_SIZE[] = "\033[16t";
        inline constexpr char QUERY_SIXEL_GEOMETRY[] = "\033[?2;1;0S";
        inline constexpr char QUERY_SIXEL_REGISTERS[] = "\033[?1;1;0S";
        constexpr int GRAPHICS_QUERY_TIMEOUT_MS = 1000;

        // Bounded query read: positive bytes, zero to retry, negative to stop.
#ifdef _WIN32
        using ReadConsoleInputFn = BOOL(WINAPI *)(HANDLE, PINPUT_RECORD, DWORD, LPDWORD);

        inline int finish_query_read(HANDLE input, int byte_count, ReadConsoleInputFn read_input)
        {
            if (byte_count != 0)
            {
                return byte_count;
            }
            if (interrupt_requested())
            {
                return -1;
            }
            // Discard non-byte console records that would keep the handle signaled.
            INPUT_RECORD record;
            DWORD read = 0;
            return read_input(input, &record, 1, &read) != 0 && read != 0 ? 0 : -1;
        }

        inline int read_query_bytes(char *out, int cap, int timeout_ms)
        {
            HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
            // Slice Windows waits so another thread's Ctrl+C flag is noticed promptly.
            constexpr DWORD SLICE_MS = 50;
            const auto want = static_cast<DWORD>(timeout_ms);
            const DWORD rc = WaitForSingleObject(hin, std::min(want, SLICE_MS));
            if (rc == WAIT_TIMEOUT)
            {
                return 0;
            }
            if (rc != WAIT_OBJECT_0)
            {
                return -1;
            }
            int n = 0;
            while (n < cap && _kbhit())
            {
                if (!read_console_byte(out[n]))
                {
                    break;
                }
                n++;
            }
            return finish_query_read(hin, n, ReadConsoleInputW);
        }

        // Console input belongs to the process, so a session's descriptor selects nothing.
        inline int read_query_fd(int, char *out, int cap, int timeout_ms)
        {
            return read_query_bytes(out, cap, timeout_ms);
        }
#else
        inline int read_query_fd(int fd, char *out, int cap, int timeout_ms)
        {
            struct pollfd pfd = { fd, POLLIN, 0 };
            const int pr = poll(&pfd, 1, std::min(timeout_ms, 50));
            if (pr < 0 && errno == EINTR)
            {
                // The query loop records control requests before retrying. A
                // canceled suspension can instead continue this same query.
                return 0;
            }
            if (pr < 0)
            {
                return -1;
            }
            if (pr == 0)
            {
                return 0; // the caller's deadline check turns this into the timeout
            }
            const auto got = read(fd, out, static_cast<size_t>(cap));
            if (got < 0 && (errno == EINTR || errno == EAGAIN))
            {
                return 0;
            }
            return (got <= 0) ? -1 : static_cast<int>(got);
        }

        inline int read_query_bytes(char *out, int cap, int timeout_ms)
        {
            return read_query_fd(STDIN_FILENO, out, cap, timeout_ms);
        }
#endif
        using ReadQueryBytesFn = int (*)(char *, int, int);

        // Probes kitty shm end-to-end with one pixel; real-frame capacity can still fall back.
        // A filled probe stays for the terminal; failed probes are reclaimed here.
        inline bool open_shm_probe(char *name, size_t size)
        {
            std::snprintf(name, size, "/rasterminal-%lu-q", process_id());
            // Windows stubs make both probes false in cppcheck's multi-config scan.
            ShmFrame probe = shm_frame_open(name, 3);
            // cppcheck-suppress knownConditionTrueFalse
            if (!probe.valid())
            {
                return false;
            }
            const unsigned char white[3] = { 0xFF, 0xFF, 0xFF };
            const bool filled = shm_frame_append(probe, white, sizeof white);
            shm_frame_close(probe);
            // cppcheck-suppress knownConditionTrueFalse
            if (!filled)
            {
                shm_frame_remove(name);
            }
            return filled;
        }

        // Reads replies until the DSR sentinel, the timeout or a control request, then drains the
        // bounded startup backlog so partial replies cannot enter input parsing. `scan` sees each
        // batch before parse_graphics_replies consumes it.
        template <typename Read, typename Scan> void collect_query_replies(Read read_bytes, TermGraphics &tg, Scan scan)
        {
            char buf[GRAPHICS_REPLY_BUF];
            int len = 0;
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(GRAPHICS_QUERY_TIMEOUT_MS);
            for (;;)
            {
                // Check before each wait because Ctrl+C does not interrupt Windows waits.
                if (control_requested())
                {
                    tg.interrupted = true;
                    break;
                }
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline)
                {
                    break;
                }
                // Round up to avoid spinning during the deadline's final fraction of a millisecond.
                const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - now).count();
                const int got = read_bytes(buf + len, GRAPHICS_REPLY_BUF - len, static_cast<int>(remaining));
                if (got < 0)
                {
                    break;
                }
                if (got == 0)
                {
                    continue;
                }
                len += got;
                scan(buf, len);
                const ReplyScan r = parse_graphics_replies(buf, len, tg);
                if (r.done)
                {
                    break;
                }
                if (r.consumed > 0)
                {
                    len -= r.consumed;
                    std::memmove(buf, buf + r.consumed, static_cast<size_t>(len));
                }
                if (len >= GRAPHICS_REPLY_BUF)
                {
                    break;
                }
            }

            for (int i = 0; i < 64; i++)
            {
                char junk[256];
                // Zero is retryable; any negative result stops the drain.
                if (read_bytes(junk, sizeof junk, 0) < 0)
                {
                    break;
                }
            }
        }
    } // namespace detail

    // Bail paths reset partial escapes and leave the alternate screen.
    inline bool exit_alt_screen(bool (*write_cleanup)(const char *) = write_terminal_cleanup)
    {
        const bool output_restarted = restart_terminal_output_for_cleanup();
        const bool released = write_cleanup("\033\\\033[?1049l");
        // cppcheck-suppress knownConditionTrueFalse
        return output_restarted && released;
    }

    // DSR ends the reply batch; the session enters the alternate screen afterwards.
    inline TermGraphics query_term_graphics(
        detail::ReadQueryBytesFn read_bytes = detail::read_query_bytes,
        detail::WriteTerminalFn write_bytes = detail::write_terminal_bytes
    )
    {
        TermGraphics tg;
        // cppcheck-suppress knownConditionTrueFalse
        if (!enable_vt_input())
        {
            tg.failed = true;
            return tg;
        }
        char shm_name[64];
        const bool shm_probe = detail::open_shm_probe(shm_name, sizeof shm_name);

        // Keep query escapes out of scrollback.
        std::string query = "\033[?1049h";
        query += kitty::QUERY;
        // cppcheck-suppress knownConditionTrueFalse
        if (shm_probe)
        {
            kitty::append_query_shm(query, shm_name);
        }
        query += detail::QUERY_CELL_SIZE;
        query += "\033[c";
        query += detail::QUERY_SIXEL_GEOMETRY;
        query += detail::QUERY_SIXEL_REGISTERS;
        query += "\033[5n";
        bool canceled = false;
        const bool flushed = std::fflush(stdout) == 0;
        if (!flushed || !write_terminal(query.data(), query.size(), true, write_bytes, &canceled))
        {
            // End any protocol string split by cancellation.
            write_terminal_cleanup("\033\\");
            // cppcheck-suppress knownConditionTrueFalse
            if (shm_probe)
            {
                shm_frame_remove(shm_name);
            }
            tg.interrupted = canceled || (!flushed && control_requested());
            tg.failed = !tg.interrupted;
            return tg;
        }

        detail::collect_query_replies(read_bytes, tg, [](const char *, int) {});

        // cppcheck-suppress knownConditionTrueFalse
        if (shm_probe)
        {
            shm_frame_remove(shm_name);
        }
        // A t=s OK without the base query's OK names no usable backend.
        tg.kitty_shm = tg.kitty_shm && tg.kitty;
        return tg;
    }

    // Request cell pixels asynchronously; parse_input emits the eventual reply.
    inline void request_cell_size()
    {
        write_terminal(detail::QUERY_CELL_SIZE, std::strlen(detail::QUERY_CELL_SIZE), true);
    }

    // Refresh the window-dependent sixel geometry limit asynchronously.
    inline void request_sixel_geometry()
    {
        write_terminal(detail::QUERY_SIXEL_GEOMETRY, std::strlen(detail::QUERY_SIXEL_GEOMETRY), true);
    }

    // What the session's startup query found beyond TermGraphics.
    struct SessionReplies
    {
        TermGraphics graphics;
        bool synchronized_output = false;
        bool kitty_keyboard = false;
        bool pixel_mouse = false;
    };

    namespace detail
    {
        // DECRQM for synchronized output and SGR pixel mouse reports.
        inline constexpr char QUERY_SYNCHRONIZED_OUTPUT[] = "\033[?2026$p";
        inline constexpr char QUERY_PIXEL_MOUSE[] = "\033[?1016$p";
        // Sent before DA1: a terminal with the kitty keyboard protocol answers it first.
        inline constexpr char QUERY_KITTY_KEYBOARD[] = "\033[?u";

        // A DECRPM body between "CSI ?" and the final y: "<mode>;<value>$".
        inline bool parse_mode_report(const char *buf, int from, int to, int &mode, int &value)
        {
            int *field = &mode;
            mode = 0;
            value = 0;
            bool digits = false;
            for (int k = from; k < to - 1; k++)
            {
                const char c = buf[k];
                if (c == ';' && field == &mode && digits)
                {
                    field = &value;
                    digits = false;
                }
                else if (c >= '0' && c <= '9' && *field <= terminal_input::detail::MAX_CSI_PARAM_VALUE)
                {
                    *field = (*field * 10) + (c - '0');
                    digits = true;
                }
                else
                {
                    return false;
                }
            }
            return field == &value && digits && to - 1 >= from && buf[to - 1] == '$';
        }

        inline bool all_digits(const char *buf, int from, int to)
        {
            if (from >= to)
            {
                return false;
            }
            for (int k = from; k < to; k++)
            {
                if (buf[k] < '0' || buf[k] > '9')
                {
                    return false;
                }
            }
            return true;
        }

        // Reads the DECRPM and kitty keyboard replies that parse_graphics_replies skips, with the
        // same grammar, and stops at the same incomplete sequence. A later batch can show a reply
        // again; every result is idempotent, and the kitty flags count only before DA1.
        inline void scan_session_replies(const char *buf, int len, SessionReplies &out, bool &da1_seen)
        {
            int i = 0;
            while (i < len)
            {
                if (buf[i] != '\033')
                {
                    i++;
                    continue;
                }
                if (i + 1 >= len)
                {
                    return;
                }
                const char c1 = buf[i + 1];
                if (terminal_input::detail::is_string_introducer(c1))
                {
                    // BEL ends OSC, ST ends every string, and any other ESC starts the next sequence.
                    int next = -1;
                    for (int j = i + 2; j < len && next < 0; j++)
                    {
                        if (c1 == ']' && buf[j] == '\a')
                        {
                            next = j + 1;
                        }
                        else if (buf[j] == '\033')
                        {
                            if (j + 1 >= len)
                            {
                                return;
                            }
                            next = buf[j + 1] == '\\' ? j + 2 : j;
                        }
                    }
                    if (next < 0)
                    {
                        return;
                    }
                    i = next;
                    continue;
                }
                if (c1 != '[')
                {
                    i += (c1 == '\033') ? 1 : 2;
                    continue;
                }
                const terminal_input::detail::Scan scan = terminal_input::detail::scan_to_csi_final(buf, len, i + 2);
                if (scan.kind == terminal_input::detail::Scan::Kind::Incomplete)
                {
                    return;
                }
                if (scan.kind == terminal_input::detail::Scan::Kind::Boundary)
                {
                    i = scan.index;
                    continue;
                }
                const int fin = scan.index;
                if (buf[i + 2] == '?')
                {
                    int mode = 0;
                    int value = 0;
                    if (buf[fin] == 'c')
                    {
                        da1_seen = true;
                    }
                    else if (buf[fin] == 'u' && !da1_seen && all_digits(buf, i + 3, fin))
                    {
                        out.kitty_keyboard = true;
                    }
                    else if (buf[fin] == 'y' && parse_mode_report(buf, i + 3, fin, mode, value))
                    {
                        // 1 is set and 2 is reset; 0 (unknown) and 3 or 4 (permanent) are not usable.
                        const bool supported = value == 1 || value == 2;
                        if (mode == 2026)
                        {
                            out.synchronized_output = supported;
                        }
                        else if (mode == 1016)
                        {
                            out.pixel_mouse = supported;
                        }
                    }
                }
                i = fin + 1;
            }
        }
    } // namespace detail

    // The session's startup query on its own descriptors. It stays on the normal screen, since
    // nothing it sends is visible; the caller holds the terminal in query mode around it.
    inline SessionReplies query_session_terminal(int in_fd, int out_fd)
    {
        SessionReplies replies;
        char shm_name[64];
        const bool shm_probe = detail::open_shm_probe(shm_name, sizeof shm_name);

        std::string query = kitty::QUERY;
        // cppcheck-suppress knownConditionTrueFalse
        if (shm_probe)
        {
            kitty::append_query_shm(query, shm_name);
        }
        query += detail::QUERY_CELL_SIZE;
        query += detail::QUERY_SYNCHRONIZED_OUTPUT;
        query += detail::QUERY_PIXEL_MOUSE;
        query += detail::QUERY_KITTY_KEYBOARD;
        query += "\033[c";
        query += detail::QUERY_SIXEL_GEOMETRY;
        query += detail::QUERY_SIXEL_REGISTERS;
        query += "\033[5n";
        OutputSpan span = { query.data(), query.size() };
        const OutputStatus status = write_terminal_spans(out_fd, &span, 1, true);
        if (status != OutputStatus::Written)
        {
            // End any protocol string split by cancellation.
            OutputSpan end = { "\033\\", 2 };
            write_terminal_cleanup(out_fd, &end, 1, 50);
            // cppcheck-suppress knownConditionTrueFalse
            if (shm_probe)
            {
                shm_frame_remove(shm_name);
            }
            replies.graphics.interrupted = status == OutputStatus::Canceled;
            replies.graphics.failed = !replies.graphics.interrupted;
            return replies;
        }

        bool da1_seen = false;
        detail::collect_query_replies(
            [in_fd](char *out, int cap, int timeout_ms) { return detail::read_query_fd(in_fd, out, cap, timeout_ms); },
            replies.graphics, [&replies, &da1_seen](const char *buf, int len)
            { detail::scan_session_replies(buf, len, replies, da1_seen); }
        );
        // cppcheck-suppress knownConditionTrueFalse
        if (shm_probe)
        {
            shm_frame_remove(shm_name);
        }
        replies.graphics.kitty_shm = replies.graphics.kitty_shm && replies.graphics.kitty;
        return replies;
    }

} // namespace platform
