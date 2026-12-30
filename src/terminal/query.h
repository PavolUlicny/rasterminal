#pragma once

#include "src/platform/terminal_io.h"
#include "src/terminal/replies.h"

#include <chrono>
#include <functional>

namespace terminal
{
    inline constexpr char QUERY_CELL_SIZE[] = "\033[16t";
    inline constexpr char QUERY_SIXEL_GEOMETRY[] = "\033[?2;1;0S";
    // A terminal with the kitty keyboard protocol answers it before DA1.
    inline constexpr char QUERY_KITTY_KEYBOARD[] = "\033[?u";

    // tmux 3.6 and later pass it on to the terminal and hold their answers to later questions back
    // until the color has come. Only so do those tell when the terminal is through.
    inline constexpr char QUERY_COLOR[] = "\033]4;255;?\033\\";

    // ST ends a kitty APC split by cancellation, then the query leaves the alternate screen.
    // QUERY_LEAVE is the same for a query that was written whole.
    inline constexpr char QUERY_UNDO[] = "\033\\\033[?1049l";
    inline constexpr char QUERY_LEAVE[] = "\033[?1049l";

    struct QueryResult
    {
        QueryReplies replies;
        // Once a query stops for a control request, SIGCONT cannot make it complete.
        bool interrupted = false;
        // The terminal took only a part of the query, or none.
        bool failed = false;
        // Until the first end marker, zero when none came.
        std::chrono::steady_clock::duration first_marker{};
    };

    // Reads up to `capacity` bytes and waits at most `timeout_ms` for the first; 0 for none yet and
    // negative when there will be none.
    using ReadInput = std::function<int(char *out, int capacity, int timeout_ms)>;

    // Reads until both end markers have come, a second has passed or a control request arrives.
    // Once a terminal has answered one marker, the other gets as long again, 100 ms at least.
    void read_replies(const ReadInput &read, QueryResult &out);

    // The session's startup query on its own descriptors; the caller holds the terminal in query
    // mode around it and then sends QUERY_UNDO, or QUERY_LEAVE when the query was written whole.
    // It runs on the alternate screen, which leaving discards: a terminal without kitty graphics
    // (Terminal.app) prints the APC payloads and the DECRQM finals as text. Replies can still come
    // after it returns; the input parser drops them.
    [[nodiscard]] QueryResult query_terminal(int in_fd, int out_fd, platform::Multiplexer environment);
} // namespace terminal
