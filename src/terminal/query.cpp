#include "src/terminal/query.h"

#include "src/platform/control.h"
#include "src/platform/shared_memory.h"
#include "src/platform/terminal_io.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/kitty_query.h"
#include "src/terminal/replies.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <utility>

namespace terminal
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        // Every reply of the longest answer recorded takes about 400 bytes; the rest is for keys
        // typed meanwhile.
        constexpr size_t REPLY_CAPACITY = 2048;
        constexpr std::chrono::milliseconds TIMEOUT{ 1000 };
        // How long the second end marker may stay behind the first, at least.
        constexpr std::chrono::milliseconds MARKER_GAP{ 100 };

        constexpr char QUERY_VERSION[] = "\033[>q";
        constexpr char QUERY_DEVICE_TYPE[] = "\033[>c";
        // DECRQM for synchronized output and SGR pixel mouse reports.
        constexpr char QUERY_MODES[] = "\033[?2026$p\033[?1016$p";
        constexpr char QUERY_SIXEL_REGISTERS[] = "\033[?1;1;0S";
        // A status request and DA1. The Windows 10 console never answers the first.
        constexpr char END_MARKERS[] = "\033[5n\033[c";

        // An object with one pixel for the kitty question about shared memory. The terminal
        // removes it once it has read it; one that it never read goes here.
        class SharedMemoryProbe
        {
          public:
            SharedMemoryProbe()
            {
                std::snprintf(m_name, sizeof m_name, "/rasterminal-%lu-q", platform::process_id());
                platform::ShmFrame probe = platform::shm_frame_open(m_name, 3);
                // The Windows stub never opens, which cppcheck's scan of every configuration reads
                // as a constant condition.
                // cppcheck-suppress knownConditionTrueFalse
                if (!probe.valid())
                {
                    return;
                }
                const unsigned char white[3] = { 0xFF, 0xFF, 0xFF };
                m_filled = platform::shm_frame_append(probe, white, sizeof white);
                platform::shm_frame_close(probe);
                m_created = true;
            }
            ~SharedMemoryProbe()
            {
                if (m_created)
                {
                    platform::shm_frame_remove(m_name);
                }
            }

            SharedMemoryProbe(const SharedMemoryProbe &) = delete;
            SharedMemoryProbe &operator=(const SharedMemoryProbe &) = delete;
            SharedMemoryProbe(SharedMemoryProbe &&) = delete;
            SharedMemoryProbe &operator=(SharedMemoryProbe &&) = delete;

            void append_query(std::string &out) const
            {
                if (m_filled)
                {
                    kitty::append_query_shm(out, m_name);
                }
            }

          private:
            char m_name[64] = {};
            bool m_created = false;
            bool m_filled = false;
        };

        // False when the terminal did not take all of it.
        bool send(int fd, const std::string &query, QueryResult &out)
        {
            platform::OutputSpan span = { query.data(), query.size() };
            const platform::OutputStatus status = platform::write_terminal_spans(fd, &span, 1, true);
            out.interrupted = status == platform::OutputStatus::Canceled;
            out.failed = status != platform::OutputStatus::Written && !out.interrupted;
            return status == platform::OutputStatus::Written;
        }
    } // namespace

    void read_replies(const ReadInput &read, QueryResult &out)
    {
        std::array<char, REPLY_CAPACITY> buffer{};
        size_t used = 0;
        const Clock::time_point start = Clock::now();
        Clock::time_point deadline = start + TIMEOUT;
        bool marked = false;
        while (!out.replies.complete() && used < buffer.size())
        {
            // Checked before each wait because Ctrl+C does not interrupt Windows waits.
            if (platform::control_requested())
            {
                out.interrupted = true;
                break;
            }
            const Clock::time_point now = Clock::now();
            if (now >= deadline)
            {
                break;
            }
            // Rounded up to avoid spinning during the deadline's final fraction of a millisecond.
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - now).count();
            const int got = read(buffer.data() + used, static_cast<int>(buffer.size() - used), static_cast<int>(left));
            if (got < 0)
            {
                break;
            }
            used += static_cast<size_t>(got);
            const auto taken = static_cast<size_t>(parse_replies(buffer.data(), static_cast<int>(used), out.replies));
            used -= taken;
            std::memmove(buffer.data(), buffer.data() + taken, used);
            if (!marked && (out.replies.status || out.replies.attributes))
            {
                marked = true;
                const Clock::time_point arrived = Clock::now();
                out.first_marker = arrived - start;
                deadline = std::min(deadline, arrived + std::max<Clock::duration>(MARKER_GAP, arrived - start));
            }
        }
        // Bytes that are already here must not enter input parsing in the middle of a sequence.
        std::array<char, 256> rest{};
        for (int i = 0; i < 64; i++)
        {
            if (read(rest.data(), static_cast<int>(rest.size()), 0) < 0)
            {
                break;
            }
        }
    }

    QueryResult query_terminal(int in_fd, int out_fd, platform::Multiplexer environment)
    {
        const ReadInput read = [in_fd](char *out, int capacity, int timeout_ms)
        { return platform::read_input_slice(in_fd, out, capacity, timeout_ms); };
        QueryResult result;
        std::string query = "\033[?1049h";
        // tmux takes a kitty question as the pane title and GNU screen prints it, so neither gets
        // one. When the environment leaves open whether one is there, its name is asked first.
        if (environment == platform::Multiplexer::Maybe)
        {
            query += QUERY_VERSION;
            query += END_MARKERS;
            QueryResult name;
            if (!send(out_fd, query, name))
            {
                return name;
            }
            read_replies(read, name);
            if (name.interrupted)
            {
                return name;
            }
            result.replies.version = std::move(name.replies.version);
            query.clear();
        }
        const bool asks_kitty = multiplexer_of(result.replies.version, environment) != Multiplexer::TmuxOrScreen;
        std::optional<SharedMemoryProbe> probe;
        if (asks_kitty)
        {
            probe.emplace();
        }
        query += QUERY_VERSION;
        query += QUERY_DEVICE_TYPE;
        if (probe)
        {
            probe->append_query(query);
            query += kitty::PNG_QUERIES;
        }
        else
        {
            query += QUERY_COLOR;
        }
        query += QUERY_CELL_SIZE;
        query += QUERY_SIXEL_GEOMETRY;
        query += QUERY_SIXEL_REGISTERS;
        query += QUERY_MODES;
        query += QUERY_KITTY_KEYBOARD;
        query += END_MARKERS;
        if (send(out_fd, query, result))
        {
            read_replies(read, result);
        }
        return result;
    }
} // namespace terminal
