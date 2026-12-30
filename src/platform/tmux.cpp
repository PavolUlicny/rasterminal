#include "src/platform/tmux.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace platform
{
    namespace
    {
        constexpr std::string_view CLIENT = "client ";
    }

    TmuxViewers parse_tmux_viewers(std::string_view output)
    {
        TmuxViewers viewers;
        while (!output.empty())
        {
            const size_t end = output.find('\n');
            std::string_view line = output.substr(0, end);
            output.remove_prefix(end == std::string_view::npos ? output.size() : end + 1);
            if (line.starts_with(CLIENT))
            {
                line.remove_prefix(CLIENT.size());
                const size_t bar = line.rfind('|');
                if (bar != std::string_view::npos)
                {
                    viewers.clients.push_back({ .version = std::string(line.substr(0, bar)),
                                                .term = std::string(line.substr(bar + 1)) });
                }
            }
            // A client without the variable leaves `-SSH_CONNECTION`.
            else if (line.starts_with("SSH_CONNECTION="))
            {
                viewers.over_ssh = true;
            }
        }
        return viewers;
    }

    TmuxViewers tmux_viewers()
    {
#ifdef _WIN32
        return {};
#else
        const char *socket = std::getenv("TMUX"); // NOLINT(concurrency-mt-unsafe)
        if (socket == nullptr || *socket == '\0')
        {
            return {};
        }
        // tmux copies SSH_CONNECTION from each client that attaches into the session.
        constexpr char COMMAND[] =
            "tmux list-clients -t \"$TMUX_PANE\" -F 'client #{client_termtype}|#{client_termname}'"
            " \\; show-environment -t \"$TMUX_PANE\" SSH_CONNECTION 2>/dev/null";
        // Fixed text, and the shell takes `tmux` from the PATH as the user does.
        // NOLINTNEXTLINE(bugprone-command-processor,cert-env33-c,misc-include-cleaner)
        std::FILE *pipe = popen(COMMAND, "r");
        if (pipe == nullptr)
        {
            return {};
        }
        std::string output;
        std::array<char, 512> part{};
        while (const size_t got = std::fread(part.data(), 1, part.size(), pipe))
        {
            output.append(part.data(), got);
        }
        pclose(pipe); // NOLINT(misc-include-cleaner)
        return parse_tmux_viewers(output);
#endif
    }
} // namespace platform
