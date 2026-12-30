#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace platform
{
    // Who sees the tmux session this program runs in.
    struct TmuxViewers
    {
        struct Client
        {
            std::string version; // the terminal's XTVERSION text, empty when tmux does not know it
            std::string term;    // its TERM
        };
        std::vector<Client> clients; // empty when there is no session or no tmux to ask
        // The one that attached last came over ssh. Our own environment tells only where the shell was
        // started from.
        bool over_ssh = false;
    };

    // Runs the tmux command, which takes a few milliseconds.
    [[nodiscard]] TmuxViewers tmux_viewers();

    [[nodiscard]] TmuxViewers parse_tmux_viewers(std::string_view output);
} // namespace platform
