#pragma once

// What the terminal can do, decided from its replies and the environment.

#include "src/platform/tmux.h"
#include "src/terminal/cells.h"
#include "src/terminal/replies.h"
#include "src/terminal/terminals.h"

#include <chrono>
#include <cstdint>
#include <span>
#include <string_view>

namespace platform
{
    // Its header brings windows.h, whose macros would reach every includer of this one.
    enum class Multiplexer : uint8_t;
} // namespace platform

namespace terminal
{
    // A program between the viewer and the terminal, which answers for itself.
    enum class Multiplexer : uint8_t
    {
        None,
        // No pixel graphics: neither says what the terminal outside it can show.
        TmuxOrScreen,
        // Passes kitty graphics on, and says so only when the terminal outside has them.
        Zellij,
    };

    // By the XTVERSION text, empty when the terminal sent none, and then by the environment. GNU
    // screen and tmux before 3.2 send none, so where the environment names one, silence counts.
    [[nodiscard]] Multiplexer multiplexer_of(std::string_view version, platform::Multiplexer environment) noexcept;

    // Zero sizes mean unreported.
    struct Capabilities
    {
        // The terminal draws PNG or reads shared memory, verified with a real object.
        bool kitty_graphics = false;
        bool kitty_shared_memory = false;
        bool sixel = false;
        uint32_t sixel_registers = 0;
        uint32_t sixel_max_width = 0; // XTSMGRAPHICS; xterm discards larger images
        uint32_t sixel_max_height = 0;
        bool synchronized_output = false; // mode 2026, where it is of use
        bool kitty_keyboard = false;      // the flags reply arrived before DA1
        bool pixel_mouse = false;         // SGR pixel reports, mode 1016
        bool truecolor = false;
        bool over_ssh = false;
        // What it answered at the start, so what can be asked again to time its work.
        bool answers_status = false;     // CSI 5 n
        bool answers_attributes = false; // DA1
        bool slow_answer = false;        // the first of them took longer than on this computer
        Multiplexer multiplexer = Multiplexer::None;
        bool passes_color_question = false; // tmux does, see QUERY_COLOR
        // Something on this computer answers for a terminal at the other end of a link, so nothing
        // tells how far behind that is.
        bool hides_link = false;
        Quirks quirks;
        CellMetrics cell;
    };

    // What the replies alone do not tell about the way to the terminal.
    struct Way
    {
        bool over_ssh = false;
        bool multiplexer_is_here = false;
        bool console_answers = false;                       // this system's console does, not the terminal
        std::chrono::steady_clock::duration first_answer{}; // zero when none came
        std::string_view term;                              // TERM
        std::span<const platform::TmuxViewers::Client> tmux_clients;
    };

    // All but `truecolor`, which only the environment tells.
    [[nodiscard]] Capabilities
    capabilities_of(const QueryReplies &replies, platform::Multiplexer environment, const Way &way = {});
} // namespace terminal
