#include "src/terminal/capabilities.h"

#include "src/platform/terminal_io.h"
#include "src/platform/tmux.h"
#include "src/terminal/replies.h"
#include "src/terminal/terminals.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string_view>

namespace terminal
{
    namespace
    {
        // A terminal on this computer or in the same building answers sooner.
        constexpr std::chrono::milliseconds SLOW_ANSWER{ 20 };
        // Nothing comes back over a network this soon. ssh to a machine inside this one can come close, so
        // this alone does not tell.
        constexpr std::chrono::milliseconds LOCAL_ANSWER{ 1 };

        // mosh sends no name and draws for itself what the terminal shows later.
        bool looks_like_mosh(const QueryReplies &replies, const Way &way)
        {
            return replies.plain_vt220 && replies.version.empty() && way.first_answer.count() > 0 &&
                   way.first_answer < LOCAL_ANSWER;
        }

        uint32_t positive(int value)
        {
            return value > 0 ? static_cast<uint32_t>(value) : 0;
        }
    } // namespace

    Multiplexer multiplexer_of(std::string_view version, platform::Multiplexer environment) noexcept
    {
        if (version.starts_with("tmux") || version.starts_with("screen"))
        {
            return Multiplexer::TmuxOrScreen;
        }
        if (version.starts_with("Zellij("))
        {
            return Multiplexer::Zellij;
        }
        const bool silent = environment == platform::Multiplexer::Maybe && version.empty();
        return environment == platform::Multiplexer::Yes || silent ? Multiplexer::TmuxOrScreen : Multiplexer::None;
    }

    Capabilities capabilities_of(const QueryReplies &replies, platform::Multiplexer environment, const Way &way)
    {
        Capabilities caps;
        caps.multiplexer = multiplexer_of(replies.version, environment);
        // Inside one TERM names that, or a terminal it was started from long ago.
        caps.quirks = quirks_of({ .version = replies.version,
                                  .device_type = replies.device_type,
                                  .device_version = replies.device_version,
                                  .synchronized_output = replies.synchronized_output,
                                  .term = caps.multiplexer == Multiplexer::None ? way.term : std::string_view() });
        if (caps.multiplexer == Multiplexer::TmuxOrScreen && !way.tmux_clients.empty())
        {
            // All of them show the same cells, so the poorest decides.
            const bool full = std::ranges::all_of(
                way.tmux_clients, [](const platform::TmuxViewers::Client &client)
                { return quirks_of({ .version = client.version, .term = client.term }).glyphs == BlockGlyphs::Full; }
            );
            caps.quirks.glyphs = full ? BlockGlyphs::Full : BlockGlyphs::Reduced;
        }
        if (caps.multiplexer == Multiplexer::TmuxOrScreen && replies.version.empty())
        {
            // GNU screen, which has no such limit, or tmux before 3.2.
            caps.quirks.most_bytes_per_cell = OLD_TMUX_BYTES_PER_CELL;
        }
        const bool png = replies.kitty_png && (replies.kitty_refused_broken_png || caps.quirks.png_unproven);
        caps.kitty_shared_memory = replies.kitty_shared_memory;
        caps.kitty_graphics = replies.kitty_shared_memory || png;
        caps.sixel = replies.sixel;
        caps.sixel_registers = positive(replies.sixel_registers);
        caps.sixel_max_width = positive(replies.sixel_max_w);
        caps.sixel_max_height = positive(replies.sixel_max_h);
        // tmux 3.7 and later draw the whole pane anew at the end of an update, all at once, which is
        // often more than tmux lets wait for a terminal. Then it drops that and shows nothing for 0.1 s.
        caps.synchronized_output = replies.synchronized_output && caps.multiplexer != Multiplexer::TmuxOrScreen;
        caps.kitty_keyboard = replies.kitty_keyboard;
        caps.pixel_mouse = replies.pixel_mouse;
        caps.answers_status = replies.status;
        caps.answers_attributes = replies.attributes;
        caps.passes_color_question = replies.color;
        caps.over_ssh = way.over_ssh;
        caps.slow_answer = way.first_answer > SLOW_ANSWER;
        const bool multiplexer_answers =
            caps.multiplexer != Multiplexer::None && way.multiplexer_is_here && !caps.passes_color_question;
        caps.hides_link = way.over_ssh && (multiplexer_answers || way.console_answers || looks_like_mosh(replies, way));
        if (replies.cell_w > 0 && replies.cell_h > 0)
        {
            caps.cell = { positive(replies.cell_w), positive(replies.cell_h) };
        }
        return caps;
    }
} // namespace terminal
