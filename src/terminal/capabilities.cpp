#include "src/terminal/capabilities.h"

#include "src/platform/terminal_io.h"
#include "src/terminal/replies.h"
#include "src/terminal/terminals.h"

#include <cstdint>
#include <string_view>

namespace terminal
{
    namespace
    {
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

    Capabilities capabilities_of(const QueryReplies &replies, platform::Multiplexer environment)
    {
        Capabilities caps;
        caps.quirks = quirks_of(replies.version, replies.device_type);
        const bool png = replies.kitty_png && (replies.kitty_refused_broken_png || caps.quirks.png_unproven);
        caps.kitty_shared_memory = replies.kitty_shared_memory;
        caps.kitty_graphics = replies.kitty_shared_memory || png;
        caps.sixel = replies.sixel;
        caps.sixel_registers = positive(replies.sixel_registers);
        caps.sixel_max_width = positive(replies.sixel_max_w);
        caps.sixel_max_height = positive(replies.sixel_max_h);
        caps.synchronized_output = replies.synchronized_output;
        caps.kitty_keyboard = replies.kitty_keyboard;
        caps.pixel_mouse = replies.pixel_mouse;
        caps.answers_status = replies.status;
        caps.answers_attributes = replies.attributes;
        caps.multiplexer = multiplexer_of(replies.version, environment);
        if (replies.cell_w > 0 && replies.cell_h > 0)
        {
            caps.cell = { positive(replies.cell_w), positive(replies.cell_h) };
        }
        return caps;
    }
} // namespace terminal
