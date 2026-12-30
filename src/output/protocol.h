#pragma once

#include "src/output/presenter.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/terminal/terminals.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

namespace output
{
    // The terminal graphics protocols, one presenter each.
    enum class Protocol : uint8_t
    {
        Blocks,
        Kitty,
        Sixel,
    };

    // The protocol's name as --graphics spells it.
    [[nodiscard]] std::string_view protocol_name(Protocol protocol);

    // The first protocol the terminal answered for, kitty before sixel, when it reports the cell
    // size in pixels that both need; else blocks, as in tmux, in GNU screen and in zellij over ssh.
    [[nodiscard]] Protocol auto_protocol(const terminal::Capabilities &caps, terminal::CellMetrics cell);

    struct PresenterOptions
    {
        ColorMode color = ColorMode::TrueColor; // blocks
        // For blocks; unset: what the terminal's font is known to have.
        std::optional<terminal::BlockGlyphs> glyphs;
        sixel::ColorRange sixel_colors;
    };

    [[nodiscard]] std::unique_ptr<Presenter> make_presenter(
        Protocol protocol,
        const terminal::Capabilities &caps,
        const PresenterOptions &options,
        platform::ThreadPool *pool
    );
} // namespace output
