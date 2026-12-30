#include "src/output/protocol.h"

#include "src/output/blocks/blocks.h"
#include "src/output/kitty/kitty_png_presenter.h"
#include "src/output/kitty/kitty_presenter.h"
#include "src/output/presenter.h"
#include "src/output/sixel/sixel_presenter.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"

#include <memory>
#include <string_view>

namespace output
{
    std::string_view protocol_name(Protocol protocol)
    {
        switch (protocol)
        {
        case Protocol::Blocks:
            return "blocks";
        case Protocol::Kitty:
            return "kitty";
        case Protocol::Sixel:
            return "sixel";
        }
        return "";
    }

    Protocol auto_protocol(const terminal::Capabilities &caps, terminal::CellMetrics cell)
    {
        // Pictures ran 4 seconds behind through zellij over ssh.
        const bool slow_pictures = caps.multiplexer == terminal::Multiplexer::Zellij && caps.hides_link;
        if (cell.width == 0 || cell.height == 0 || caps.multiplexer == terminal::Multiplexer::TmuxOrScreen ||
            slow_pictures)
        {
            return Protocol::Blocks;
        }
        if (caps.kitty_graphics)
        {
            return Protocol::Kitty;
        }
        return caps.sixel ? Protocol::Sixel : Protocol::Blocks;
    }

    std::unique_ptr<Presenter> make_presenter(
        Protocol protocol,
        const terminal::Capabilities &caps,
        const PresenterOptions &options,
        platform::ThreadPool *pool
    )
    {
        switch (protocol)
        {
        case Protocol::Kitty:
            return caps.kitty_shared_memory ? make_kitty_presenter(pool) : make_kitty_png_presenter(pool);
        case Protocol::Sixel:
            return make_sixel_presenter(caps, pool, options.sixel_colors);
        case Protocol::Blocks:
            break;
        }
        return make_blocks_presenter(
            { .color = options.color,
              .glyphs = options.glyphs.value_or(caps.quirks.glyphs),
              .erases_in_color = caps.quirks.erases_in_color,
              .slow_new_cells = caps.quirks.slow_new_cells },
            pool
        );
    }
} // namespace output
