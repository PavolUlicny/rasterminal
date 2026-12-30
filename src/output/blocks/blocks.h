#pragma once

#include "src/output/presenter.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/color.h"
#include "src/terminal/terminals.h"

#include <memory>

namespace output
{
    struct BlocksOptions
    {
        ColorMode color = ColorMode::TrueColor; // or the xterm 256 colors, which the terminal keeps
        terminal::BlockGlyphs glyphs = terminal::BlockGlyphs::Reduced;
        bool erases_in_color = false; // terminal::Quirks
        bool slow_new_cells = false;  // terminal::Quirks; only counts in truecolor
    };

    // Text: every cell is a block character in two colors, chosen for the least error over the image
    // pixels it covers. Those are 4x8, or 2x4 for an image of half the size. Only changed cells are
    // drawn, and at the lower rungs only where that is worth its bytes. Alpha is ignored; the image
    // composites over nothing.
    [[nodiscard]] std::unique_ptr<Presenter>
    make_blocks_presenter(const BlocksOptions &options, platform::ThreadPool *pool);
} // namespace output
