#pragma once

#include "src/output/presenter.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/color.h"

#include <memory>

namespace output
{
    // Upper half blocks, two pixels per cell vertically, in truecolor or the xterm 256 colors.
    // Repaints only cells that changed since the last encode in the same area. Encodes on the
    // calling thread whatever the pool: the SGR state runs across rows, so splitting the rows
    // would change the bytes. Alpha is ignored; the image composites over nothing.
    [[nodiscard]] std::unique_ptr<Presenter> make_blocks_presenter(ColorMode mode, platform::ThreadPool *pool);
} // namespace output
