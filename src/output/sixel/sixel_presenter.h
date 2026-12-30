#pragma once

#include "src/output/presenter.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/capabilities.h"

#include <memory>

namespace output
{
    // DEC sixel at 1:1, centered in the area, with a palette fitted per frame within `colors`
    // capped to the terminal's registers. Every encode sends the whole picture at the same place
    // and size, since xterm replaces an image only by such a one and else stacks another on it.
    // `caps.quirks` can cut the picture into several images and clear the screen now and then.
    // Sixel has no alpha: the image must be opaque, and its alpha bytes are ignored.
    [[nodiscard]] std::unique_ptr<Presenter>
    make_sixel_presenter(const terminal::Capabilities &caps, platform::ThreadPool *pool, sixel::ColorRange colors = {});
} // namespace output
