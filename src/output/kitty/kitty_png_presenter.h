#pragma once

#include "src/output/presenter.h"
#include "src/platform/thread_pool.h"

#include <memory>

namespace output
{
    // Kitty for a terminal that cannot read shared memory: PNG files in the escape codes, smaller
    // ones while the view moves, which the terminal scales up.
    std::unique_ptr<Presenter> make_kitty_png_presenter(platform::ThreadPool *pool);
} // namespace output
