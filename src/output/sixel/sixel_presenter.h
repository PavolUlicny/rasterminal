#pragma once

#include "src/output/presenter.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/capabilities.h"

#include <memory>

namespace output
{
    // Sixel images centered in the area. Moving frames have a palette that follows the scene, resting
    // pictures go out as several images below each other, so that a movement can come between them.
    // `pool` (may be null) must outlive the presenter; the bytes do not depend on it.
    std::unique_ptr<Presenter> make_sixel_presenter(const terminal::Capabilities &caps, platform::ThreadPool *pool);
} // namespace output
