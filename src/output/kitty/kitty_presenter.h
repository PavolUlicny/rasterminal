#pragma once

#include "src/output/presenter.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/capabilities.h"

#include <memory>

namespace output
{
    // The kitty graphics protocol. With `caps.kitty_shared_memory` each frame goes through a
    // rotating set of shared-memory objects, written straight from the image rows as RGBA, and
    // falls back to direct transmission for any frame whose object cannot be written. Direct
    // transmission sends RGB (RGBA when the image has alpha), zlib-compressed in chunks the pool
    // works on. One kitty presenter per process: the object names carry only the process id.
    [[nodiscard]] std::unique_ptr<Presenter>
    make_kitty_presenter(const terminal::Capabilities &caps, platform::ThreadPool *pool);
} // namespace output
