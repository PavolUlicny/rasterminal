#pragma once

#include "src/output/presenter.h"
#include "src/platform/thread_pool.h"

#include <memory>

namespace output
{
    // The kitty graphics protocol through shared memory, for a terminal on this computer: the rows go
    // in as RGBA. A frame that finds no room there is sent as a PNG file. One per process, since the
    // names of the objects carry only the process id.
    [[nodiscard]] std::unique_ptr<Presenter> make_kitty_presenter(platform::ThreadPool *pool);
} // namespace output
