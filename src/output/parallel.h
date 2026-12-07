#pragma once

#include "src/platform/thread_pool.h"

#include <algorithm>
#include <cstddef>

namespace output::detail
{
    // body(begin, end, slot) over [0, count) in ranges of `grain`: on the pool when there is one,
    // else in order on the calling thread with slot 0. Callers write each range's output to a
    // place named by the range, so the result does not depend on the pool.
    template <class Body> void for_ranges(platform::ThreadPool *pool, size_t count, size_t grain, const Body &body)
    {
        if (pool != nullptr)
        {
            pool->parallel_for(count, grain, body);
            return;
        }
        grain = std::max<size_t>(grain, 1);
        for (size_t begin = 0; begin < count; begin += grain)
        {
            body(begin, std::min(count, begin + grain), size_t{ 0 });
        }
    }

    // The slots for_ranges hands out, which sizes per-slot scratch.
    [[nodiscard]] inline size_t slot_count(const platform::ThreadPool *pool) noexcept
    {
        return pool != nullptr ? pool->concurrency() : 1;
    }
} // namespace output::detail
