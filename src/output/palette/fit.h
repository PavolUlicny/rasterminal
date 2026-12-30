#pragma once

#include "src/output/palette/sample.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/cielab.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace palette
{
    // Fits up to `count` points to the cells, which must not be empty, and improves them `passes` times.
    [[nodiscard]] std::vector<Lab> fit(const Cells &cells, size_t count, int passes, platform::ThreadPool *pool);

    // Points that follow the cells from picture to picture. One moves only when that shows, so that a
    // color stays the same while its part of the picture does.
    class Follower
    {
      public:
        // One step toward the cells. With nothing to follow yet it is a fit with this many passes.
        void step(const Cells &cells, size_t count, int passes, platform::ThreadPool *pool);
        void forget() { m_points.clear(); }
        [[nodiscard]] const std::vector<Lab> &points() const noexcept { return m_points; }

      private:
        std::vector<Lab> m_points;
    };
} // namespace palette
