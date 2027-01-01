#pragma once

#include <cstddef>
#include <cstdint>

namespace palette::detail
{
    // Finds the nearest point of each cell, the first of equally near ones, and the squared distances
    // to it and to the second.
    struct NearestJob
    {
        const float *L; // of the cells
        const float *a;
        const float *b;
        size_t cells;
        const float *point_L;
        const float *point_a;
        const float *point_b;
        size_t points;
        int32_t *point; // the results, one for each cell
        float *distance;
        float *second;
    };
    using NearestKernel = void (*)(const NearestJob &job);

    // The kernel of the level Highway picks: call it inside simd::at.
    [[nodiscard]] NearestKernel dispatched_nearest();
} // namespace palette::detail
