#pragma once

#include "src/math/dlinalg.h"

#include <algorithm>
#include <cstddef>

// An axis-aligned box. `min` and `max` mean nothing while `empty` is set.
struct dbox
{
    dvec3 min;
    dvec3 max;
    bool empty = true;

    constexpr void extend(const dvec3 &p) noexcept
    {
        if (empty)
        {
            min = p;
            max = p;
            empty = false;
            return;
        }
        min = { std::min(min.x, p.x), std::min(min.y, p.y), std::min(min.z, p.z) };
        max = { std::max(max.x, p.x), std::max(max.y, p.y), std::max(max.z, p.z) };
    }

    constexpr void merge(const dbox &other) noexcept
    {
        if (other.empty)
        {
            return;
        }
        extend(other.min);
        extend(other.max);
    }

    // The origin for an empty box.
    [[nodiscard]] constexpr dvec3 center() const noexcept { return empty ? dvec3{} : (min + max) * 0.5; }

    // Half the diagonal, the radius of the sphere around center() that holds the box. Zero for an
    // empty box.
    [[nodiscard]] double radius() const noexcept { return empty ? 0.0 : length(max - min) * 0.5; }
};

// The box around the 8 transformed corners, which holds the transformed box.
constexpr dbox transformed(const dbox &box, const dmat4 &m) noexcept
{
    dbox out;
    if (box.empty)
    {
        return out;
    }
    for (size_t i = 0; i < 8; i++)
    {
        const dvec3 corner{ (i & 1u) != 0 ? box.max.x : box.min.x, (i & 2u) != 0 ? box.max.y : box.min.y,
                            (i & 4u) != 0 ? box.max.z : box.min.z };
        out.extend(transform_point(m, corner));
    }
    return out;
}
