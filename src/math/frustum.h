#pragma once

#include "src/math/linalg.h"

#include <array>
#include <cmath>
#include <cstddef>

// The clip-space half-spaces of a view-projection in world space, from the clip volume
// -w <= x <= w, -w <= y <= w, 0 <= z <= w. Each plane is unit-normal (a, b, c, d) with
// a * x + b * y + c * z + d >= 0 inside. The tests are conservative: they report outside only when
// one plane rejects the whole point, sphere or box, so they may keep something that is not
// visible but never drop something that is.
struct Frustum
{
    std::array<vec4, 6> planes;
    int count = 0; // planes in use; 5 when the projection has no far plane

    [[nodiscard]] bool contains(const vec3 &p) const noexcept
    {
        for (size_t i = 0; i < static_cast<size_t>(count); i++)
        {
            if (distance(planes[i], p) < 0.0f)
            {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool intersects_sphere(const vec3 &center, float radius) const noexcept
    {
        for (size_t i = 0; i < static_cast<size_t>(count); i++)
        {
            if (distance(planes[i], center) < -radius)
            {
                return false;
            }
        }
        return true;
    }

    // Tests, per plane, the corner furthest along its normal.
    [[nodiscard]] bool intersects_box(const vec3 &min, const vec3 &max) const noexcept
    {
        for (size_t i = 0; i < static_cast<size_t>(count); i++)
        {
            const vec4 &q = planes[i];
            const vec3 corner{ q.x >= 0.0f ? max.x : min.x, q.y >= 0.0f ? max.y : min.y, q.z >= 0.0f ? max.z : min.z };
            if (distance(q, corner) < 0.0f)
            {
                return false;
            }
        }
        return true;
    }

  private:
    static constexpr float distance(const vec4 &q, const vec3 &p) noexcept
    {
        return (q.x * p.x) + (q.y * p.y) + (q.z * p.z) + q.w;
    }
};

// Planes in the order left, right, bottom, top, near, far. A plane whose normal vanishes
// against its offset is left out, which only keeps more: reverse-Z infinite perspective makes the
// far plane 0 0 0 znear.
inline Frustum make_frustum(const mat4 &view_projection) noexcept
{
    const auto row = [&](size_t r) {
        return vec4{ view_projection.m[0][r], view_projection.m[1][r], view_projection.m[2][r],
                     view_projection.m[3][r] };
    };
    const vec4 x = row(0);
    const vec4 y = row(1);
    const vec4 z = row(2);
    const vec4 w = row(3);
    const std::array<vec4, 6> raw = { w + x, w - x, w + y, w - y, w - z, z };
    Frustum f;
    for (const vec4 &q : raw)
    {
        const float n = std::sqrt((q.x * q.x) + (q.y * q.y) + (q.z * q.z));
        if (!std::isfinite(n) || !(n > 1e-6f * std::fabs(q.w)))
        {
            continue;
        }
        f.planes[static_cast<size_t>(f.count)] = q * (1.0f / n);
        f.count++;
    }
    return f;
}
