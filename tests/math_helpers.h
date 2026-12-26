#pragma once

// Operations on the math types that only tests need.

#include "src/math/dlinalg.h"
#include "src/math/linalg.h"

constexpr dquat conjugate(const dquat &q) noexcept
{
    return { -q.x, -q.y, -q.z, q.w };
}

// From clip space to NDC.
constexpr vec3 perspective_divide(const vec4 &v) noexcept
{
    const float inverse = 1.0f / v.w;
    return { v.x * inverse, v.y * inverse, v.z * inverse };
}
