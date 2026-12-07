#pragma once

#include "src/math/linalg.h"

#include <cmath>

// Projections into clip space with +y up in NDC, as in Metal; the Vulkan layer flips its viewport
// to match (render/gpu/layer.h). Depth runs from 0 to 1, reversed so the near plane maps to 1.
// Depth buffers clear to 0 and test GREATER. The camera looks down -Z with +Y up. `yfov` is the full vertical field of
// view in radians and `aspect` is width over height. The parameters avoid the names `near` and `far`, which <windows.h>
// defines as macros.

// No far plane: depth is znear / -z, which reaches 0 only at infinity.
inline mat4 perspective_reverse_z(float yfov, float aspect, float znear) noexcept
{
    const float f = 1.0f / std::tan(yfov * 0.5f);
    mat4 m;
    m.m[0][0] = f / aspect;
    m.m[1][1] = f;
    m.m[3][2] = znear;
    m.m[2][3] = -1.0f;
    return m;
}

// Depth 1 at z = -znear and 0 at z = -zfar.
inline mat4 perspective_reverse_z(float yfov, float aspect, float znear, float zfar) noexcept
{
    const float f = 1.0f / std::tan(yfov * 0.5f);
    const float range = zfar - znear;
    mat4 m;
    m.m[0][0] = f / aspect;
    m.m[1][1] = f;
    m.m[2][2] = znear / range;
    m.m[3][2] = (znear * zfar) / range;
    m.m[2][3] = -1.0f;
    return m;
}

// `ymag` is half the view height, as glTF defines it. Depth 1 at z = -znear and 0 at z = -zfar;
// znear may be negative to keep geometry behind the eye.
constexpr mat4 orthographic_reverse_z(float ymag, float aspect, float znear, float zfar) noexcept
{
    const float range = zfar - znear;
    mat4 m;
    m.m[0][0] = 1.0f / (ymag * aspect);
    m.m[1][1] = 1.0f / ymag;
    m.m[2][2] = 1.0f / range;
    m.m[3][2] = zfar / range;
    m.m[3][3] = 1.0f;
    return m;
}
