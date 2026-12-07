#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>

struct vec2
{
    float x, y;

    constexpr vec2() noexcept : x(0), y(0) {}
    constexpr vec2(float x_, float y_) noexcept : x(x_), y(y_) {}

    constexpr vec2 operator+(const vec2 &o) const noexcept { return { x + o.x, y + o.y }; }
    constexpr vec2 operator-(const vec2 &o) const noexcept { return { x - o.x, y - o.y }; }
    constexpr vec2 operator*(float t) const noexcept { return { x * t, y * t }; }
    constexpr vec2 operator/(float t) const noexcept { return { x / t, y / t }; }
};

struct vec3
{
    float x, y, z;

    constexpr vec3() noexcept : x(0), y(0), z(0) {}
    constexpr vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_) {}

    constexpr vec3 operator+(const vec3 &o) const noexcept { return { x + o.x, y + o.y, z + o.z }; }
    constexpr vec3 operator-(const vec3 &o) const noexcept { return { x - o.x, y - o.y, z - o.z }; }
    constexpr vec3 operator*(float t) const noexcept { return { x * t, y * t, z * t }; }
    constexpr vec3 operator*(const vec3 &o) const noexcept { return { x * o.x, y * o.y, z * o.z }; } // component-wise
    constexpr vec3 operator/(float t) const noexcept { return { x / t, y / t, z / t }; }
    constexpr vec3 operator-() const noexcept { return { -x, -y, -z }; }

    constexpr vec3 &operator+=(const vec3 &o) noexcept
    {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    constexpr vec3 &operator*=(float t) noexcept
    {
        x *= t;
        y *= t;
        z *= t;
        return *this;
    }

    [[nodiscard]] float length() const noexcept { return std::sqrt((x * x) + (y * y) + (z * z)); }
    [[nodiscard]] constexpr float length_sq() const noexcept { return (x * x) + (y * y) + (z * z); }
};

constexpr float dot(const vec3 &a, const vec3 &b) noexcept
{
    return (a.x * b.x) + (a.y * b.y) + (a.z * b.z);
}

constexpr vec3 cross(const vec3 &a, const vec3 &b) noexcept
{
    return { (a.y * b.z) - (a.z * b.y), (a.z * b.x) - (a.x * b.z), (a.x * b.y) - (a.y * b.x) };
}

inline vec3 normalize(const vec3 &v) noexcept
{
    const float len_sq = v.length_sq();
    if (len_sq < 1e-16f)
    {
        return {};
    }
    const float inv_len = 1.0f / std::sqrt(len_sq);
    return { v.x * inv_len, v.y * inv_len, v.z * inv_len };
}

constexpr vec3 lerp(const vec3 &a, const vec3 &b, float t) noexcept
{
    return a + (b - a) * t;
}

struct vec4
{
    float x, y, z, w;

    constexpr vec4() noexcept : x(0), y(0), z(0), w(0) {}
    constexpr vec4(float x_, float y_, float z_, float w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}
    constexpr vec4(const vec3 &v, float w_) noexcept : x(v.x), y(v.y), z(v.z), w(w_) {}

    constexpr vec4 operator+(const vec4 &o) const noexcept { return { x + o.x, y + o.y, z + o.z, w + o.w }; }
    constexpr vec4 operator-(const vec4 &o) const noexcept { return { x - o.x, y - o.y, z - o.z, w - o.w }; }
    constexpr vec4 operator*(float t) const noexcept { return { x * t, y * t, z * t, w * t }; }

    // Perspective divide from clip space to NDC.
    [[nodiscard]] constexpr vec3 xyz() const noexcept { return { x, y, z }; }
    [[nodiscard]] constexpr vec3 perspective_divide() const noexcept
    {
        const float inv_w = 1.0f / w;
        return { x * inv_w, y * inv_w, z * inv_w };
    }
};

// column-major: m[col][row]

struct mat4
{
    float m[4][4] = {};

    constexpr mat4() noexcept = default;

    static constexpr mat4 identity() noexcept
    {
        mat4 result;
        result.m[0][0] = result.m[1][1] = result.m[2][2] = result.m[3][3] = 1.0f;
        return result;
    }

    constexpr mat4 operator*(const mat4 &o) const noexcept
    {
        mat4 result;
        for (int c = 0; c < 4; c++)
        {
            for (int r = 0; r < 4; r++)
            {
                for (int k = 0; k < 4; k++)
                {
                    result.m[c][r] += m[k][r] * o.m[c][k];
                }
            }
        }
        return result;
    }

    constexpr vec4 operator*(const vec4 &v) const noexcept
    {
        return { (m[0][0] * v.x) + (m[1][0] * v.y) + (m[2][0] * v.z) + (m[3][0] * v.w),
                 (m[0][1] * v.x) + (m[1][1] * v.y) + (m[2][1] * v.z) + (m[3][1] * v.w),
                 (m[0][2] * v.x) + (m[1][2] * v.y) + (m[2][2] * v.z) + (m[3][2] * v.w),
                 (m[0][3] * v.x) + (m[1][3] * v.y) + (m[2][3] * v.z) + (m[3][3] * v.w) };
    }
};

namespace linalg_detail
{
    // Inverts a 4x4 by Eberly's cofactor expansion. The formula is written for row-major storage
    // and holds for column-major too, since the inverse of the transpose is the transpose of the
    // inverse. Returns false, with `out` unspecified, when the determinant is zero or the
    // result is not finite.
    inline bool invert(const std::array<double, 16> &a, std::array<double, 16> &out) noexcept
    {
        const double s0 = (a[0] * a[5]) - (a[1] * a[4]);
        const double s1 = (a[0] * a[6]) - (a[2] * a[4]);
        const double s2 = (a[0] * a[7]) - (a[3] * a[4]);
        const double s3 = (a[1] * a[6]) - (a[2] * a[5]);
        const double s4 = (a[1] * a[7]) - (a[3] * a[5]);
        const double s5 = (a[2] * a[7]) - (a[3] * a[6]);
        const double c5 = (a[10] * a[15]) - (a[11] * a[14]);
        const double c4 = (a[9] * a[15]) - (a[11] * a[13]);
        const double c3 = (a[9] * a[14]) - (a[10] * a[13]);
        const double c2 = (a[8] * a[15]) - (a[11] * a[12]);
        const double c1 = (a[8] * a[14]) - (a[10] * a[12]);
        const double c0 = (a[8] * a[13]) - (a[9] * a[12]);
        const double det = (s0 * c5) - (s1 * c4) + (s2 * c3) + (s3 * c2) - (s4 * c1) + (s5 * c0);
        // Checked before comparing: under MSVC /fp:fast a NaN can compare equal to zero.
        if (!std::isfinite(det) || det == 0.0)
        {
            return false;
        }
        const double inv = 1.0 / det;
        if (!std::isfinite(inv))
        {
            return false;
        }
        out[0] = ((a[5] * c5) - (a[6] * c4) + (a[7] * c3)) * inv;
        out[1] = ((-a[1] * c5) + (a[2] * c4) - (a[3] * c3)) * inv;
        out[2] = ((a[13] * s5) - (a[14] * s4) + (a[15] * s3)) * inv;
        out[3] = ((-a[9] * s5) + (a[10] * s4) - (a[11] * s3)) * inv;
        out[4] = ((-a[4] * c5) + (a[6] * c2) - (a[7] * c1)) * inv;
        out[5] = ((a[0] * c5) - (a[2] * c2) + (a[3] * c1)) * inv;
        out[6] = ((-a[12] * s5) + (a[14] * s2) - (a[15] * s1)) * inv;
        out[7] = ((a[8] * s5) - (a[10] * s2) + (a[11] * s1)) * inv;
        out[8] = ((a[4] * c4) - (a[5] * c2) + (a[7] * c0)) * inv;
        out[9] = ((-a[0] * c4) + (a[1] * c2) - (a[3] * c0)) * inv;
        out[10] = ((a[12] * s4) - (a[13] * s2) + (a[15] * s0)) * inv;
        out[11] = ((-a[8] * s4) + (a[9] * s2) - (a[11] * s0)) * inv;
        out[12] = ((-a[4] * c3) + (a[5] * c1) - (a[6] * c0)) * inv;
        out[13] = ((a[0] * c3) - (a[1] * c1) + (a[2] * c0)) * inv;
        out[14] = ((-a[12] * s3) + (a[13] * s1) - (a[14] * s0)) * inv;
        out[15] = ((a[8] * s3) - (a[9] * s1) + (a[10] * s0)) * inv;
        return std::ranges::all_of(out, [](double v) { return std::isfinite(v); });
    }
} // namespace linalg_detail

// The inverse, or nullopt for a singular matrix or one whose inverse overflows a float.
// Computed in double.
inline std::optional<mat4> inverse(const mat4 &m) noexcept
{
    std::array<double, 16> a{};
    for (size_t c = 0; c < 4; c++)
    {
        for (size_t r = 0; r < 4; r++)
        {
            a[(c * 4) + r] = static_cast<double>(m.m[c][r]);
        }
    }
    std::array<double, 16> inv{};
    if (!linalg_detail::invert(a, inv))
    {
        return std::nullopt;
    }
    mat4 result;
    for (size_t c = 0; c < 4; c++)
    {
        for (size_t r = 0; r < 4; r++)
        {
            result.m[c][r] = static_cast<float>(inv[(c * 4) + r]);
            if (!std::isfinite(result.m[c][r]))
            {
                return std::nullopt;
            }
        }
    }
    return result;
}

struct quat
{
    float x, y, z, w;

    constexpr quat() noexcept : x(0), y(0), z(0), w(1) {}
    constexpr quat(float x_, float y_, float z_, float w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}

    static constexpr quat identity() noexcept { return { 0, 0, 0, 1 }; }

    static quat from_axis_angle(const vec3 &axis, float radians) noexcept
    {
        const float half = radians * 0.5f;
        const float s = std::sin(half);
        return { axis.x * s, axis.y * s, axis.z * s, std::cos(half) };
    }

    constexpr quat operator*(const quat &o) const noexcept
    {
        return { (w * o.x) + (x * o.w) + (y * o.z) - (z * o.y), (w * o.y) - (x * o.z) + (y * o.w) + (z * o.x),
                 (w * o.z) + (x * o.y) - (y * o.x) + (z * o.w), (w * o.w) - (x * o.x) - (y * o.y) - (z * o.z) };
    }

    [[nodiscard]] constexpr vec3 rotate(const vec3 &v) const noexcept
    {
        const vec3 qv{ x, y, z };
        const vec3 t = cross(qv, v) * 2.0f;
        return v + t * w + cross(qv, t);
    }
};

inline quat normalize(const quat &q) noexcept
{
    const float len_sq = (q.x * q.x) + (q.y * q.y) + (q.z * q.z) + (q.w * q.w);
    if (len_sq < 1e-8f)
    {
        return quat::identity();
    }
    const float inv = 1.0f / std::sqrt(len_sq);
    return { q.x * inv, q.y * inv, q.z * inv, q.w * inv };
}

constexpr float clamp(float v, float lo, float hi) noexcept
{
    return v < lo ? lo : (v > hi ? hi : v);
}

constexpr float to_radians(float degrees) noexcept
{
    return degrees * (std::numbers::pi_v<float> / 180.0f);
}
