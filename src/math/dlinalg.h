#pragma once

#include "src/math/linalg.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>

// Double-precision vectors, quaternions and matrices for world-space transforms and cameras.
// These stay aggregates because scene code brace-initializes them.

struct dvec3
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    bool operator==(const dvec3 &) const = default;
};

// Unit quaternion, x y z w as in glTF.
struct dquat
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;

    bool operator==(const dquat &) const = default;
};

// Column-major 4x4: m[column * 4 + row], as in glTF.
struct dmat4
{
    std::array<double, 16> m = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
};

constexpr dvec3 operator+(const dvec3 &a, const dvec3 &b) noexcept
{
    return { a.x + b.x, a.y + b.y, a.z + b.z };
}

constexpr dvec3 operator-(const dvec3 &a, const dvec3 &b) noexcept
{
    return { a.x - b.x, a.y - b.y, a.z - b.z };
}

constexpr dvec3 operator-(const dvec3 &v) noexcept
{
    return { -v.x, -v.y, -v.z };
}

constexpr dvec3 operator*(const dvec3 &v, double t) noexcept
{
    return { v.x * t, v.y * t, v.z * t };
}

constexpr dvec3 operator*(double t, const dvec3 &v) noexcept
{
    return v * t;
}

constexpr dvec3 operator/(const dvec3 &v, double t) noexcept
{
    return { v.x / t, v.y / t, v.z / t };
}

constexpr double dot(const dvec3 &a, const dvec3 &b) noexcept
{
    return (a.x * b.x) + (a.y * b.y) + (a.z * b.z);
}

constexpr dvec3 cross(const dvec3 &a, const dvec3 &b) noexcept
{
    return { (a.y * b.z) - (a.z * b.y), (a.z * b.x) - (a.x * b.z), (a.x * b.y) - (a.y * b.x) };
}

inline double length(const dvec3 &v) noexcept
{
    return std::sqrt(dot(v, v));
}

// A zero vector, or one whose squared length underflows, stays zero.
inline dvec3 normalize(const dvec3 &v) noexcept
{
    const double len = length(v);
    if (len == 0.0)
    {
        return {};
    }
    return v / len;
}

// Hamilton product: rotating by a * b rotates by b first, then by a.
constexpr dquat operator*(const dquat &a, const dquat &b) noexcept
{
    return { (a.w * b.x) + (a.x * b.w) + (a.y * b.z) - (a.z * b.y),
             (a.w * b.y) - (a.x * b.z) + (a.y * b.w) + (a.z * b.x),
             (a.w * b.z) + (a.x * b.y) - (a.y * b.x) + (a.z * b.w),
             (a.w * b.w) - (a.x * b.x) - (a.y * b.y) - (a.z * b.z) };
}

// Of the upper left 3x3, negative where the matrix mirrors.
constexpr double determinant3(const dmat4 &m) noexcept
{
    const std::array<double, 16> &a = m.m;
    return (a[0] * ((a[5] * a[10]) - (a[9] * a[6]))) - (a[4] * ((a[1] * a[10]) - (a[9] * a[2]))) +
           (a[8] * ((a[1] * a[6]) - (a[5] * a[2])));
}

// A zero quaternion becomes the identity.
inline dquat normalize(const dquat &q) noexcept
{
    const double len = std::sqrt((q.x * q.x) + (q.y * q.y) + (q.z * q.z) + (q.w * q.w));
    if (len == 0.0)
    {
        return {};
    }
    return { q.x / len, q.y / len, q.z / len, q.w / len };
}

// q v q* for a unit q.
constexpr dvec3 rotate(const dquat &q, const dvec3 &v) noexcept
{
    const dvec3 u{ q.x, q.y, q.z };
    const dvec3 t = cross(u, v) * 2.0;
    return v + (t * q.w) + cross(u, t);
}

// Right-handed: a positive angle turns counterclockwise looking down the axis toward the origin.
// The axis need not be unit length; a zero axis gives the identity.
inline dquat from_axis_angle(const dvec3 &axis, double radians) noexcept
{
    const dvec3 n = normalize(axis);
    const double s = std::sin(radians * 0.5);
    return { n.x * s, n.y * s, n.z * s, std::cos(radians * 0.5) };
}

// Spherical interpolation along the shorter arc; t = 0 gives a and t = 1 gives b or -b, which is
// the same rotation.
inline dquat slerp(const dquat &a, dquat b, double t) noexcept
{
    double d = (a.x * b.x) + (a.y * b.y) + (a.z * b.z) + (a.w * b.w);
    if (d < 0.0)
    {
        b = { -b.x, -b.y, -b.z, -b.w };
        d = -d;
    }
    double wa = 1.0 - t;
    double wb = t;
    // Close to parallel, sin(theta) loses all precision; normalized lerp is accurate there.
    if (d < 0.9995)
    {
        const double theta = std::acos(d);
        const double s = std::sin(theta);
        wa = std::sin((1.0 - t) * theta) / s;
        wb = std::sin(t * theta) / s;
    }
    return normalize(dquat{ (wa * a.x) + (wb * b.x), (wa * a.y) + (wb * b.y), (wa * a.z) + (wb * b.z),
                            (wa * a.w) + (wb * b.w) });
}

constexpr dmat4 to_dmat4(const dquat &q) noexcept
{
    const double xx = q.x * q.x;
    const double yy = q.y * q.y;
    const double zz = q.z * q.z;
    const double xy = q.x * q.y;
    const double xz = q.x * q.z;
    const double yz = q.y * q.z;
    const double wx = q.w * q.x;
    const double wy = q.w * q.y;
    const double wz = q.w * q.z;
    dmat4 r;
    r.m[0] = 1.0 - (2.0 * (yy + zz));
    r.m[1] = 2.0 * (xy + wz);
    r.m[2] = 2.0 * (xz - wy);
    r.m[4] = 2.0 * (xy - wz);
    r.m[5] = 1.0 - (2.0 * (xx + zz));
    r.m[6] = 2.0 * (yz + wx);
    r.m[8] = 2.0 * (xz + wy);
    r.m[9] = 2.0 * (yz - wx);
    r.m[10] = 1.0 - (2.0 * (xx + yy));
    return r;
}

constexpr dmat4 operator*(const dmat4 &a, const dmat4 &b) noexcept
{
    dmat4 out;
    for (size_t c = 0; c < 4; c++)
    {
        for (size_t r = 0; r < 4; r++)
        {
            double sum = 0.0;
            for (size_t k = 0; k < 4; k++)
            {
                sum += a.m[(k * 4) + r] * b.m[(c * 4) + k];
            }
            out.m[(c * 4) + r] = sum;
        }
    }
    return out;
}

// Affine: the bottom row is taken to be 0 0 0 1.
constexpr dvec3 transform_point(const dmat4 &m, const dvec3 &p) noexcept
{
    return { (m.m[0] * p.x) + (m.m[4] * p.y) + (m.m[8] * p.z) + m.m[12],
             (m.m[1] * p.x) + (m.m[5] * p.y) + (m.m[9] * p.z) + m.m[13],
             (m.m[2] * p.x) + (m.m[6] * p.y) + (m.m[10] * p.z) + m.m[14] };
}

// The upper 3x3 only. Normals need the inverse transpose instead.
constexpr dvec3 transform_direction(const dmat4 &m, const dvec3 &d) noexcept
{
    return { (m.m[0] * d.x) + (m.m[4] * d.y) + (m.m[8] * d.z), (m.m[1] * d.x) + (m.m[5] * d.y) + (m.m[9] * d.z),
             (m.m[2] * d.x) + (m.m[6] * d.y) + (m.m[10] * d.z) };
}

// The inverse, or nullopt for a singular matrix (a zero scale makes one).
inline std::optional<dmat4> inverse(const dmat4 &m) noexcept
{
    dmat4 out;
    if (!linalg_detail::invert(m.m, out.m))
    {
        return std::nullopt;
    }
    return out;
}

// T * R * S: a point is scaled first, then rotated, then translated.
constexpr dmat4 from_trs(const dvec3 &t, const dquat &r, const dvec3 &s) noexcept
{
    dmat4 m = to_dmat4(r);
    const std::array<double, 3> scale = { s.x, s.y, s.z };
    for (size_t c = 0; c < 3; c++)
    {
        for (size_t row = 0; row < 3; row++)
        {
            m.m[(c * 4) + row] *= scale[c];
        }
    }
    m.m[12] = t.x;
    m.m[13] = t.y;
    m.m[14] = t.z;
    return m;
}

constexpr dvec3 to_dvec3(const vec3 &v) noexcept
{
    return { static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z) };
}

constexpr vec3 to_vec3(const dvec3 &v) noexcept
{
    return { static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z) };
}

constexpr mat4 to_mat4(const dmat4 &d) noexcept
{
    mat4 out;
    for (size_t c = 0; c < 4; c++)
    {
        for (size_t r = 0; r < 4; r++)
        {
            out.m[c][r] = static_cast<float>(d.m[(c * 4) + r]);
        }
    }
    return out;
}

// The rotation taking the unit vector `axis` to +Y, for `--up`. For the six axis directions
// every entry is 0 or +-1, so the rotation is exact: +Z turns -90 degrees about X, -Z +90 about
// X, +X +90 about Z, -X -90 about Z, -Y 180 about X, and +Y is the identity. Other axes take the
// shortest arc, after a half turn about X when they point below the horizon.
constexpr dmat4 rotation_to_y(const dvec3 &axis) noexcept
{
    // The half turn keeps 1 + c below away from zero, where the shortest arc is undefined.
    const bool flip = axis.y < 0.0;
    const dvec3 a = flip ? dvec3{ axis.x, -axis.y, -axis.z } : axis;
    // Rodrigues' formula for the arc from a to +Y: R = I + [v]x + [v]x^2 / (1 + c), with
    // v = a x Y = (-a.z, 0, a.x) and c = a.y.
    const double vx = -a.z;
    const double vz = a.x;
    const double k = 1.0 / (1.0 + a.y);
    dmat4 r;
    r.m[0] = 1.0 - (vz * vz * k);
    r.m[1] = vz;
    r.m[2] = vx * vz * k;
    r.m[4] = -vz;
    r.m[5] = 1.0 - (((vx * vx) + (vz * vz)) * k);
    r.m[6] = vx;
    r.m[8] = vx * vz * k;
    r.m[9] = -vx;
    r.m[10] = 1.0 - (vx * vx * k);
    if (flip)
    {
        // R * diag(1, -1, -1): negate the second and third columns.
        for (const size_t i : std::array<size_t, 6>{ 4, 5, 6, 8, 9, 10 })
        {
            r.m[i] = -r.m[i];
        }
    }
    return r;
}
