#include "tests/math_helpers.h"
#include "tests/test.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

namespace
{
    constexpr double kPi = std::numbers::pi;

    void assert_vec_near(const dvec3 &a, const dvec3 &b, double eps)
    {
        ASSERT_NEAR(a.x, b.x, eps);
        ASSERT_NEAR(a.y, b.y, eps);
        ASSERT_NEAR(a.z, b.z, eps);
    }

    void assert_mat_near(const dmat4 &a, const dmat4 &b, double eps)
    {
        for (size_t i = 0; i < 16; i++)
        {
            ASSERT_NEAR(a.m[i], b.m[i], eps);
        }
    }

    // q and -q are the same rotation.
    void assert_same_rotation(const dquat &a, const dquat &b, double eps)
    {
        const double d = (a.x * b.x) + (a.y * b.y) + (a.z * b.z) + (a.w * b.w);
        ASSERT_NEAR(std::fabs(d), 1.0, eps);
    }
} // namespace

TEST(dvec3, operations)
{
    const dvec3 a{ 1, 2, 3 };
    const dvec3 b{ 4, -5, 6 };
    assert_vec_near(a + b, { 5, -3, 9 }, 0.0);
    assert_vec_near(a - b, { -3, 7, -3 }, 0.0);
    assert_vec_near(-a, { -1, -2, -3 }, 0.0);
    assert_vec_near(a * 2.0, { 2, 4, 6 }, 0.0);
    assert_vec_near(2.0 * a, { 2, 4, 6 }, 0.0);
    ASSERT_NEAR(dot(a, b), 12.0, 0.0);
    assert_vec_near(cross(dvec3{ 1, 0, 0 }, dvec3{ 0, 1, 0 }), { 0, 0, 1 }, 0.0);
    ASSERT_NEAR(length(dvec3{ 3, 4, 12 }), 13.0, 1e-15);
    assert_vec_near(normalize(dvec3{ 0, 3, 4 }), { 0, 0.6, 0.8 }, 1e-15);
}

TEST(dvec3, normalize_zero_stays_zero)
{
    assert_vec_near(normalize(dvec3{}), {}, 0.0);
}

// The aggregate defaults are part of the scene's contract: scene code brace-initializes them.
TEST(dlinalg, defaults_are_identity)
{
    const dquat q;
    ASSERT_EQ(q.w, 1.0);
    const dmat4 m;
    for (size_t i = 0; i < 16; i++)
    {
        ASSERT_EQ(m.m[i], (i % 5 == 0) ? 1.0 : 0.0);
    }
}

TEST(dquat, rotate_matches_matrix)
{
    const dquat q = normalize(dquat{ 0.3, -0.5, 0.2, 0.8 });
    const dmat4 m = to_dmat4(q);
    for (const dvec3 &v : std::array<dvec3, 3>{ dvec3{ 1, 0, 0 }, dvec3{ 0.5, -2, 3 }, dvec3{ -1, 1, 7 } })
    {
        assert_vec_near(rotate(q, v), transform_direction(m, v), 1e-14);
        assert_vec_near(rotate(q, v), transform_point(m, v), 1e-14);
    }
}

TEST(dquat, axis_angle_is_right_handed)
{
    // +90 degrees about +Z takes +X to +Y.
    const dquat q = from_axis_angle({ 0, 0, 2 }, kPi / 2.0);
    assert_vec_near(rotate(q, { 1, 0, 0 }), { 0, 1, 0 }, 1e-15);
    assert_vec_near(rotate(from_axis_angle({ 0, 1, 0 }, kPi / 2.0), { 0, 0, 1 }), { 1, 0, 0 }, 1e-15);
}

TEST(dquat, product_applies_right_operand_first)
{
    const dquat rx = from_axis_angle({ 1, 0, 0 }, kPi / 2.0);
    const dquat rz = from_axis_angle({ 0, 0, 1 }, kPi / 2.0);
    const dvec3 v{ 1, 0, 0 };
    assert_vec_near(rotate(rz * rx, v), rotate(rz, rotate(rx, v)), 1e-15);
    assert_mat_near(to_dmat4(rz * rx), to_dmat4(rz) * to_dmat4(rx), 1e-15);
}

TEST(dquat, conjugate_inverts)
{
    const dquat q = normalize(dquat{ 0.1, 0.7, -0.3, 0.5 });
    const dvec3 v{ 2, -1, 4 };
    assert_vec_near(rotate(conjugate(q), rotate(q, v)), v, 1e-14);
}

TEST(dquat, normalize_zero_is_identity)
{
    const dquat q = normalize(dquat{ 0, 0, 0, 0 });
    ASSERT_EQ(q.w, 1.0);
    ASSERT_EQ(q.x, 0.0);
}

TEST(dquat, slerp_endpoints_and_midpoint)
{
    const dquat a = from_axis_angle({ 0, 1, 0 }, 0.2);
    const dquat b = from_axis_angle({ 0, 1, 0 }, 1.4);
    assert_same_rotation(slerp(a, b, 0.0), a, 1e-14);
    assert_same_rotation(slerp(a, b, 1.0), b, 1e-14);
    assert_same_rotation(slerp(a, b, 0.5), from_axis_angle({ 0, 1, 0 }, 0.8), 1e-14);
}

TEST(dquat, slerp_takes_the_shortest_path)
{
    // b is negated: the same rotation as +170 degrees, so the midpoint lies at +85 degrees and
    // not on the long way around through -95.
    const dquat a = from_axis_angle({ 0, 0, 1 }, 0.0);
    dquat b = from_axis_angle({ 0, 0, 1 }, 170.0 * kPi / 180.0);
    b = { -b.x, -b.y, -b.z, -b.w };
    assert_same_rotation(slerp(a, b, 0.5), from_axis_angle({ 0, 0, 1 }, 85.0 * kPi / 180.0), 1e-14);
}

TEST(dquat, slerp_nearly_parallel)
{
    const dquat a = from_axis_angle({ 1, 0, 0 }, 0.3);
    const dquat b = from_axis_angle({ 1, 0, 0 }, 0.3 + 1e-9);
    assert_same_rotation(slerp(a, b, 0.5), from_axis_angle({ 1, 0, 0 }, 0.3 + 5e-10), 1e-15);
    // Far enough apart to tell the weights from each other, and still on the nearly parallel path.
    const dquat c = from_axis_angle({ 1, 0, 0 }, 0.31);
    assert_same_rotation(slerp(a, c, 0.25), from_axis_angle({ 1, 0, 0 }, 0.3025), 1e-14);
}

TEST(dmat4, from_trs_is_t_r_s)
{
    const dvec3 t{ 1, -2, 3 };
    const dquat r = normalize(dquat{ 0.2, 0.4, -0.1, 0.9 });
    const dvec3 s{ 2, 0.5, -3 };
    dmat4 tm;
    tm.m[12] = t.x;
    tm.m[13] = t.y;
    tm.m[14] = t.z;
    dmat4 sm;
    sm.m[0] = s.x;
    sm.m[5] = s.y;
    sm.m[10] = s.z;
    assert_mat_near(from_trs(t, r, s), tm * to_dmat4(r) * sm, 1e-15);
    // A point is scaled, then rotated, then translated.
    const dvec3 p{ 1, 1, 1 };
    assert_vec_near(transform_point(from_trs(t, r, s), p), t + rotate(r, { 2, 0.5, -3 }), 1e-14);
    assert_vec_near(transform_direction(from_trs(t, r, s), p), rotate(r, { 2, 0.5, -3 }), 1e-14);
}

TEST(dmat4, inverse_times_matrix_is_identity)
{
    const dmat4 m = from_trs({ 100, -20, 3 }, normalize(dquat{ 0.3, -0.2, 0.6, 0.7 }), { 2, 0.25, -4 });
    const auto inv = inverse(m);
    ASSERT_TRUE(inv.has_value());
    assert_mat_near(*inv * m, dmat4{}, 1e-13);
    assert_mat_near(m * *inv, dmat4{}, 1e-13);
}

TEST(dmat4, inverse_of_projective_matrix)
{
    // A matrix with a non-trivial bottom row, so the affine shortcut would be wrong.
    dmat4 m;
    m.m = { 2, 0, 1, 0, 0, 3, 0, -1, 1, 0, 1, 0, 0, 4, 0, 2 };
    const auto inv = inverse(m);
    ASSERT_TRUE(inv.has_value());
    assert_mat_near(*inv * m, dmat4{}, 1e-14);
}

TEST(dmat4, inverse_of_singular_is_nullopt)
{
    // Scale 0 on one axis, as glTF allows for hiding a node.
    const dmat4 m = from_trs({ 1, 2, 3 }, {}, { 1, 0, 1 });
    ASSERT_FALSE(inverse(m).has_value());
    dmat4 zero;
    zero.m = {};
    ASSERT_FALSE(inverse(zero).has_value());
}

TEST(mat4, inverse_times_matrix_is_identity)
{
    const mat4 m = to_mat4(from_trs({ 1, 2, -3 }, normalize(dquat{ 0.5, 0.1, -0.3, 0.8 }), { 1.5, 2, 0.5 }));
    const auto inv = inverse(m);
    ASSERT_TRUE(inv.has_value());
    const mat4 p = *inv * m;
    for (size_t c = 0; c < 4; c++)
    {
        for (size_t r = 0; r < 4; r++)
        {
            ASSERT_NEAR(p.m[c][r], c == r ? 1.0f : 0.0f, 1e-6f);
        }
    }
    ASSERT_FALSE(inverse(mat4{}).has_value());
}

TEST(dlinalg, float_conversions)
{
    const vec3 v = to_vec3(dvec3{ 1.5, -2.25, 1e10 });
    ASSERT_EQ(v.x, 1.5f);
    ASSERT_EQ(v.y, -2.25f);
    ASSERT_EQ(v.z, 1e10f);
    dmat4 d;
    for (size_t i = 0; i < 16; i++)
    {
        d.m[i] = static_cast<double>(i);
    }
    const mat4 m = to_mat4(d);
    // Both store column-major: element (column 1, row 2) is index 6.
    ASSERT_EQ(m.m[1][2], 6.0f);
    ASSERT_EQ(m.m[3][0], 12.0f);
}

TEST(dlinalg, rotation_to_y_is_exact_for_the_six_axes)
{
    struct Case
    {
        dvec3 axis;
        dmat4 expected;
    };
    const auto rot = [](const dvec3 &axis, double radians) { return to_dmat4(from_axis_angle(axis, radians)); };
    const std::array<Case, 6> cases = { {
        { { 0, 0, 1 }, rot({ 1, 0, 0 }, -kPi / 2.0) },
        { { 0, 0, -1 }, rot({ 1, 0, 0 }, kPi / 2.0) },
        { { 1, 0, 0 }, rot({ 0, 0, 1 }, kPi / 2.0) },
        { { -1, 0, 0 }, rot({ 0, 0, 1 }, -kPi / 2.0) },
        { { 0, -1, 0 }, rot({ 1, 0, 0 }, kPi) },
        { { 0, 1, 0 }, dmat4{} },
    } };
    for (const Case &c : cases)
    {
        const dmat4 r = rotation_to_y(c.axis);
        // The named rotation, up to the rounding of sin and cos in the reference.
        assert_mat_near(r, c.expected, 1e-15);
        for (const double e : r.m)
        {
            ASSERT_TRUE(e == 0.0 || e == 1.0 || e == -1.0);
        }
        const dvec3 y = transform_direction(r, c.axis);
        ASSERT_EQ(y.x, 0.0);
        ASSERT_EQ(y.y, 1.0);
        ASSERT_EQ(y.z, 0.0);
    }
}

TEST(dlinalg, rotation_to_y_general_axis)
{
    for (const dvec3 &a : std::array<dvec3, 3>{ dvec3{ 1, 2, 3 }, dvec3{ -0.3, -0.9, 0.1 }, dvec3{ 0, -1, 1e-9 } })
    {
        const dmat4 r = rotation_to_y(normalize(a));
        assert_vec_near(transform_direction(r, normalize(a)), { 0, 1, 0 }, 1e-15);
        // A rotation: orthonormal columns, determinant +1.
        const dvec3 c0{ r.m[0], r.m[1], r.m[2] };
        const dvec3 c1{ r.m[4], r.m[5], r.m[6] };
        const dvec3 c2{ r.m[8], r.m[9], r.m[10] };
        ASSERT_NEAR(dot(cross(c0, c1), c2), 1.0, 1e-15);
        ASSERT_NEAR(dot(c0, c1), 0.0, 1e-15);
        ASSERT_NEAR(dot(c1, c2), 0.0, 1e-15);
    }
}
