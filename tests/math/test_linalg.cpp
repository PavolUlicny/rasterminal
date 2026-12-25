#include "tests/test.h"
#include "src/math/linalg.h"

// vec3

TEST(vec3, dot_product)
{
    vec3 a{ 1, 2, 3 }, b{ 4, -5, 6 };
    ASSERT_NEAR(dot(a, b), (1.0f * 4) + (2 * -5) + (3 * 6), 1e-6f);
}

TEST(vec3, cross_product_right_hand)
{
    vec3 x{ 1, 0, 0 }, y{ 0, 1, 0 };
    vec3 z = cross(x, y);
    ASSERT_NEAR(z.x, 0.0f, 1e-6f);
    ASSERT_NEAR(z.y, 0.0f, 1e-6f);
    ASSERT_NEAR(z.z, 1.0f, 1e-6f);
}

TEST(vec3, cross_anticommutative)
{
    vec3 a{ 1, 2, 3 }, b{ 4, 5, 6 };
    vec3 ab = cross(a, b);
    vec3 ba = cross(b, a);
    ASSERT_NEAR(ab.x, -3.0f, 1e-6f);
    ASSERT_NEAR(ab.y, 6.0f, 1e-6f);
    ASSERT_NEAR(ab.z, -3.0f, 1e-6f);
    ASSERT_NEAR(ab.x, -ba.x, 1e-6f);
    ASSERT_NEAR(ab.y, -ba.y, 1e-6f);
    ASSERT_NEAR(ab.z, -ba.z, 1e-6f);
}

TEST(vec3, normalize_unit_length)
{
    vec3 n = normalize(vec3{ 3, 0, 4 });
    ASSERT_NEAR(n.length(), 1.0f, 1e-6f);
    ASSERT_NEAR(n.x, 0.6f, 1e-6f);
    ASSERT_NEAR(n.z, 0.8f, 1e-6f);
}

TEST(vec3, length_pythagorean)
{
    ASSERT_NEAR(vec3(3, 4, 0).length(), 5.0f, 1e-6f);
}

// mat4

TEST(mat4, identity_times_vec_is_vec)
{
    mat4 I = mat4::identity();
    vec4 v{ 2, 3, 5, 1 };
    vec4 r = I * v;
    ASSERT_NEAR(r.x, 2.0f, 1e-6f);
    ASSERT_NEAR(r.y, 3.0f, 1e-6f);
    ASSERT_NEAR(r.z, 5.0f, 1e-6f);
    ASSERT_NEAR(r.w, 1.0f, 1e-6f);
}

TEST(mat4, default_constructor_is_zero)
{
    mat4 m;
    for (auto &c : m.m)
    {
        for (float r : c)
        {
            ASSERT_NEAR(r, 0.0f, 0.0f);
        }
    }
}

TEST(mat4, multiplication_is_associative)
{
    // (A*B)*C == A*(B*C) for any matrices: three dense ones with no special structure.
    mat4 A, B, C;
    for (int c = 0; c < 4; c++)
    {
        for (int r = 0; r < 4; r++)
        {
            A.m[c][r] = static_cast<float>((c * 4) + r + 1) * 0.1f;
            B.m[c][r] = static_cast<float>((r * 3) - c) * 0.2f;
            C.m[c][r] = (c == r ? 2.0f : 0.0f) + (static_cast<float>(c + r) * 0.05f);
        }
    }
    vec4 p{ 1.0f, 1.0f, 1.0f, 1.0f };
    vec4 lhs = (A * B) * C * p;
    vec4 rhs = A * (B * C) * p;
    ASSERT_NEAR(lhs.x, rhs.x, 1e-4f);
    ASSERT_NEAR(lhs.y, rhs.y, 1e-4f);
    ASSERT_NEAR(lhs.z, rhs.z, 1e-4f);
    ASSERT_NEAR(lhs.w, rhs.w, 1e-4f);
}

TEST(mat4, multiplication_is_noncommutative)
{
    // T translates by +x, R rotates 90 degrees about y.
    mat4 T = mat4::identity();
    T.m[3][0] = 1.0f;
    mat4 R = mat4::identity();
    R.m[0][0] = 0.0f;
    R.m[2][0] = 1.0f;
    R.m[0][2] = -1.0f;
    R.m[2][2] = 0.0f;
    vec4 origin{ 0.0f, 0.0f, 0.0f, 1.0f };
    vec4 tr = T * R * origin;
    vec4 rt = R * T * origin;
    ASSERT_NEAR(tr.x, 1.0f, 1e-6f);
    ASSERT_NEAR(tr.y, 0.0f, 1e-6f);
    ASSERT_NEAR(tr.z, 0.0f, 1e-6f);
    ASSERT_NEAR(rt.x, 0.0f, 1e-6f);
    ASSERT_NEAR(rt.y, 0.0f, 1e-6f);
    ASSERT_NEAR(rt.z, -1.0f, 1e-6f);
}

// utilities

TEST(util, clamp_bounds)
{
    ASSERT_NEAR(clamp(-5.0f, 0.0f, 10.0f), 0.0f, 0.0f);
    ASSERT_NEAR(clamp(5.0f, 0.0f, 10.0f), 5.0f, 0.0f);
    ASSERT_NEAR(clamp(15.0f, 0.0f, 10.0f), 10.0f, 0.0f);
}

TEST(util, to_radians)
{
    ASSERT_NEAR(to_radians(180.0f), 3.14159265f, 1e-5f);
    ASSERT_NEAR(to_radians(0.0f), 0.0f, 1e-6f);
}

TEST(vec3, lerp_at_t0_returns_a)
{
    vec3 a{ 1, 2, 3 }, b{ 4, 5, 6 };
    vec3 r = lerp(a, b, 0.0f);
    ASSERT_NEAR(r.x, 1.0f, 1e-6f);
    ASSERT_NEAR(r.y, 2.0f, 1e-6f);
    ASSERT_NEAR(r.z, 3.0f, 1e-6f);
}

TEST(vec3, lerp_at_t1_returns_b)
{
    vec3 a{ 1, 2, 3 }, b{ 4, 5, 6 };
    vec3 r = lerp(a, b, 1.0f);
    ASSERT_NEAR(r.x, 4.0f, 1e-6f);
    ASSERT_NEAR(r.y, 5.0f, 1e-6f);
    ASSERT_NEAR(r.z, 6.0f, 1e-6f);
}

TEST(vec3, lerp_midpoint)
{
    vec3 a{ 0, 0, 0 }, b{ 2, 4, 6 };
    vec3 r = lerp(a, b, 0.5f);
    ASSERT_NEAR(r.x, 1.0f, 1e-6f);
    ASSERT_NEAR(r.y, 2.0f, 1e-6f);
    ASSERT_NEAR(r.z, 3.0f, 1e-6f);
}

TEST(vec3, normalize_just_above_threshold)
{
    // length_sq = 1e-6, well above the 1e-16 guard; must normalize to unit.
    vec3 n = normalize(vec3{ 1e-3f, 0.0f, 0.0f });
    ASSERT_NEAR(n.length(), 1.0f, 1e-5f);
}

TEST(vec3, normalize_below_threshold_returns_zero)
{
    // length_sq is about 1e-20, below the 1e-16 guard.
    vec3 n = normalize(vec3{ 1e-10f, 0.0f, 0.0f });
    ASSERT_NEAR(n.x, 0.0f, 1e-6f);
    ASSERT_NEAR(n.y, 0.0f, 1e-6f);
    ASSERT_NEAR(n.z, 0.0f, 1e-6f);
}

TEST(vec3, cross_parallel_returns_zero)
{
    // {1,2,3} and {2,4,6} are parallel (scalar multiple); cross product is zero.
    vec3 r = cross(vec3{ 1, 2, 3 }, vec3{ 2, 4, 6 });
    ASSERT_NEAR(r.x, 0.0f, 1e-5f);
    ASSERT_NEAR(r.y, 0.0f, 1e-5f);
    ASSERT_NEAR(r.z, 0.0f, 1e-5f);
}

TEST(vec3, dot_self_is_length_sq)
{
    vec3 v{ 3.0f, 4.0f, 5.0f };
    ASSERT_NEAR(dot(v, v), v.length_sq(), 1e-5f);
}

TEST(vec3, lerp_extrapolates_past_one)
{
    vec3 a{ 0, 0, 0 }, b{ 1, 1, 1 };
    vec3 r = lerp(a, b, 2.0f);
    ASSERT_NEAR(r.x, 2.0f, 1e-6f);
    ASSERT_NEAR(r.y, 2.0f, 1e-6f);
    ASSERT_NEAR(r.z, 2.0f, 1e-6f);
}

TEST(vec3, lerp_negative_t)
{
    vec3 a{ 1, 1, 1 }, b{ 3, 3, 3 };
    vec3 r = lerp(a, b, -1.0f);
    ASSERT_NEAR(r.x, -1.0f, 1e-6f);
    ASSERT_NEAR(r.y, -1.0f, 1e-6f);
    ASSERT_NEAR(r.z, -1.0f, 1e-6f);
}

TEST(vec3, arithmetic_operators_componentwise)
{
    vec3 a{ 1.0f, 2.0f, 3.0f };
    a += vec3{ 4.0f, 5.0f, 6.0f };
    ASSERT_NEAR(a.x, 5.0f, 1e-6f);
    ASSERT_NEAR(a.y, 7.0f, 1e-6f);
    ASSERT_NEAR(a.z, 9.0f, 1e-6f);

    vec3 b{ 2.0f, 3.0f, 4.0f };
    b *= 2.0f;
    ASSERT_NEAR(b.x, 4.0f, 1e-6f);
    ASSERT_NEAR(b.y, 6.0f, 1e-6f);
    ASSERT_NEAR(b.z, 8.0f, 1e-6f);

    vec3 neg = -vec3{ 1.0f, -2.0f, 3.0f };
    ASSERT_NEAR(neg.x, -1.0f, 1e-6f);
    ASSERT_NEAR(neg.y, 2.0f, 1e-6f);
    ASSERT_NEAR(neg.z, -3.0f, 1e-6f);

    vec3 cw = vec3{ 1.0f, 2.0f, 3.0f } * vec3{ 4.0f, 5.0f, 6.0f };
    ASSERT_NEAR(cw.x, 4.0f, 1e-6f);
    ASSERT_NEAR(cw.y, 10.0f, 1e-6f);
    ASSERT_NEAR(cw.z, 18.0f, 1e-6f);

    vec3 dv = vec3{ 4.0f, 6.0f, 8.0f } / 2.0f;
    ASSERT_NEAR(dv.x, 2.0f, 1e-6f);
    ASSERT_NEAR(dv.y, 3.0f, 1e-6f);
    ASSERT_NEAR(dv.z, 4.0f, 1e-6f);
}

// vec4

TEST(vec4, perspective_divide_divides_by_w)
{
    vec4 v{ 2.0f, 4.0f, 6.0f, 2.0f };
    vec3 r = v.perspective_divide();
    ASSERT_NEAR(r.x, 1.0f, 1e-6f);
    ASSERT_NEAR(r.y, 2.0f, 1e-6f);
    ASSERT_NEAR(r.z, 3.0f, 1e-6f);
}

TEST(vec4, perspective_divide_negative_w)
{
    // Negative w is well-defined: divides all components by w.
    vec3 r = vec4{ 2.0f, 4.0f, 6.0f, -2.0f }.perspective_divide();
    ASSERT_NEAR(r.x, -1.0f, 1e-6f);
    ASSERT_NEAR(r.y, -2.0f, 1e-6f);
    ASSERT_NEAR(r.z, -3.0f, 1e-6f);
}

TEST(vec4, arithmetic_operators)
{
    vec4 a{ 1.0f, 2.0f, 3.0f, 4.0f };
    vec4 b{ 5.0f, 6.0f, 7.0f, 8.0f };
    vec4 s = a + b;
    ASSERT_NEAR(s.x, 6.0f, 1e-6f);
    ASSERT_NEAR(s.y, 8.0f, 1e-6f);
    ASSERT_NEAR(s.z, 10.0f, 1e-6f);
    ASSERT_NEAR(s.w, 12.0f, 1e-6f);

    vec4 d = b - a;
    ASSERT_NEAR(d.x, 4.0f, 1e-6f);
    ASSERT_NEAR(d.y, 4.0f, 1e-6f);
    ASSERT_NEAR(d.z, 4.0f, 1e-6f);
    ASSERT_NEAR(d.w, 4.0f, 1e-6f);

    vec4 m = a * 3.0f;
    ASSERT_NEAR(m.x, 3.0f, 1e-6f);
    ASSERT_NEAR(m.y, 6.0f, 1e-6f);
    ASSERT_NEAR(m.z, 9.0f, 1e-6f);
    ASSERT_NEAR(m.w, 12.0f, 1e-6f);
}

TEST(vec4, vec3_constructor_copies_xyz)
{
    vec3 v{ 1.0f, 2.0f, 3.0f };
    vec4 r{ v, 5.0f };
    ASSERT_NEAR(r.x, 1.0f, 1e-6f);
    ASSERT_NEAR(r.y, 2.0f, 1e-6f);
    ASSERT_NEAR(r.z, 3.0f, 1e-6f);
    ASSERT_NEAR(r.w, 5.0f, 1e-6f);
}

TEST(vec2, arithmetic_operators)
{
    vec2 a{ 3.0f, 7.0f };
    vec2 b{ 1.0f, 2.0f };

    vec2 s = a + b;
    ASSERT_NEAR(s.x, 4.0f, 1e-6f);
    ASSERT_NEAR(s.y, 9.0f, 1e-6f);

    vec2 d = a - b;
    ASSERT_NEAR(d.x, 2.0f, 1e-6f);
    ASSERT_NEAR(d.y, 5.0f, 1e-6f);

    vec2 m = a * 2.0f;
    ASSERT_NEAR(m.x, 6.0f, 1e-6f);
    ASSERT_NEAR(m.y, 14.0f, 1e-6f);

    vec2 q = a / 2.0f;
    ASSERT_NEAR(q.x, 1.5f, 1e-6f);
    ASSERT_NEAR(q.y, 3.5f, 1e-6f);
}
