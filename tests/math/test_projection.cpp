#include "tests/test.h"
#include "src/math/frustum.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"

#include <cmath>
#include <numbers>

namespace
{
    vec3 ndc(const mat4 &p, const vec3 &v)
    {
        return (p * vec4{ v, 1.0f }).perspective_divide();
    }

    // 90 degrees: tan(yfov / 2) is 1, so a view-space point at height y and depth d has NDC y of
    // y / d before the aspect.
    constexpr float kRightAngle = std::numbers::pi_v<float> / 2.0f;
} // namespace

TEST(projection, perspective_infinite_depth)
{
    const mat4 p = perspective_reverse_z(kRightAngle, 1.0f, 0.5f);
    ASSERT_NEAR(ndc(p, { 0, 0, -0.5f }).z, 1.0f, 1e-6f);
    ASSERT_NEAR(ndc(p, { 0, 0, -1.0f }).z, 0.5f, 1e-6f);
    ASSERT_NEAR(ndc(p, { 0, 0, -5e6f }).z, 1e-7f, 1e-9f);
    // Further is always smaller and never below 0.
    ASSERT_TRUE(ndc(p, { 0, 0, -1e30f }).z > 0.0f);
    ASSERT_TRUE(ndc(p, { 0, 0, -1e30f }).z < ndc(p, { 0, 0, -1e29f }).z);
}

TEST(projection, perspective_infinite_xy)
{
    // Aspect 2: the point at the right edge sits twice as far out as one at the top edge.
    const mat4 p = perspective_reverse_z(kRightAngle, 2.0f, 0.1f);
    const vec3 top = ndc(p, { 0, 3, -3 });
    ASSERT_NEAR(top.x, 0.0f, 1e-6f);
    ASSERT_NEAR(top.y, 1.0f, 1e-6f);
    const vec3 right = ndc(p, { 6, 0, -3 });
    ASSERT_NEAR(right.x, 1.0f, 1e-6f);
    ASSERT_NEAR(right.y, 0.0f, 1e-6f);
    ASSERT_NEAR(ndc(p, { 0, -1.5f, -3 }).y, -0.5f, 1e-6f);
}

TEST(projection, perspective_finite_depth)
{
    const mat4 p = perspective_reverse_z(kRightAngle, 1.5f, 0.5f, 100.0f);
    ASSERT_NEAR(ndc(p, { 0, 0, -0.5f }).z, 1.0f, 1e-6f);
    ASSERT_NEAR(ndc(p, { 0, 0, -100.0f }).z, 0.0f, 1e-6f);
    const float mid = ndc(p, { 0, 0, -10.0f }).z;
    ASSERT_TRUE(mid > 0.0f && mid < 1.0f);
    // Beyond the far plane depth goes negative and the GREATER test against 0 rejects it.
    ASSERT_TRUE(ndc(p, { 0, 0, -200.0f }).z < 0.0f);
    const vec3 corner = ndc(p, { 1.5f * 4.0f, 4.0f, -4.0f });
    ASSERT_NEAR(corner.x, 1.0f, 1e-6f);
    ASSERT_NEAR(corner.y, 1.0f, 1e-6f);
}

TEST(projection, orthographic)
{
    const mat4 p = orthographic_reverse_z(2.0f, 2.0f, 1.0f, 11.0f);
    ASSERT_NEAR(ndc(p, { 0, 0, -1 }).z, 1.0f, 1e-6f);
    ASSERT_NEAR(ndc(p, { 0, 0, -11 }).z, 0.0f, 1e-6f);
    ASSERT_NEAR(ndc(p, { 0, 0, -6 }).z, 0.5f, 1e-6f);
    // ymag is the half height; x spans ymag * aspect.
    const vec3 v = ndc(p, { 4, 2, -3 });
    ASSERT_NEAR(v.x, 1.0f, 1e-6f);
    ASSERT_NEAR(v.y, 1.0f, 1e-6f);
    // No perspective: depth does not change x or y.
    ASSERT_NEAR(ndc(p, { 4, 2, -10 }).x, 1.0f, 1e-6f);
}

TEST(projection, orthographic_negative_near)
{
    // Geometry behind the eye, down to z = 5, stays in the depth range.
    const mat4 p = orthographic_reverse_z(1.0f, 1.0f, -5.0f, 5.0f);
    ASSERT_NEAR(ndc(p, { 0, 0, 5 }).z, 1.0f, 1e-6f);
    ASSERT_NEAR(ndc(p, { 0, 0, 0 }).z, 0.5f, 1e-6f);
    ASSERT_NEAR(ndc(p, { 0, 0, -5 }).z, 0.0f, 1e-6f);
    ASSERT_NEAR(ndc(p, { 0.5f, 0.5f, 3 }).y, 0.5f, 1e-6f);
}

TEST(frustum, infinite_perspective_has_five_planes)
{
    const Frustum f = make_frustum(perspective_reverse_z(kRightAngle, 1.0f, 0.1f));
    ASSERT_EQ(f.count, 5);
    for (int i = 0; i < f.count; i++)
    {
        const vec4 &q = f.planes[static_cast<size_t>(i)];
        ASSERT_TRUE(std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w));
        ASSERT_NEAR(vec3(q.x, q.y, q.z).length(), 1.0f, 1e-6f);
    }
    // Arbitrarily far along the axis is still inside.
    ASSERT_TRUE(f.contains({ 0, 0, -1e20f }));
}

TEST(frustum, finite_projections_have_six_planes)
{
    ASSERT_EQ(make_frustum(perspective_reverse_z(kRightAngle, 1.0f, 0.1f, 10.0f)).count, 6);
    ASSERT_EQ(make_frustum(orthographic_reverse_z(1.0f, 1.0f, 0.1f, 10.0f)).count, 6);
}

TEST(frustum, points)
{
    const Frustum f = make_frustum(perspective_reverse_z(kRightAngle, 1.0f, 0.1f, 10.0f));
    ASSERT_TRUE(f.contains({ 0, 0, -1 }));
    ASSERT_TRUE(f.contains({ 0.9f, -0.9f, -1 }));
    ASSERT_FALSE(f.contains({ 1.1f, 0, -1 }));
    ASSERT_FALSE(f.contains({ 0, -1.1f, -1 }));
    ASSERT_FALSE(f.contains({ 0, 0, 1 }));      // behind the eye
    ASSERT_FALSE(f.contains({ 0, 0, -0.05f })); // in front of the near plane
    ASSERT_FALSE(f.contains({ 0, 0, -11 }));    // beyond the far plane
}

TEST(frustum, spheres)
{
    const Frustum f = make_frustum(perspective_reverse_z(kRightAngle, 1.0f, 0.1f, 10.0f));
    ASSERT_TRUE(f.intersects_sphere({ 0, 0, -5 }, 1.0f));
    // The center is outside the right plane x = -z, but the sphere reaches across it.
    ASSERT_TRUE(f.intersects_sphere({ 5.5f, 0, -5 }, 1.0f));
    ASSERT_FALSE(f.intersects_sphere({ 8, 0, -5 }, 1.0f));
    ASSERT_TRUE(f.intersects_sphere({ 0, 0, -10.5f }, 1.0f)); // straddles the far plane
    ASSERT_FALSE(f.intersects_sphere({ 0, 0, 3 }, 1.0f));
}

TEST(frustum, boxes)
{
    const mat4 view = mat4::identity();
    const Frustum f = make_frustum(perspective_reverse_z(kRightAngle, 1.0f, 0.1f, 10.0f) * view);
    ASSERT_TRUE(f.intersects_box({ -1, -1, -3 }, { 1, 1, -2 }));         // inside
    ASSERT_TRUE(f.intersects_box({ 1.5f, -1, -3 }, { 4, 1, -2 }));       // straddles the right plane
    ASSERT_TRUE(f.intersects_box({ -100, -100, -9 }, { 100, 100, -8 })); // contains the frustum's slice
    ASSERT_FALSE(f.intersects_box({ 4, -1, -3 }, { 5, 1, -2 }));         // right of it
    ASSERT_FALSE(f.intersects_box({ -1, -1, 1 }, { 1, 1, 2 }));          // behind the eye
    ASSERT_FALSE(f.intersects_box({ -1, -1, -20 }, { 1, 1, -12 }));      // beyond the far plane
}

TEST(frustum, follows_the_view)
{
    // The camera at x = 10 looking down -Z: the view matrix translates by -10.
    mat4 view = mat4::identity();
    view.m[3][0] = -10.0f;
    const Frustum f = make_frustum(perspective_reverse_z(kRightAngle, 1.0f, 0.1f) * view);
    ASSERT_TRUE(f.contains({ 10, 0, -5 }));
    ASSERT_FALSE(f.contains({ 0, 0, -5 }));
    ASSERT_TRUE(f.intersects_box({ 9, -1, -6 }, { 11, 1, -4 }));
}
