#include "tests/test.h"
#include "src/math/bounds.h"
#include "src/math/dlinalg.h"

#include <cmath>
#include <numbers>

namespace
{
    void assert_vec_near(const dvec3 &a, const dvec3 &b, double eps)
    {
        ASSERT_NEAR(a.x, b.x, eps);
        ASSERT_NEAR(a.y, b.y, eps);
        ASSERT_NEAR(a.z, b.z, eps);
    }
} // namespace

TEST(dbox, empty_box)
{
    const dbox b;
    ASSERT_TRUE(b.empty);
    ASSERT_EQ(b.radius(), 0.0);
    assert_vec_near(b.center(), {}, 0.0);
    ASSERT_TRUE(transformed(b, from_trs({ 5, 5, 5 }, {}, { 1, 1, 1 })).empty);
}

TEST(dbox, extend_starts_at_the_first_point)
{
    // The first point replaces min and max rather than growing from the origin.
    dbox b;
    b.extend({ 5, 6, 7 });
    ASSERT_FALSE(b.empty);
    assert_vec_near(b.min, { 5, 6, 7 }, 0.0);
    assert_vec_near(b.max, { 5, 6, 7 }, 0.0);
    ASSERT_EQ(b.radius(), 0.0);
    b.extend({ -1, 8, 7 });
    assert_vec_near(b.min, { -1, 6, 7 }, 0.0);
    assert_vec_near(b.max, { 5, 8, 7 }, 0.0);
    assert_vec_near(b.center(), { 2, 7, 7 }, 0.0);
}

TEST(dbox, merge)
{
    dbox a;
    a.extend({ 0, 0, 0 });
    a.extend({ 1, 1, 1 });
    dbox b;
    b.extend({ -2, 0.5, 3 });
    dbox m = a;
    m.merge(b);
    assert_vec_near(m.min, { -2, 0, 0 }, 0.0);
    assert_vec_near(m.max, { 1, 1, 3 }, 0.0);
    // Merging an empty box changes nothing, and merging into one copies.
    m.merge(dbox{});
    assert_vec_near(m.min, { -2, 0, 0 }, 0.0);
    dbox e;
    e.merge(a);
    ASSERT_FALSE(e.empty);
    assert_vec_near(e.max, { 1, 1, 1 }, 0.0);
}

TEST(dbox, radius_is_half_the_diagonal)
{
    dbox b;
    b.extend({ 1, 2, 3 });
    b.extend({ 3, 5, 9 });
    ASSERT_NEAR(b.radius(), 3.5, 1e-15);
}

TEST(dbox, transformed_by_rotation)
{
    // A unit cube turned 45 degrees about Y spans sqrt(2) in X and Z.
    dbox b;
    b.extend({ -0.5, -0.5, -0.5 });
    b.extend({ 0.5, 0.5, 0.5 });
    const dmat4 m = from_trs({ 10, 0, 0 }, from_axis_angle({ 0, 1, 0 }, std::numbers::pi / 4.0), { 1, 2, 1 });
    const dbox t = transformed(b, m);
    const double h = std::sqrt(0.5);
    assert_vec_near(t.min, { 10 - h, -1, -h }, 1e-14);
    assert_vec_near(t.max, { 10 + h, 1, h }, 1e-14);
}
