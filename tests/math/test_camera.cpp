#include "tests/math_helpers.h"
#include "tests/test.h"
#include "src/math/camera.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"

#include <array>
#include <cmath>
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

    dvec3 forward(const Pose &p)
    {
        return rotate(p.orientation, { 0, 0, -1 });
    }

    dvec3 screen_up(const Pose &p)
    {
        return rotate(p.orientation, { 0, 1, 0 });
    }

    void assert_pose_near(const Pose &a, const Pose &b, double eps)
    {
        assert_vec_near(a.position, b.position, eps);
        assert_vec_near(forward(a), forward(b), eps);
        assert_vec_near(screen_up(a), screen_up(b), eps);
    }

    // NDC of a world point seen from `pose` through `projection`, with the world translated so
    // the eye is at the origin as the renderer does.
    vec3 project(const Pose &pose, const mat4 &projection, const dvec3 &world)
    {
        const dvec3 view = rotate(conjugate(pose.orientation), world - pose.position);
        return perspective_divide(projection * vec4{ to_vec3(view), 1.0f });
    }

    Orbit sample_orbit()
    {
        return { { 1, 2, -3 }, 7.0, 0.4, -0.3, 0.0 };
    }
} // namespace

TEST(camera, default_orbit_looks_down_negative_z)
{
    const Pose p = pose(Orbit{ { 1, 2, 3 }, 5.0 });
    assert_vec_near(p.position, { 1, 2, 8 }, 1e-15);
    assert_vec_near(forward(p), { 0, 0, -1 }, 1e-15);
    assert_vec_near(screen_up(p), { 0, 1, 0 }, 1e-15);
}

TEST(camera, negative_pitch_is_above_the_pivot)
{
    Orbit o{ {}, 10.0 };
    o.pitch = -17.2 * kPi / 180.0;
    const Pose p = pose(o);
    ASSERT_TRUE(p.position.y > 0.0);
    ASSERT_TRUE(forward(p).y < 0.0);
    ASSERT_NEAR(length(p.position), 10.0, 1e-13);
}

TEST(camera, standard_views)
{
    struct Case
    {
        StandardView view = StandardView::Front;
        dvec3 position; // unit distance from the origin
        dvec3 up;
    };
    const double s = std::numbers::inv_sqrt3;
    // Iso: screen up is world +Y made perpendicular to the view direction (1, 1, 1).
    const dvec3 iso_up = normalize(dvec3{ -1, 2, -1 });
    const std::array<Case, 7> cases = { {
        { StandardView::Front, { 0, 0, 1 }, { 0, 1, 0 } },
        { StandardView::Back, { 0, 0, -1 }, { 0, 1, 0 } },
        { StandardView::Right, { 1, 0, 0 }, { 0, 1, 0 } },
        { StandardView::Left, { -1, 0, 0 }, { 0, 1, 0 } },
        { StandardView::Top, { 0, 1, 0 }, { 0, 0, -1 } },
        { StandardView::Bottom, { 0, -1, 0 }, { 0, 0, 1 } },
        { StandardView::Iso, { s, s, s }, iso_up },
    } };
    for (const Case &c : cases)
    {
        // Start from a rolled, pitched orbit: set_view replaces all three angles.
        Orbit o{ {}, 1.0, 1.0, 0.5, 0.3 };
        set_view(o, c.view);
        ASSERT_EQ(o.roll, 0.0);
        ASSERT_EQ(o.distance, 1.0);
        const Pose p = pose(o);
        assert_vec_near(p.position, c.position, 1e-15);
        assert_vec_near(forward(p), -c.position, 1e-15);
        assert_vec_near(screen_up(p), c.up, 1e-15);
    }
}

TEST(camera, set_view_keeps_pivot_and_distance)
{
    Orbit o{ { 4, 5, 6 }, 3.0 };
    set_view(o, StandardView::Right);
    assert_vec_near(pose(o).position, { 7, 5, 6 }, 1e-14);
}

TEST(camera, opposite_view)
{
    // Front -> back, right -> left, top -> bottom; in general the eye mirrors through the pivot
    // and screen up stays.
    for (const StandardView v : { StandardView::Front, StandardView::Right, StandardView::Top, StandardView::Iso })
    {
        Orbit o{ { 1, 1, 1 }, 2.0 };
        set_view(o, v);
        const Pose before = pose(o);
        opposite_view(o);
        const Pose after = pose(o);
        assert_vec_near(after.position - o.pivot, -(before.position - o.pivot), 1e-14);
        assert_vec_near(screen_up(after), screen_up(before), 1e-15);
    }
    Orbit rolled = sample_orbit();
    rolled.roll = 0.7;
    const Pose before = pose(rolled);
    opposite_view(rolled);
    const Pose after = pose(rolled);
    assert_vec_near(forward(after), -forward(before), 1e-14);
    assert_vec_near(screen_up(after), screen_up(before), 1e-14);
    // Twice returns to the start.
    opposite_view(rolled);
    assert_pose_near(pose(rolled), before, 1e-14);
}

TEST(camera, orbit_clamps_pitch)
{
    Orbit o;
    orbit(o, 0.25, -10.0);
    ASSERT_EQ(o.pitch, -kPi / 2.0);
    ASSERT_EQ(o.yaw, 0.25);
    orbit(o, 0.0, 20.0);
    ASSERT_EQ(o.pitch, kPi / 2.0);
    orbit(o, 0.0, -0.5);
    ASSERT_NEAR(o.pitch, (kPi / 2.0) - 0.5, 1e-15);
}

TEST(camera, spin_changes_only_yaw)
{
    Orbit o = sample_orbit();
    const Orbit before = o;
    for (int i = 0; i < 100; i++)
    {
        spin(o, 0.1);
    }
    ASSERT_NEAR(o.yaw, before.yaw + 10.0, 1e-12);
    ASSERT_EQ(o.pitch, before.pitch);
    ASSERT_EQ(o.roll, before.roll);
    ASSERT_EQ(o.distance, before.distance);
    // Turntable: the eye keeps its height above the pivot.
    ASSERT_NEAR(pose(o).position.y, pose(before).position.y, 1e-13);
}

TEST(camera, zoom_keeps_the_point_on_screen)
{
    const mat4 projection = perspective_reverse_z(0.7f, 1.6f, 0.01f);
    const Orbit start = sample_orbit();
    const Pose p0 = pose(start);
    // A visible point off the pivot, along a ray from the eye that is not the view axis.
    const dvec3 point = p0.position + (rotate(p0.orientation, normalize(dvec3{ 0.2, -0.1, -1 })) * 4.0);
    const vec3 before = project(p0, projection, point);
    for (const double factor : { 1.25, 0.8, 3.0 })
    {
        Orbit o = start;
        zoom_toward(o, point, factor);
        ASSERT_NEAR(o.distance, start.distance / factor, 1e-13);
        const vec3 after = project(pose(o), projection, point);
        ASSERT_NEAR(after.x, before.x, 1e-5f);
        ASSERT_NEAR(after.y, before.y, 1e-5f);
        // The eye moved toward the point by the factor.
        ASSERT_NEAR(length(pose(o).position - point), 4.0 / factor, 1e-12);
    }
}

TEST(camera, pan_moves_the_pivot_in_the_view_plane)
{
    const double yfov = 0.8;
    const Orbit start = sample_orbit();
    const Pose p0 = pose(start);
    const double h = view_height_world(start, false, yfov, 0.0);
    ASSERT_NEAR(h, 2.0 * start.distance * std::tan(yfov / 2.0), 1e-14);
    Orbit o = start;
    pan(o, 0.25, -0.5, h);
    const dvec3 moved = o.pivot - start.pivot;
    ASSERT_NEAR(dot(moved, forward(p0)), 0.0, 1e-13);
    // The scene follows the cursor: right on screen moves the camera left, and up on screen
    // (negative dy) moves it down.
    assert_vec_near(moved, (rotate(p0.orientation, { -1, 0, 0 }) * (0.25 * h)) + (screen_up(p0) * (-0.5 * h)), 1e-13);
    ASSERT_EQ(o.distance, start.distance);
    // A point at the pivot's depth moves with the cursor by exactly the fraction of the viewport.
    const mat4 projection = perspective_reverse_z(static_cast<float>(yfov), 1.0f, 0.01f);
    const vec3 before = project(p0, projection, start.pivot);
    const vec3 after = project(pose(o), projection, start.pivot);
    ASSERT_NEAR(after.x - before.x, 2.0f * 0.25f, 1e-5f); // NDC spans 2 per viewport height
    ASSERT_NEAR(after.y - before.y, 2.0f * 0.5f, 1e-5f);  // NDC y points up, screen y down
    ASSERT_EQ(view_height_world(start, true, yfov, 3.0), 6.0);
}

TEST(camera, framing_fits_the_sphere)
{
    const double radius = 2.5;
    const dvec3 center{ 1, -1, 2 };
    const double yfov = 40.0 * kPi / 180.0;
    for (const double aspect : { 0.5, 1.0, 2.0 })
    {
        for (const bool orthographic : { false, true })
        {
            Orbit o{ center, 1.0, 0.3, -0.2, 0.0 };
            mat4 projection;
            if (orthographic)
            {
                o.distance = 2.0 * radius;
                projection = orthographic_reverse_z(
                    static_cast<float>(frame_ymag(radius, aspect)), static_cast<float>(aspect), 0.1f, 100.0f
                );
            }
            else
            {
                o.distance = frame_distance(radius, yfov, aspect);
                projection = perspective_reverse_z(static_cast<float>(yfov), static_cast<float>(aspect), 0.01f);
            }
            const Pose p = pose(o);
            // Every point of the sphere lies within NDC, and some point touches the edge.
            double extent = 0.0;
            for (int i = 0; i <= 64; i++)
            {
                for (int j = 0; j < 128; j++)
                {
                    const double theta = kPi * i / 64.0;
                    const double phi = 2.0 * kPi * j / 128.0;
                    const dvec3 d{ std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) };
                    const vec3 v = project(p, projection, center + (d * radius));
                    extent = std::fmax(extent, std::fmax(std::fabs(v.x), std::fabs(v.y)));
                }
            }
            ASSERT_TRUE(extent <= 1.0 + 1e-5);
            ASSERT_TRUE(extent > 0.99);
        }
    }
}

TEST(camera, frame_distance_formula)
{
    // Square aspect: both fields of view are yfov, so the sphere's angular radius is yfov / 2.
    ASSERT_NEAR(frame_distance(1.0, kPi / 2.0, 1.0), std::sqrt(2.0), 1e-14);
    // Narrow aspect: the horizontal field of view limits.
    const double xfov = 2.0 * std::atan(0.5 * std::tan(kPi / 4.0));
    ASSERT_NEAR(frame_distance(1.0, kPi / 2.0, 0.5), 1.0 / std::sin(xfov / 2.0), 1e-14);
    ASSERT_EQ(frame_ymag(3.0, 2.0), 3.0);
    ASSERT_EQ(frame_ymag(3.0, 0.5), 6.0);
}

TEST(camera, exact_camera_round_trips)
{
    struct Case
    {
        dvec3 position;
        dvec3 target;
        dvec3 up;
    };
    const std::array<Case, 7> cases = { {
        { { 0, 0, 5 }, { 0, 0, 0 }, { 0, 1, 0 } },
        { { 3, 4, 5 }, { 1, 1, 1 }, { 0, 1, 0 } },
        { { -2, -6, 1 }, { 0.5, 0, -3 }, { 0, 1, 0 } },
        // Straight down and straight up: yaw 0, and roll carries the up vector.
        { { 0, 10, 0 }, { 0, 0, 0 }, { 0, 0, -1 } },
        { { 0, 10, 0 }, { 0, 0, 0 }, { 1, 0, 0 } },
        { { 2, -5, 3 }, { 2, 1, 3 }, { -1, 0, 1 } },
        // Rolled: up tilted toward the camera's right.
        { { 3, 4, 5 }, { 1, 1, 1 }, { 1, 1, 0 } },
    } };
    for (const Case &c : cases)
    {
        const Orbit o = exact_camera(c.position, c.target, c.up);
        assert_vec_near(o.pivot, c.target, 0.0);
        ASSERT_NEAR(o.distance, length(c.position - c.target), 1e-14);
        const Pose p = pose(o);
        assert_vec_near(p.position, c.position, 1e-13);
        const dvec3 dir = normalize(c.target - c.position);
        assert_vec_near(forward(p), dir, 1e-14);
        assert_vec_near(screen_up(p), normalize(c.up - (dir * dot(c.up, dir))), 1e-14);
    }
}

TEST(camera, exact_camera_degenerate_up)
{
    // Up along the view direction gives no roll, and nothing is NaN.
    const Orbit down = exact_camera({ 0, 10, 0 }, {}, { 0, 1, 0 });
    ASSERT_EQ(down.yaw, 0.0);
    ASSERT_NEAR(down.pitch, -kPi / 2.0, 1e-15);
    ASSERT_EQ(down.roll, 0.0);
    const Pose p = pose(down);
    assert_vec_near(forward(p), { 0, -1, 0 }, 1e-15);
    // Position equal to target.
    const Orbit same = exact_camera({ 1, 2, 3 }, { 1, 2, 3 }, { 0, 1, 0 });
    ASSERT_EQ(same.distance, 0.0);
    ASSERT_TRUE(std::isfinite(same.yaw) && std::isfinite(same.pitch) && std::isfinite(same.roll));
}

TEST(camera, up_y_gives_no_roll)
{
    const Orbit o = exact_camera({ 3, -4, 5 }, { 1, 1, 1 }, { 0, 2, 0 });
    ASSERT_EQ(o.roll, 0.0);
}

TEST(camera, near_planes)
{
    ASSERT_NEAR(orbit_near(10.0, 100.0), 0.01, 1e-17);
    ASSERT_NEAR(orbit_near(0.01, 100.0), 1e-3, 1e-18);
    ASSERT_NEAR(first_person_near(100.0), 0.01, 1e-17);
}

// The point projects to the cursor's place in NDC, which spans 2 per viewport height.
TEST(camera, pivot_plane_point_lies_under_the_cursor)
{
    const double yfov = 0.8;
    const Orbit o = sample_orbit();
    const Pose p = pose(o);
    const double h = view_height_world(o, false, yfov, 0.0);
    const dvec3 point = pivot_plane_point(o, 0.3, -0.2, h);
    ASSERT_NEAR(dot(point - o.pivot, forward(p)), 0.0, 1e-13);
    const vec3 ndc = project(p, perspective_reverse_z(static_cast<float>(yfov), 1.0f, 0.01f), point);
    ASSERT_NEAR(ndc.x, 0.6f, 1e-5f);
    ASSERT_NEAR(ndc.y, 0.4f, 1e-5f);
    assert_vec_near(pivot_plane_point(o, 0.0, 0.0, h), o.pivot, 1e-15);
}

// Every point of the sphere lies farther along the view axis than the near plane.
TEST(camera, orthographic_eye_clears_the_sphere)
{
    const dvec3 center{ 1, -1, 2 };
    const double radius = 3.0;
    Orbit o = sample_orbit();
    o.pivot = center + dvec3{ 0.5, 0.0, 0.0 };
    o.distance = 0.01;
    const double d = orthographic_eye_distance(o, center, radius);
    const double nearest = d - (length(o.pivot - center) + radius);
    ASSERT_TRUE(nearest > orbit_near(d, radius));
    // A distance already clear of the sphere stays.
    o.distance = 100.0;
    ASSERT_NEAR(orthographic_eye_distance(o, center, radius), 100.0, 1e-12);
}

TEST(camera, first_person_round_trip)
{
    Orbit o = sample_orbit();
    o.roll = 0.2;
    const FirstPerson f = to_first_person(o);
    assert_pose_near(pose(f), pose(o), 1e-14);
    const Orbit back = to_orbit(f, o.distance);
    assert_pose_near(pose(back), pose(o), 1e-14);
    assert_vec_near(back.pivot, o.pivot, 1e-13);
    // A different distance keeps the pose and moves only the pivot.
    const Orbit near = to_orbit(f, 2.0);
    assert_pose_near(pose(near), pose(o), 1e-14);
    ASSERT_NEAR(length(near.pivot - f.position), 2.0, 1e-14);
}

TEST(camera, first_person_look_and_move)
{
    FirstPerson f{ { 1, 2, 3 } };
    look(f, kPi / 2.0, -10.0);
    ASSERT_EQ(f.pitch, -kPi / 2.0);
    look(f, 0.0, kPi / 2.0);
    ASSERT_NEAR(f.pitch, 0.0, 1e-15);
    // Yaw +90 degrees: forward is -X and right is -Z.
    move(f, { 1, 2, 3 });
    assert_vec_near(f.position, dvec3{ 1, 2, 3 } + dvec3{ 0, 0, -1 } + dvec3{ 0, 2, 0 } + dvec3{ -3, 0, 0 }, 1e-14);
    // Pitched down, forward moves down too; y stays world up.
    FirstPerson g{};
    g.pitch = -kPi / 4.0;
    move(g, { 0, 1, std::numbers::sqrt2 });
    assert_vec_near(g.position, { 0, 0, -1 }, 1e-14);
}
