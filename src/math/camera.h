#pragma once

#include "src/math/dlinalg.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

// Free-camera math. Angles are radians. World space is right-handed with +Y up; a camera looks
// down its -Z with +Y up on screen.

// Camera to world.
struct Pose
{
    dvec3 position;
    dquat orientation;
};

// The camera sits `distance` from `pivot` along the rotated +Z. Yaw 0 and pitch 0 look from +Z
// toward -Z, positive yaw moves the camera toward +X, and negative pitch puts it above the pivot.
struct Orbit
{
    dvec3 pivot;
    double distance = 1.0;
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
};

struct FirstPerson
{
    dvec3 position;
    double yaw = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
};

// Blender's numpad views.
enum class StandardView : uint8_t
{
    Front,
    Back,
    Left,
    Right,
    Top,
    Bottom,
    Iso,
};

// Ry(yaw) * Rx(pitch) * Rz(roll), shared by both camera modes so switching keeps the pose.
inline dquat camera_orientation(double yaw, double pitch, double roll) noexcept
{
    return from_axis_angle({ 0.0, 1.0, 0.0 }, yaw) * from_axis_angle({ 1.0, 0.0, 0.0 }, pitch) *
           from_axis_angle({ 0.0, 0.0, 1.0 }, roll);
}

inline double clamp_pitch(double pitch) noexcept
{
    return std::clamp(pitch, -std::numbers::pi / 2.0, std::numbers::pi / 2.0);
}

inline Pose pose(const Orbit &o) noexcept
{
    const dquat q = camera_orientation(o.yaw, o.pitch, o.roll);
    return { o.pivot + rotate(q, { 0.0, 0.0, o.distance }), q };
}

inline void orbit(Orbit &o, double dyaw, double dpitch) noexcept
{
    o.yaw += dyaw;
    o.pitch = clamp_pitch(o.pitch + dpitch);
}

// Turntable spin about the world up axis.
inline void spin(Orbit &o, double radians) noexcept
{
    o.yaw += radians;
}

// `dx` and `dy` are the cursor's motion in fractions of the viewport height, with screen y down.
// The pivot moves opposite, so the scene under the cursor follows it.
inline void pan(Orbit &o, double dx, double dy, double view_height_world) noexcept
{
    const dquat q = camera_orientation(o.yaw, o.pitch, o.roll);
    const dvec3 right = rotate(q, { 1.0, 0.0, 0.0 });
    const dvec3 up = rotate(q, { 0.0, 1.0, 0.0 });
    o.pivot = o.pivot - (right * (dx * view_height_world)) + (up * (dy * view_height_world));
}

// Scales the pivot and the eye toward `point` by 1 / factor, so `point` keeps its place on screen
// under perspective. Factor above 1 zooms in and must be positive. An orthographic caller must
// also divide its ymag by `factor`.
inline void zoom_toward(Orbit &o, const dvec3 &point, double factor) noexcept
{
    o.pivot = point + ((o.pivot - point) / factor);
    o.distance /= factor;
}

// Sets yaw, pitch and roll; the pivot and distance stay.
inline void set_view(Orbit &o, StandardView view) noexcept
{
    constexpr double pi = std::numbers::pi;
    double yaw = 0.0;
    double pitch = 0.0;
    switch (view)
    {
    case StandardView::Front:
        break;
    case StandardView::Back:
        yaw = pi;
        break;
    case StandardView::Left:
        yaw = -pi / 2.0;
        break;
    case StandardView::Right:
        yaw = pi / 2.0;
        break;
    case StandardView::Top:
        pitch = -pi / 2.0;
        break;
    case StandardView::Bottom:
        pitch = pi / 2.0;
        break;
    case StandardView::Iso:
        yaw = pi / 4.0;
        pitch = -std::atan(1.0 / std::numbers::sqrt2);
        break;
    }
    o.yaw = yaw;
    o.pitch = pitch;
    o.roll = 0.0;
}

// The camera mirrored through the pivot, keeping the screen's up direction. Roll is negated
// because the camera's right axis flips.
inline void opposite_view(Orbit &o) noexcept
{
    o.yaw += std::numbers::pi;
    o.pitch = -o.pitch;
    o.roll = -o.roll;
}

// The distance at which a sphere of `radius` fills the narrower of the two fields of view.
inline double frame_distance(double radius, double yfov, double aspect) noexcept
{
    const double xfov = 2.0 * std::atan(aspect * std::tan(yfov / 2.0));
    return radius / std::sin(std::min(yfov, xfov) / 2.0);
}

// The orthographic half height at which a sphere of `radius` fits both axes.
inline double frame_ymag(double radius, double aspect) noexcept
{
    return radius * std::max(1.0, 1.0 / aspect);
}

// The world height the viewport spans at the pivot's depth, the scale pan() takes.
inline double view_height_world(const Orbit &o, bool orthographic, double yfov, double ymag) noexcept
{
    return orthographic ? 2.0 * ymag : 2.0 * o.distance * std::tan(yfov / 2.0);
}

// The point under the cursor on the plane through the pivot facing the camera. `x` and `y` are
// the cursor's offset from the viewport center in fractions of the viewport height, screen y
// down; `view_height_world` is as pan() takes it.
inline dvec3 pivot_plane_point(const Orbit &o, double x, double y, double view_height_world) noexcept
{
    const dquat q = camera_orientation(o.yaw, o.pitch, o.roll);
    const dvec3 right = rotate(q, { 1.0, 0.0, 0.0 });
    const dvec3 up = rotate(q, { 0.0, 1.0, 0.0 });
    return o.pivot + (right * (x * view_height_world)) - (up * (y * view_height_world));
}

// How far an orthographic eye sits behind the pivot: the orbit distance, or more when the sphere
// of `center` and `radius` would reach past the near plane of orbit_near. Moving the eye along
// the view axis changes nothing else in an orthographic image.
inline double orthographic_eye_distance(const Orbit &o, const dvec3 &center, double radius) noexcept
{
    // Twice the farthest the sphere reaches from the pivot leaves that much clear in front of
    // the eye, where orbit_near takes a thousandth.
    return std::max(o.distance, 2.0 * (length(o.pivot - center) + radius));
}

// The orbit around `target` that puts the eye at `position` with screen up as close to `up` as
// the view direction allows. Looking straight up or down, yaw is 0 and roll carries the turn. Roll
// is 0 when `up` is parallel to the view direction. When position equals target the camera keeps
// yaw and pitch 0 at distance 0.
inline Orbit exact_camera(const dvec3 &position, const dvec3 &target, const dvec3 &up) noexcept
{
    Orbit o;
    o.pivot = target;
    o.distance = length(position - target);
    // The camera's +Z: (sin yaw cos pitch, -sin pitch, cos yaw cos pitch).
    const dvec3 back = normalize(position - target);
    const double horizontal = std::sqrt((back.x * back.x) + (back.z * back.z));
    o.yaw = horizontal > 1e-12 ? std::atan2(back.x, back.z) : 0.0;
    o.pitch = std::atan2(-back.y, horizontal);

    const double sy = std::sin(o.yaw);
    const double cy = std::cos(o.yaw);
    const double sp = std::sin(o.pitch);
    const double cp = std::cos(o.pitch);
    // Screen right and up at roll 0, written out so that right.y is exactly 0 and up = +Y gives
    // roll exactly 0. Both are perpendicular to the view direction, so `up` needs no projection.
    const dvec3 right{ cy, 0.0, -sy };
    const dvec3 screen_up{ sy * sp, cp, cy * sp };
    const double along_right = dot(up, right);
    const double along_up = dot(up, screen_up);
    if (std::hypot(along_right, along_up) <= 1e-12 * length(up))
    {
        return o;
    }
    // Roll turns screen up to -sin(roll) * right + cos(roll) * screen_up.
    o.roll = std::atan2(-along_right, along_up);
    return o;
}

// PLAN 5.1: the near plane follows the pivot distance, floored by the scene size.
inline double orbit_near(double distance, double scene_radius) noexcept
{
    return std::max(0.001 * distance, 1e-5 * scene_radius);
}

inline double first_person_near(double scene_radius) noexcept
{
    return 1e-4 * scene_radius;
}

inline Pose pose(const FirstPerson &f) noexcept
{
    return { f.position, camera_orientation(f.yaw, f.pitch, f.roll) };
}

inline void look(FirstPerson &f, double dyaw, double dpitch) noexcept
{
    f.yaw += dyaw;
    f.pitch = clamp_pitch(f.pitch + dpitch);
}

// `delta.x` moves along the camera's right, `delta.y` along world +Y and `delta.z` along the view
// direction, pitch included.
inline void move(FirstPerson &f, const dvec3 &delta) noexcept
{
    const dquat q = camera_orientation(f.yaw, f.pitch, f.roll);
    const dvec3 right = rotate(q, { 1.0, 0.0, 0.0 });
    const dvec3 forward = rotate(q, { 0.0, 0.0, -1.0 });
    f.position = f.position + (right * delta.x) + dvec3{ 0.0, delta.y, 0.0 } + (forward * delta.z);
}

inline FirstPerson to_first_person(const Orbit &o) noexcept
{
    return { pose(o).position, o.yaw, o.pitch, o.roll };
}

// The pivot goes `distance` ahead of the eye.
inline Orbit to_orbit(const FirstPerson &f, double distance) noexcept
{
    const dvec3 forward = rotate(camera_orientation(f.yaw, f.pitch, f.roll), { 0.0, 0.0, -1.0 });
    return { f.position + (forward * distance), distance, f.yaw, f.pitch, f.roll };
}
