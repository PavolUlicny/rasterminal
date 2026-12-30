#pragma once

// What the viewer hands the frame module each frame. Frame sits below the viewer, so the viewer
// fills this frame-owned type instead of frame reading viewer state.

#include "src/frame/look.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <cstdint>

namespace frame
{
    inline constexpr uint32_t ALL_ANIMATIONS = UINT32_MAX - 1;

    // A free camera, computed by the viewer from its orbit or first-person state with the
    // camera math in src/math. World space, after the --up rotation.
    struct FreeCamera
    {
        scene::dvec3 position;
        scene::dquat orientation; // camera to world; the camera looks down its -Z with +Y up
        scene::Projection projection = scene::Projection::Perspective;
        double yfov = 0.6981317; // perspective, radians
        double ymag = 1.0;       // orthographic half height, world units
        double znear = 0.01;     // orbit_near or first_person_near in camera.h, by mode

        bool operator==(const FreeCamera &) const = default;
    };

    struct FrameInput
    {
        // A scene camera index, which follows its node and any animation, or NONE for `camera`.
        uint32_t scene_camera = scene::NONE;
        FreeCamera camera;

        // Which way is up in the file (--up, U); the whole scene is rotated so it points to +Y.
        scene::Axis up = scene::Axis::PosY;

        uint32_t animation = scene::NONE; // index, ALL_ANIMATIONS, or NONE for the rest pose
        double time = 0.0;                // seconds on the animation clock
        uint32_t variant = scene::NONE;   // scene variant index, NONE for the default materials

        bool scene_lights = true;
        bool headlight = false;

        Look look;

        uint32_t output_width = 0;
        uint32_t output_height = 0;
        // Width against height of the picture, or 0 for the output's own. A smaller output of the same
        // picture rounds to another one, which would move everything in it.
        double aspect = 0.0;
        uint32_t supersample = 1; // the effective factor, after the app fitted it to the backend's limits

        bool operator==(const FrameInput &) const = default;
    };
} // namespace frame
