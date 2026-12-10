#pragma once

// What a run starts from: the launch camera, the look and the frame input, built from Settings
// and the loaded scene. The app wires these into the frame module; R returns to the camera.

#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/math/camera.h"
#include "src/platform/expected.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/viewer/settings.h"

#include <array>
#include <cstdint>
#include <string>

namespace viewer
{
    // Defaults OPTIONS.md marks as measured, until the tasks that measure them. sRGB bytes.
    // TODO(4.6): measure the background color and gradient per presenter.
    inline constexpr Rgb PROVISIONAL_BACKGROUND_COLOR = { 0x26, 0x28, 0x2c };
    inline constexpr std::array<Rgb, 2> PROVISIONAL_BACKGROUND_GRADIENT = { Rgb{ 0x48, 0x4c, 0x54 },
                                                                            Rgb{ 0x16, 0x17, 0x1a } };
    // TODO(4.7): measure FXAA's default per presenter.
    inline constexpr bool PROVISIONAL_FXAA = false;
    // TODO(4.5): measure whether AO is on by default.
    inline constexpr bool PROVISIONAL_AO = false;
    // TODO(5.2): measure the edge and wireframe color.
    inline constexpr Rgb PROVISIONAL_EDGE_COLOR = { 0xff, 0xff, 0xff };

    // The camera a run starts with. `orbit` is always set; while a scene camera is active it is
    // not shown.
    struct LaunchCamera
    {
        uint32_t scene_camera = scene::NONE; // index into the scene's cameras, or NONE
        Orbit orbit;
        scene::Projection projection = scene::Projection::Perspective;
        double yfov = 0.0; // radians
        double ymag = 1.0; // orthographic half height
        bool first_person = false;
        // The sphere the launch frames, for the near plane (PLAN 5.1) and framing again later.
        dvec3 scene_center;
        double scene_radius = 1.0;
    };

    // OPTIONS.md order: --camera (auto frames the sphere of `bounds`, which are the world bounds
    // after --up), then --view, then --yaw, --pitch and --zoom, then the exact --camera-position,
    // --camera-target (default: the framed pivot) and --camera-up (default +Y), which are world
    // coordinates after --up. A scene camera keeps its own pose and projection, so --view, --yaw,
    // --pitch, --zoom, --projection and --fov shape only the free orbit; the exact camera still
    // replaces it. `aspect` is output width over height. Fails on an unknown scene camera,
    // listing the file's cameras.
    [[nodiscard]] platform::Expected<LaunchCamera, std::string>
    launch_camera(const Settings &settings, const scene::Scene &scene, const prep::WorldBounds &bounds, double aspect);

    // The free camera of `camera`'s orbit, with the near plane of its mode.
    [[nodiscard]] frame::FreeCamera free_camera(const LaunchCamera &camera);

    // Every Settings field Look holds, the provisional defaults where Settings leaves one
    // unset. `dither` stays off: the app sets it for the outputs that dither.
    [[nodiscard]] frame::Look launch_look(const Settings &settings);

    // Whether the headlight turns on by itself (PLAN 5.4.4): with --environment none and no file
    // light other than an ambient one in use, the image would be black without it.
    [[nodiscard]] bool automatic_headlight(const Settings &settings, const scene::Scene &scene);

    // The first frame's input: camera, up axis, animation and variant resolved against the scene,
    // lights (the headlight on with --headlight or automatic_headlight), look and output size at
    // supersample 1. Fails on an unknown animation or variant, listing the file's.
    [[nodiscard]] platform::Expected<frame::FrameInput, std::string> launch_input(
        const Settings &settings,
        const scene::Scene &scene,
        const LaunchCamera &camera,
        const frame::Look &frame_look,
        uint32_t width,
        uint32_t height
    );
} // namespace viewer
