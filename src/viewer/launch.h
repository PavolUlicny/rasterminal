#pragma once

// What a run starts from: the launch camera, the look and the frame input, built from Settings
// and the loaded scene. The app wires these into the frame module; R returns to the camera.

#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/math/camera.h"
#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/viewer/settings.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace viewer
{
    // The background colors where --background-color leaves them unset, as sRGB bytes.
    struct BackgroundDefaults
    {
        Rgb color;
        std::array<Rgb, 2> gradient; // top, bottom
    };
    // Per presenter, measured by bytes per frame and by the gradient's steps after the
    // presenter's quantization. A gradient may cost at most 5% more bytes than the solid color
    // and step at most one code. Kitty and PNG output keep the full gradient.
    inline constexpr BackgroundDefaults KITTY_BACKGROUND = {
        .color = { 0x26, 0x28, 0x2c }, .gradient = { Rgb{ 0x48, 0x4c, 0x54 }, Rgb{ 0x16, 0x17, 0x1a } }
    };
    // Truecolor blocks draw a cell whose two pixels differ as a half block with two colors, three
    // times the bytes of a space, so the gradient spans six codes: a few cell rows hold a step.
    inline constexpr BackgroundDefaults BLOCKS_BACKGROUND = {
        .color = { 0x26, 0x28, 0x2c }, .gradient = { Rgb{ 0x2c, 0x2e, 0x33 }, Rgb{ 0x26, 0x28, 0x2d } }
    };
    // 256 colors step 10 codes along the gray ramp: the gradient spans four of its entries in even
    // neutral bands, and the solid color is one entry.
    inline constexpr BackgroundDefaults BLOCKS_256_BACKGROUND = {
        .color = { 0x26, 0x26, 0x26 }, .gradient = { Rgb{ 0x3a, 0x3a, 0x3a }, Rgb{ 0x1c, 0x1c, 0x1c } }
    };
    // Sixel registers hold whole percents and the palette adapts to each frame, so any gradient
    // showed bands with tint shifts: both ends take the solid color.
    inline constexpr BackgroundDefaults SIXEL_BACKGROUND = {
        .color = { 0x26, 0x28, 0x2c }, .gradient = { Rgb{ 0x26, 0x28, 0x2c }, Rgb{ 0x26, 0x28, 0x2c } }
    };

    // Ambient occlusion is off by default: at 1080p it takes the frame 1.4 to 2.3 times as long on
    // the GPU and about 1.7 times on the CPU, for a moderate change under image-based light.
    inline constexpr bool DEFAULT_AO = false;

    // What a look takes from its presenter where Settings leaves it unset.
    struct PresenterDefaults
    {
        BackgroundDefaults backgrounds;
        // Off for every presenter: at each one's auto supersample factor on either backend kind,
        // FXAA raised the error against a 256-sample render on at least 3 of 5 scenes, blurring
        // texture detail the render keeps, where the default needs it lower on 4.
        bool fxaa = false;
    };
    inline constexpr PresenterDefaults KITTY_DEFAULTS = { .backgrounds = KITTY_BACKGROUND, .fxaa = false };
    inline constexpr PresenterDefaults BLOCKS_DEFAULTS = { .backgrounds = BLOCKS_BACKGROUND, .fxaa = false };
    inline constexpr PresenterDefaults BLOCKS_256_DEFAULTS = { .backgrounds = BLOCKS_256_BACKGROUND, .fxaa = false };
    inline constexpr PresenterDefaults SIXEL_DEFAULTS = { .backgrounds = SIXEL_BACKGROUND, .fxaa = false };
    // --output's PNG file.
    inline constexpr PresenterDefaults PNG_DEFAULTS = { .backgrounds = KITTY_BACKGROUND, .fxaa = false };

    // The --edge-color defaults, sRGB bytes. Edges lie on surfaces and Wireframe lines on the
    // background, and no one color contrasts with both: white edges fade on the Solid style's light
    // surfaces (10th percentile contrast 1.14 on DamagedHelmet) and black lines on the dark default
    // background (1.17).
    inline constexpr Rgb EDGE_COLOR = { 0x00, 0x00, 0x00 };
    inline constexpr Rgb WIRE_COLOR = { 0xe0, 0xe0, 0xe0 };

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
        // The sphere the launch frames, for the near plane and framing again later.
        dvec3 scene_center;
        double scene_radius = 1.0;
    };

    // Applied in order: --camera (auto frames the sphere of `bounds`, which are the world bounds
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

    // Look::background_colors for `mode`: --background-color when given, where one color serves
    // both ends of a gradient and a solid background takes the first; else the presenter's
    // `defaults`.
    [[nodiscard]] std::array<vec3, 2> background_colors(
        const std::optional<BackgroundColor> &chosen, frame::Background mode, const BackgroundDefaults &defaults
    );

    // Every Settings field Look holds, the defaults here or the presenter's where Settings
    // leaves one unset. `dither` stays off: the app sets it for the outputs that dither. The
    // environment depends on the file, so launch_input chooses it.
    [[nodiscard]] frame::Look launch_look(const Settings &settings, const PresenterDefaults &defaults);

    // Look::environment for `scene`: the image-based light of its default scene, unless
    // --environment names another, or prep::PreparedScene::environments[0], the --environment one.
    [[nodiscard]] uint32_t launch_environment(const Settings &settings, const scene::Scene &scene);

    // Whether the headlight turns on by itself: with --environment none and no file light
    // other than an ambient one in use, the image would be black without it.
    [[nodiscard]] bool automatic_headlight(const Settings &settings, const scene::Scene &scene);

    // The first frame's input: camera, up axis, animation and variant resolved against the scene,
    // lights (the headlight on with --headlight or automatic_headlight), look with
    // launch_environment's environment, and output size at supersample 1. Fails on an unknown
    // animation or variant, listing the file's.
    [[nodiscard]] platform::Expected<frame::FrameInput, std::string> launch_input(
        const Settings &settings,
        const scene::Scene &scene,
        const LaunchCamera &camera,
        const frame::Look &frame_look,
        uint32_t width,
        uint32_t height
    );
} // namespace viewer
