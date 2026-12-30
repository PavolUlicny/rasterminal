#pragma once

// Every option's value, typed, with the defaults --help lists. Unset optionals are the states
// --help names in words: auto, none, measured, the file's default. launch.h holds the measured
// ones, some per presenter; the app decides what the rest mean on this machine.

#include "src/frame/look.h"
#include "src/math/dlinalg.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

namespace viewer
{
    // Choices below the viewer's reach, which the app translates.
    enum class Backend : uint8_t
    {
        Auto,
        Gpu,
        Cpu,
    };

    enum class Graphics : uint8_t
    {
        Auto,
        Kitty,
        Sixel,
        Blocks,
    };

    enum class ColorDepth : uint8_t
    {
        Auto,
        Truecolor,
        Palette256,
    };

    // The block characters of blocks graphics; auto: as many as the terminal is known to draw.
    enum class Glyphs : uint8_t
    {
        Auto,
        Reduced,
        Full,
    };

    enum class BenchGraphics : uint8_t
    {
        Kitty,
        KittyShm,
        Sixel,
        Blocks,
    };

    enum class View : uint8_t
    {
        Front,
        Back,
        Left,
        Right,
        Top,
        Bottom,
        Iso,
    };

    enum class SpinDirection : uint8_t
    {
        Left,
        Right,
    };

    struct PixelSize
    {
        uint32_t width = 0;
        uint32_t height = 0;
    };

    // sRGB bytes as written, not yet linearized.
    struct Rgb
    {
        uint8_t r = 0;
        uint8_t g = 0;
        uint8_t b = 0;
    };

    struct BackgroundColor
    {
        Rgb top;
        std::optional<Rgb> bottom; // set for a gradient
    };

    // A scene item or device as written: a non-negative integer is an index, anything else a name
    // (a GPU name matches as a substring).
    using ItemRef = std::variant<uint32_t, std::string>;

    // Both bounds inclusive; a single N gives MIN = MAX = N.
    struct IntegerRange
    {
        uint32_t min = 0;
        uint32_t max = 0;
    };

    enum class EnvironmentSource : uint8_t
    {
        Auto,    // the file's own image-based light, or the built-in environment without one
        Default, // the built-in environment
        None,
        File,
    };

    struct EnvironmentChoice
    {
        EnvironmentSource source = EnvironmentSource::Auto;
        std::string path; // File only
    };

    enum class AnimationSelect : uint8_t
    {
        // None, unless --play, --animation-time or an image sequence asks for one: then the first.
        Default,
        All,
        None,
        One, // `item`
    };

    struct AnimationChoice
    {
        AnimationSelect select = AnimationSelect::Default;
        ItemRef item;
    };

    // Fields follow the --help sections rather than size; a run holds one Settings.
    // NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding)
    struct Settings
    {
        // Files and modes
        std::optional<std::string> output; // "-" is stdout
        uint32_t output_fps = 30;
        PixelSize size = { 1920, 1080 }; // of the --output image
        std::string screenshot_file = "{model}_{n}.png";
        std::optional<PixelSize> screenshot_size; // unset: the view's aspect at 1080 pixels high
        scene::Axis up = scene::Axis::PosY;
        bool watch = true;
        bool input = true;
        std::optional<uint32_t> threads; // unset: the hardware threads

        // Rendering backend and terminal output
        Backend backend = Backend::Auto;
        std::optional<ItemRef> gpu; // unset: auto
        Graphics graphics = Graphics::Auto;
        ColorDepth color = ColorDepth::Auto;
        Glyphs glyphs = Glyphs::Auto;
        std::optional<IntegerRange> sixel_colors;   // unset: auto
        std::optional<uint32_t> max_fps = 60;       // unset: none
        bool max_fps_given = false;                 // the user set it, so it caps drags too
        std::optional<uint32_t> target_fps;         // unset: auto
        std::optional<IntegerRange> motion_quality; // percent; unset: auto
        bool hud = true;
        bool show_fps = false;
        std::optional<bool> fxaa;            // unset: measured
        std::optional<uint32_t> supersample; // unset: auto
        bool transparent_background = false;

        // Look
        frame::Style style = frame::Style::Pbr;
        frame::SolidLighting solid_lighting = frame::SolidLighting::Studio;
        frame::SolidColor solid_color = frame::SolidColor::Material;
        frame::Inspect inspect = frame::Inspect::None;
        bool flat_shading = false;
        bool edges = false;
        std::optional<Rgb> edge_color; // unset: measured
        bool cull = true;
        bool backface_highlight = false;
        bool textures = true;
        double smooth_angle = 60.0; // degrees
        double point_size = 3.0;    // pixels
        frame::PointShape point_shape = frame::PointShape::Circle;
        double line_width = 1.0;        // pixels
        std::optional<ItemRef> variant; // unset: the file's default

        // Lighting
        EnvironmentChoice environment;
        double environment_intensity = 1.0;
        double environment_rotation = 0.0; // degrees
        bool scene_lights = true;
        bool headlight = false;
        bool shadows = false;
        bool ground = false;
        std::optional<bool> ao; // unset: measured
        double exposure = 0.0;  // EV
        frame::ToneMapper tone_mapping = frame::ToneMapper::KhronosNeutral;
        frame::Background background = frame::Background::Gradient;
        std::optional<BackgroundColor> background_color; // unset: measured

        // Camera
        std::optional<ItemRef> camera; // unset: auto
        std::optional<View> view;      // unset: the front, tilted down
        double yaw = 0.0;              // degrees
        std::optional<double> pitch;   // degrees; unset: 0 with a view, else launch_camera's tilt
        double zoom = 1.0;
        std::optional<dvec3> camera_position;
        std::optional<dvec3> camera_target;
        std::optional<dvec3> camera_up;
        scene::Projection projection = scene::Projection::Perspective;
        double fov = 40.0; // vertical, degrees
        bool first_person = false;
        double first_person_speed = 1.0;
        bool spin = false;
        double spin_speed = 45.0; // degrees per second
        SpinDirection spin_direction = SpinDirection::Left;

        // Animation
        AnimationChoice animation;
        bool play = false;
        double animation_speed = 1.0;
        std::optional<double> animation_time; // seconds; unset: 0

        // Developer
        std::optional<uint32_t> bench; // measured frames; unset: no bench
        PixelSize bench_size = { 1920, 1080 };
        uint32_t bench_warmup = 20;
        std::optional<BenchGraphics> bench_graphics; // unset: render only
        bool bench_json = false;
        bool gpu_validation = false;
        uint32_t max_anisotropy = 8;
    };
} // namespace viewer
