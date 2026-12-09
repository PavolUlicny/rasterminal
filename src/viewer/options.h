#pragma once

// The options table (OPTIONS.md): one entry per option generates the command-line flag, the
// config-file key, --help, the help screen and the man page section, so they cannot disagree.

#include <cstdint>
#include <span>
#include <string_view>

namespace viewer
{
    enum class ValueKind : uint8_t
    {
        Switch,  // --x and --no-x
        Command, // takes no value and is not a setting (--help, --version, --formats, --info, --no-config)
        Integer,
        Number,
        Word,   // one of `words`
        Text,   // free text: a name, a GPU selector
        Path,   // a file, or a filename template
        Size,   // WxH
        Color,  // sRGB, #rrggbb or r,g,b; --background-color takes one or two
        Vector, // X,Y,Z
    };

    // --help sections, in OPTIONS.md order. Developer options print under their own heading.
    enum class OptionSection : uint8_t
    {
        Files,
        Output,
        Look,
        Lighting,
        Camera,
        Animation,
        Developer,
    };

    // One per table entry, in table order.
    enum class Option : uint8_t
    {
        // Files and modes
        Output,
        OutputFps,
        Size,
        Info,
        Formats,
        ScreenshotFile,
        ScreenshotSize,
        Up,
        Watch,
        Config,
        NoConfig,
        Input,
        Threads,
        Help,
        Version,
        // Rendering backend and terminal output
        Backend,
        Gpu,
        Graphics,
        Color,
        SixelColors,
        MaxFps,
        Hud,
        ShowFps,
        Fxaa,
        Supersample,
        TransparentBackground,
        // Look
        Style,
        SolidLighting,
        SolidColor,
        Inspect,
        FlatShading,
        Edges,
        EdgeColor,
        Cull,
        BackfaceHighlight,
        Textures,
        SmoothAngle,
        PointSize,
        PointShape,
        LineWidth,
        Variant,
        // Lighting
        Environment,
        EnvironmentIntensity,
        EnvironmentRotation,
        SceneLights,
        Headlight,
        Shadows,
        Ground,
        Ao,
        Exposure,
        ToneMapping,
        Background,
        BackgroundColor,
        // Camera
        Camera,
        View,
        Yaw,
        Pitch,
        Zoom,
        CameraPosition,
        CameraTarget,
        CameraUp,
        Projection,
        Fov,
        FirstPerson,
        FirstPersonSpeed,
        Spin,
        SpinSpeed,
        SpinDirection,
        // Animation
        Animation,
        Play,
        AnimationSpeed,
        AnimationTime,
        // Developer
        Bench,
        BenchSize,
        BenchWarmup,
        BenchGraphics,
        BenchJson,
        GpuValidation,
        MaxAnisotropy,
    };

    struct OptionInfo
    {
        Option option = Option::Output;
        std::string_view name; // long name without dashes; also the config key
        char short_name = 0;   // 0 when the option has none
        ValueKind kind = ValueKind::Switch;
        // Word: the allowed words. Other kinds: words accepted besides a value, such as `auto` and
        // `none`.
        std::span<const std::string_view> words;
        std::string_view default_text; // as --help shows it, "measured" values included
        std::string_view value_name;   // placeholder in --help, such as "N" or "WxH"
        std::string_view help;
        OptionSection section = OptionSection::Files;
        bool config = true; // settable from the config file; false for commands and --config itself
    };

    // Every option in OPTIONS.md order, which keeps each section together.
    [[nodiscard]] std::span<const OptionInfo> options() noexcept;
    [[nodiscard]] const OptionInfo &option_info(Option option) noexcept;
    // Exact matches only: no prefixes, and a switch's `no-` form is not an entry.
    [[nodiscard]] const OptionInfo *find_option(std::string_view long_name) noexcept;
    [[nodiscard]] const OptionInfo *find_short_option(char short_name) noexcept;
} // namespace viewer
