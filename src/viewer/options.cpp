#include "src/viewer/options.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string_view>

namespace viewer
{
    namespace
    {
        using namespace std::string_view_literals;

        // Word lists follow the order of the enums they select (settings.h, frame/look.h), except
        // --up, whose words map through a table in the parser.
        constexpr std::array UP_WORDS = { "+y"sv, "-y"sv, "+x"sv, "-x"sv, "+z"sv, "-z"sv };
        constexpr std::array BACKEND_WORDS = { "auto"sv, "gpu"sv, "cpu"sv };
        constexpr std::array GRAPHICS_WORDS = { "auto"sv, "kitty"sv, "sixel"sv, "blocks"sv };
        constexpr std::array COLOR_WORDS = { "auto"sv, "truecolor"sv, "256"sv };
        constexpr std::array GLYPHS_WORDS = { "auto"sv, "reduced"sv, "full"sv };
        constexpr std::array STYLE_WORDS = { "pbr"sv, "solid"sv, "unlit"sv, "wireframe"sv };
        constexpr std::array SOLID_LIGHTING_WORDS = { "studio"sv, "matcap"sv };
        constexpr std::array SOLID_COLOR_WORDS = { "material"sv, "neutral"sv, "random"sv };
        constexpr std::array INSPECT_WORDS = { "none"sv, "base-color"sv, "normals"sv, "uv-checker"sv };
        constexpr std::array POINT_SHAPE_WORDS = { "circle"sv, "sphere"sv };
        constexpr std::array TONE_MAPPING_WORDS = { "khronos-neutral"sv, "agx"sv, "aces"sv, "none"sv };
        constexpr std::array BACKGROUND_WORDS = { "color"sv, "gradient"sv, "environment"sv };
        constexpr std::array VIEW_WORDS = { "front"sv, "back"sv, "left"sv, "right"sv, "top"sv, "bottom"sv, "iso"sv };
        constexpr std::array PROJECTION_WORDS = { "perspective"sv, "orthographic"sv };
        constexpr std::array SPIN_DIRECTION_WORDS = { "left"sv, "right"sv };
        constexpr std::array BENCH_GRAPHICS_WORDS = { "kitty"sv, "kitty-shm"sv, "sixel"sv, "blocks"sv };

        constexpr std::array AUTO_WORD = { "auto"sv };
        constexpr std::array NONE_WORD = { "none"sv };
        constexpr std::array ANIMATION_WORDS = { "all"sv, "none"sv };
        constexpr std::array ENVIRONMENT_WORDS = { "auto"sv, "default"sv, "none"sv };

        constexpr auto FILES = OptionSection::Files;
        constexpr auto OUTPUT = OptionSection::Output;
        constexpr auto LOOK = OptionSection::Look;
        constexpr auto LIGHTING = OptionSection::Lighting;
        constexpr auto CAMERA = OptionSection::Camera;
        constexpr auto ANIMATION = OptionSection::Animation;
        constexpr auto DEVELOPER = OptionSection::Developer;

        constexpr std::array OPTIONS = {
            // Files and modes
            OptionInfo{
                .option = Option::Output,
                .name = "output",
                .short_name = 'o',
                .kind = ValueKind::Path,
                .value_name = "PATH",
                .help = "Render one image headless and exit. With -, the PNG goes to stdout. A name with {frame} "
                        "renders the animation as an image sequence. Names take the templates {model}, {n}, "
                        "{frame}, {frame:4} and {date}; {{ and }} write braces.",
                .section = FILES,
                // In a config file it would turn every launch into a headless render.
                .config = false,
            },
            OptionInfo{
                .option = Option::OutputFps,
                .name = "output-fps",
                .kind = ValueKind::Integer,
                .default_text = "30",
                .value_name = "N",
                .help = "Frames per second of an image sequence, from 1 to 1000.",
                .section = FILES,
            },
            OptionInfo{
                .option = Option::Size,
                .name = "size",
                .kind = ValueKind::Size,
                .default_text = "1920x1080",
                .value_name = "WxH",
                .help = "Size of the --output image in pixels, each side from 1 to 16384.",
                .section = FILES,
            },
            OptionInfo{
                .option = Option::Info,
                .name = "info",
                .kind = ValueKind::Command,
                .help = "Print the scene report (nodes, meshes, materials, animations, cameras, lights, warnings) "
                        "and exit.",
                .section = FILES,
                .config = false,
            },
            OptionInfo{
                .option = Option::Formats,
                .name = "formats",
                .kind = ValueKind::Command,
                .help = "List the supported formats and exit.",
                .section = FILES,
                .config = false,
            },
            OptionInfo{
                .option = Option::ScreenshotFile,
                .name = "screenshot-file",
                .kind = ValueKind::Path,
                .default_text = "{model}_{n}.png",
                .value_name = "PATH",
                .help = "Where the screenshot key saves, relative to the working directory. Takes the templates of "
                        "--output except {frame}.",
                .section = FILES,
            },
            OptionInfo{
                .option = Option::ScreenshotSize,
                .name = "screenshot-size",
                .kind = ValueKind::Size,
                .default_text = "the view's aspect at 1080 pixels high",
                .value_name = "WxH",
                .help = "Screenshot size. Screenshots render offscreen, without the HUD.",
                .section = FILES,
            },
            OptionInfo{
                .option = Option::Up,
                .name = "up",
                .kind = ValueKind::Word,
                .words = UP_WORDS,
                .default_text = "+y",
                .value_name = "AXIS",
                .help = "The scene's up axis.",
                .section = FILES,
            },
            OptionInfo{
                .option = Option::Watch,
                .name = "watch",
                .default_text = "on",
                .help = "Reload when the file changes on disk.",
                .section = FILES,
            },
            OptionInfo{
                .option = Option::Config,
                .name = "config",
                .kind = ValueKind::Path,
                .default_text = "the platform config directory",
                .value_name = "PATH",
                .help = "Config file to read.",
                .section = FILES,
                .config = false,
            },
            OptionInfo{
                .option = Option::NoConfig,
                .name = "no-config",
                .kind = ValueKind::Command,
                .help = "Ignore every config file.",
                .section = FILES,
                .config = false,
            },
            OptionInfo{
                .option = Option::Input,
                .name = "input",
                .default_text = "on",
                .help = "Take keyboard and mouse input.",
                .section = FILES,
            },
            OptionInfo{
                .option = Option::Threads,
                .name = "threads",
                .short_name = 'j',
                .kind = ValueKind::Integer,
                .default_text = "the hardware threads",
                .value_name = "N",
                .help = "CPU workers, from 1 to 1024.",
                .section = FILES,
            },
            OptionInfo{
                .option = Option::Help,
                .name = "help",
                .short_name = 'h',
                .kind = ValueKind::Command,
                .help = "Print this help and exit.",
                .section = FILES,
                .config = false,
            },
            OptionInfo{
                .option = Option::Version,
                .name = "version",
                .short_name = 'V',
                .kind = ValueKind::Command,
                .help = "Print the version and exit.",
                .section = FILES,
                .config = false,
            },

            // Rendering backend and terminal output
            OptionInfo{
                .option = Option::Backend,
                .name = "backend",
                .kind = ValueKind::Word,
                .words = BACKEND_WORDS,
                .default_text = "auto",
                .value_name = "BACKEND",
                .help = "Rendering backend. auto falls back to the CPU and says why.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::Gpu,
                .name = "gpu",
                .kind = ValueKind::Text,
                .words = AUTO_WORD,
                .default_text = "auto",
                .value_name = "GPU",
                .help = "Which GPU to use when several exist: an index into the list of devices, part of a device's "
                        "name, or metal or vulkan for the first device of that API. The list puts Metal's devices "
                        "first. auto takes the first hardware device and never a CPU-type device. With --backend auto "
                        "too, a value that names none of the devices found is an error, but finding no device at all "
                        "still falls back to the CPU. A value that matches nothing prints the list.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::Graphics,
                .name = "graphics",
                .kind = ValueKind::Word,
                .words = GRAPHICS_WORDS,
                .default_text = "auto",
                .value_name = "PROTOCOL",
                .help = "Terminal graphics protocol.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::Color,
                .name = "color",
                .kind = ValueKind::Word,
                .words = COLOR_WORDS,
                .default_text = "auto",
                .value_name = "DEPTH",
                .help = "Terminal color depth.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::Glyphs,
                .name = "glyphs",
                .kind = ValueKind::Word,
                .words = GLYPHS_WORDS,
                .default_text = "auto",
                .value_name = "SET",
                .help = "Characters that blocks graphics draws with: full for every block character from U+2580 to "
                        "U+259F but the shades, reduced for the lower and the left half, which nearly every font "
                        "has. auto takes full in terminals known to draw them all.",
                .section = OUTPUT,
            },
            // Integer, though MIN-MAX also parses: the kind only shapes help and config, and the
            // parser reads this value itself. The same goes for motion-quality.
            OptionInfo{
                .option = Option::SixelColors,
                .name = "sixel-colors",
                .kind = ValueKind::Integer,
                .words = AUTO_WORD,
                .default_text = "auto",
                .value_name = "N|MIN-MAX",
                .help = "Sixel palette size: auto, N colors, or an adaptive range MIN-MAX, each from 2 to 256.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::MaxFps,
                .name = "max-fps",
                .kind = ValueKind::Integer,
                .words = NONE_WORD,
                .default_text = "60",
                .value_name = "N",
                .help = "Frame rate limit, from 1 to 1000, or none.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::TargetFps,
                .name = "target-fps",
                .kind = ValueKind::Integer,
                .words = AUTO_WORD,
                .default_text = "auto",
                .value_name = "N",
                .help = "Frame rate to hold by lowering the quality of moving frames: auto, or from 1 to 1000. A "
                        "target above --max-fps raises that limit.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::MotionQuality,
                .name = "motion-quality",
                .kind = ValueKind::Integer,
                .words = AUTO_WORD,
                .default_text = "auto",
                .value_name = "N|MIN-MAX",
                .help = "Quality of moving frames in percent: auto, N, or a range MIN-MAX, each from 1 to 100. auto is "
                        "3-100. At 100 they stay sharp and the frame rate falls instead.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::Hud,
                .name = "hud",
                .default_text = "on",
                .help = "Show the HUD, the status line at the bottom.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::ShowFps,
                .name = "show-fps",
                .default_text = "off",
                .help = "Show frames per second in the HUD, and the quality of moving frames while it is lowered.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::Fxaa,
                .name = "fxaa",
                .default_text = "off",
                .help = "Smooth edges with FXAA.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::Supersample,
                .name = "supersample",
                .kind = ValueKind::Integer,
                .words = AUTO_WORD,
                .default_text = "auto",
                .value_name = "N",
                .help = "Render at N times the output size, then downsample: 1 to 4, or auto, the largest factor "
                        "whose samples per frame fit the budget measured for this terminal output and backend. With "
                        "--output, auto is 4 unless the GPU cannot render that large. For blocks graphics the output "
                        "has 2x4 pixels in a cell, and N above 2 changes nothing.",
                .section = OUTPUT,
            },
            OptionInfo{
                .option = Option::TransparentBackground,
                .name = "transparent-background",
                .default_text = "off",
                .help = "Leave the background transparent in PNG output and kitty graphics.",
                .section = OUTPUT,
            },

            // Look
            OptionInfo{
                .option = Option::Style,
                .name = "style",
                .kind = ValueKind::Word,
                .words = STYLE_WORDS,
                .default_text = "pbr",
                .value_name = "STYLE",
                .help = "How surfaces are drawn.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::SolidLighting,
                .name = "solid-lighting",
                .kind = ValueKind::Word,
                .words = SOLID_LIGHTING_WORDS,
                .default_text = "studio",
                .value_name = "LIGHTING",
                .help = "Lighting of the solid style.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::SolidColor,
                .name = "solid-color",
                .kind = ValueKind::Word,
                .words = SOLID_COLOR_WORDS,
                .default_text = "material",
                .value_name = "SOURCE",
                .help = "Surface color of the solid style.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::Inspect,
                .name = "inspect",
                .kind = ValueKind::Word,
                .words = INSPECT_WORDS,
                .default_text = "none",
                .value_name = "VIEW",
                .help = "Inspection view.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::FlatShading,
                .name = "flat-shading",
                .default_text = "off",
                .help = "Faceted normals.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::Edges,
                .name = "edges",
                .default_text = "off",
                .help = "Draw edges over the style.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::EdgeColor,
                .name = "edge-color",
                .kind = ValueKind::Color,
                .default_text = "#000000, #e0e0e0 for the wireframe style",
                .value_name = "COLOR",
                .help = "Color of edges and of the wireframe style's lines, as #rrggbb or r,g,b.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::Cull,
                .name = "cull",
                .default_text = "on",
                .help = "Cull back faces of single-sided materials, as glTF specifies. Formats that do not state "
                        "sidedness (OBJ, STL, most Assimp formats) count as double-sided, so open meshes keep their "
                        "back faces. --no-cull never culls.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::BackfaceHighlight,
                .name = "backface-highlight",
                .default_text = "off",
                .help = "Highlight back faces, whatever --cull says.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::Textures,
                .name = "textures",
                .default_text = "on",
                .help = "Draw textures.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::SmoothAngle,
                .name = "smooth-angle",
                .kind = ValueKind::Number,
                .default_text = "60",
                .value_name = "DEGREES",
                .help = "Crease angle for generated normals, from 0 to 180.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::PointSize,
                .name = "point-size",
                .kind = ValueKind::Number,
                .default_text = "3",
                .value_name = "PIXELS",
                .help = "Point size, above 0 and at most 64.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::PointShape,
                .name = "point-shape",
                .kind = ValueKind::Word,
                .words = POINT_SHAPE_WORDS,
                .default_text = "circle",
                .value_name = "SHAPE",
                .help = "Flat discs, or shaded spheres that write sphere depth.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::LineWidth,
                .name = "line-width",
                .kind = ValueKind::Number,
                .default_text = "1",
                .value_name = "PIXELS",
                .help = "Line width, above 0 and at most 16.",
                .section = LOOK,
            },
            OptionInfo{
                .option = Option::Variant,
                .name = "variant",
                .kind = ValueKind::Text,
                .default_text = "the file's default",
                .value_name = "VARIANT",
                .help = "Material variant, by name or index.",
                .section = LOOK,
            },

            // Lighting
            OptionInfo{
                .option = Option::Environment,
                .name = "environment",
                .kind = ValueKind::Path,
                .words = ENVIRONMENT_WORDS,
                .default_text = "auto",
                .value_name = "PATH",
                .help = "Environment light: auto uses the file's own if it has one and the built-in one otherwise, "
                        "default is the built-in one, none turns it off. A path loads an equirectangular image in a "
                        "format --formats lists.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::EnvironmentIntensity,
                .name = "environment-intensity",
                .kind = ValueKind::Number,
                .default_text = "1",
                .value_name = "FACTOR",
                .help = "Environment brightness, from 0 to 1000000.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::EnvironmentRotation,
                .name = "environment-rotation",
                .kind = ValueKind::Number,
                .default_text = "0",
                .value_name = "DEGREES",
                .help = "Environment rotation around the up axis.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::SceneLights,
                .name = "scene-lights",
                .default_text = "on",
                .help = "Use the file's own lights.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::Headlight,
                .name = "headlight",
                .default_text = "off",
                .help =
                    "Light from the camera. With --environment none it starts on if the scene has no light of its own.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::Shadows,
                .name = "shadows",
                .default_text = "off",
                .help = "Cast shadows.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::Ground,
                .name = "ground",
                .default_text = "off",
                .help = "Catch shadows on a ground under the model. Needs --shadows.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::Ao,
                .name = "ao",
                .default_text = "off",
                .help = "Screen-space ambient occlusion.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::Exposure,
                .name = "exposure",
                .kind = ValueKind::Number,
                .default_text = "0",
                .value_name = "EV",
                .help = "Exposure in EV, from -32 to 32.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::ToneMapping,
                .name = "tone-mapping",
                .kind = ValueKind::Word,
                .words = TONE_MAPPING_WORDS,
                .default_text = "khronos-neutral",
                .value_name = "OPERATOR",
                .help = "Tone mapping operator.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::Background,
                .name = "background",
                .kind = ValueKind::Word,
                .words = BACKGROUND_WORDS,
                .default_text = "gradient",
                .value_name = "FILL",
                .help = "What fills the background.",
                .section = LIGHTING,
            },
            OptionInfo{
                .option = Option::BackgroundColor,
                .name = "background-color",
                .kind = ValueKind::Color,
                .default_text = "a dark gray that suits --graphics",
                .value_name = "COLOR[/COLOR]",
                .help = "Background color as #rrggbb or r,g,b. Two colors separated by / make a gradient, top then "
                        "bottom.",
                .section = LIGHTING,
            },

            // Camera
            OptionInfo{
                .option = Option::Camera,
                .name = "camera",
                .kind = ValueKind::Text,
                .words = AUTO_WORD,
                .default_text = "auto",
                .value_name = "CAMERA",
                .help = "auto frames the model; a name or index picks a scene camera, which keeps its own view and "
                        "projection whatever --view, --yaw, --pitch, --zoom, --projection and --fov say.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::View,
                .name = "view",
                .kind = ValueKind::Word,
                .words = VIEW_WORDS,
                .default_text = "front",
                .value_name = "VIEW",
                .help = "Standard view.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::Yaw,
                .name = "yaw",
                .kind = ValueKind::Number,
                .default_text = "0",
                .value_name = "DEGREES",
                .help = "Turn around the up axis, applied after --view.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::Pitch,
                .name = "pitch",
                .kind = ValueKind::Number,
                .default_text = "0 with --view, else -17.2",
                .value_name = "DEGREES",
                .help = "Tilt up or down, applied after --view. Negative looks down on the model.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::Zoom,
                .name = "zoom",
                .kind = ValueKind::Number,
                .default_text = "1",
                .value_name = "FACTOR",
                .help = "Zoom, above 0, applied after --view.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::CameraPosition,
                .name = "camera-position",
                .kind = ValueKind::Vector,
                .value_name = "X,Y,Z",
                .help = "Exact camera position, applied after all of the above.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::CameraTarget,
                .name = "camera-target",
                .kind = ValueKind::Vector,
                .value_name = "X,Y,Z",
                .help = "Point the exact camera looks at. Needs --camera-position.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::CameraUp,
                .name = "camera-up",
                .kind = ValueKind::Vector,
                .value_name = "X,Y,Z",
                .help = "Up direction of the exact camera. Needs --camera-position.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::Projection,
                .name = "projection",
                .kind = ValueKind::Word,
                .words = PROJECTION_WORDS,
                .default_text = "perspective",
                .value_name = "PROJECTION",
                .help = "Camera projection.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::Fov,
                .name = "fov",
                .kind = ValueKind::Number,
                .default_text = "40",
                .value_name = "DEGREES",
                .help = "Vertical field of view, from 1 to 179.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::FirstPerson,
                .name = "first-person",
                .default_text = "off",
                .help = "Start in first-person mode.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::FirstPersonSpeed,
                .name = "first-person-speed",
                .kind = ValueKind::Number,
                .default_text = "1",
                .value_name = "FACTOR",
                .help = "First-person movement speed, above 0.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::Spin,
                .name = "spin",
                .default_text = "off",
                .help = "Turn the model like a turntable.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::SpinSpeed,
                .name = "spin-speed",
                .kind = ValueKind::Number,
                .default_text = "45",
                .value_name = "DEGREES",
                .help = "Spin speed in degrees per second, 0 or more.",
                .section = CAMERA,
            },
            OptionInfo{
                .option = Option::SpinDirection,
                .name = "spin-direction",
                .kind = ValueKind::Word,
                .words = SPIN_DIRECTION_WORDS,
                .default_text = "left",
                .value_name = "DIRECTION",
                .help = "Spin direction.",
                .section = CAMERA,
            },

            // Animation
            OptionInfo{
                .option = Option::Animation,
                .name = "animation",
                .kind = ValueKind::Text,
                .words = ANIMATION_WORDS,
                .default_text = "none, or the first with --play, --animation-time or an image sequence",
                .value_name = "ANIMATION",
                .help = "Animation to show: a name, an index, all or none. None keeps the file's own pose.",
                .section = ANIMATION,
            },
            OptionInfo{
                .option = Option::Play,
                .name = "play",
                .default_text = "off",
                .help = "Start playing.",
                .section = ANIMATION,
            },
            OptionInfo{
                .option = Option::AnimationSpeed,
                .name = "animation-speed",
                .kind = ValueKind::Number,
                .default_text = "1",
                .value_name = "FACTOR",
                .help = "Playback speed. Negative plays backward.",
                .section = ANIMATION,
            },
            OptionInfo{
                .option = Option::AnimationTime,
                .name = "animation-time",
                .kind = ValueKind::Number,
                .default_text = "0",
                .value_name = "SECONDS",
                .help = "Start time, 0 or more. With --output, the frame rendered, or the first of a sequence.",
                .section = ANIMATION,
            },

            // Developer
            OptionInfo{
                .option = Option::Bench,
                .name = "bench",
                .kind = ValueKind::Integer,
                .value_name = "N",
                .help = "Render N measured frames headless, 1 or more, and report the median, p95 and max of each "
                        "stage. 200 is the usual count.",
                .section = DEVELOPER,
                // In a config file it would turn every launch into a benchmark.
                .config = false,
            },
            OptionInfo{
                .option = Option::BenchSize,
                .name = "bench-size",
                .kind = ValueKind::Size,
                .default_text = "1920x1080",
                .value_name = "WxH",
                .help = "Bench render size.",
                .section = DEVELOPER,
            },
            OptionInfo{
                .option = Option::BenchWarmup,
                .name = "bench-warmup",
                .kind = ValueKind::Integer,
                .default_text = "20",
                .value_name = "N",
                .help = "Frames run before measuring, 0 or more.",
                .section = DEVELOPER,
            },
            OptionInfo{
                .option = Option::BenchGraphics,
                .name = "bench-graphics",
                .kind = ValueKind::Word,
                .words = BENCH_GRAPHICS_WORDS,
                .value_name = "PROTOCOL",
                .help = "Also encode each frame for this terminal graphics protocol: at the best quality of a moving "
                        "frame, and as the exact picture where that differs. kitty-shm is kitty over shared memory.",
                .section = DEVELOPER,
            },
            OptionInfo{
                .option = Option::BenchJson,
                .name = "bench-json",
                .default_text = "off",
                .help = "Machine-readable bench report on stdout.",
                .section = DEVELOPER,
            },
            OptionInfo{
                .option = Option::GpuValidation,
                .name = "gpu-validation",
                .default_text = "off",
                .help = "The graphics API's validation: the Khronos layer with synchronization validation on Vulkan, "
                        "API and shader validation on Metal. Messages go to stderr. On Vulkan, the HUD notes them, and "
                        "those that come while the viewer has the terminal print when it exits.",
                .section = DEVELOPER,
            },
            OptionInfo{
                .option = Option::MaxAnisotropy,
                .name = "max-anisotropy",
                .kind = ValueKind::Integer,
                .default_text = "8",
                .value_name = "N",
                .help = "Cap anisotropic texture filtering at N, from 1 to 8 (1 turns it off).",
                .section = DEVELOPER,
            },
        };

        constexpr bool options_in_order()
        {
            for (size_t i = 0; i < OPTIONS.size(); ++i)
            {
                if (static_cast<size_t>(OPTIONS[i].option) != i)
                {
                    return false;
                }
            }
            return static_cast<size_t>(Option::MaxAnisotropy) + 1 == OPTIONS.size();
        }
        static_assert(options_in_order(), "OPTIONS must list every Option in order");
    } // namespace

    std::span<const OptionInfo> options() noexcept
    {
        return OPTIONS;
    }

    const OptionInfo *find_option(std::string_view long_name) noexcept
    {
        const std::span<const OptionInfo> table = OPTIONS;
        const auto found = std::ranges::find(table, long_name, &OptionInfo::name);
        return found == table.end() ? nullptr : &*found;
    }

    const OptionInfo *find_short_option(char short_name) noexcept
    {
        if (short_name == 0)
        {
            return nullptr;
        }
        const std::span<const OptionInfo> table = OPTIONS;
        const auto found = std::ranges::find(table, short_name, &OptionInfo::short_name);
        return found == table.end() ? nullptr : &*found;
    }
} // namespace viewer
