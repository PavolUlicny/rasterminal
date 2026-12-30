#include "tests/test.h"
#include "src/frame/look.h"
#include "src/platform/expected.h"
#include "src/scene/scene.h"
#include "src/viewer/command_line.h"
#include "src/viewer/options.h"
#include "src/viewer/settings.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace
{
    using Args = std::initializer_list<std::string_view>;

    platform::Expected<viewer::CommandLine, std::string> read(Args args)
    {
        const std::vector<std::string_view> list(args);
        return viewer::read_command_line(list);
    }

    // The settings a command line gives, or the first error from reading or applying it.
    platform::Expected<viewer::Settings, std::string> parse(Args args)
    {
        auto line = read(args);
        if (!line)
        {
            return platform::Unexpected{ line.error() };
        }
        viewer::Settings settings;
        for (const viewer::Assignment &assignment : line->assignments)
        {
            if (std::optional<std::string> error = viewer::apply(settings, assignment))
            {
                return platform::Unexpected{ std::move(*error) };
            }
        }
        return settings;
    }

    viewer::Settings settings_of(Args args)
    {
        auto settings = parse(args);
        if (!settings)
        {
            ASSERT_FAIL("unexpected error: " + settings.error());
        }
        return std::move(settings).value();
    }

    // The settings after giving the option the default its help states.
    viewer::Settings documented(std::string_view name)
    {
        const viewer::OptionInfo *option = viewer::find_option(name);
        ASSERT_TRUE(option != nullptr);
        const std::string argument = "--" + std::string(name) + "=" + std::string(option->default_text);
        return settings_of({ argument });
    }

    void expect_error(Args args, std::string_view expected)
    {
        auto settings = parse(args);
        if (settings)
        {
            ASSERT_FAIL("no error, expected '" + std::string(expected) + "'");
        }
        if (settings.error() != expected)
        {
            ASSERT_FAIL("error '" + settings.error() + "', expected '" + std::string(expected) + "'");
        }
    }

    // The error validate gives after reading and applying, or "" when there is none.
    std::string validation_error(Args args)
    {
        auto line = read(args);
        if (!line)
        {
            ASSERT_FAIL("unexpected error: " + line.error());
        }
        const viewer::Settings settings = settings_of(args);
        return viewer::validate(settings, *line).value_or("");
    }

    // The value of an option the test has set; an unset one fails the test.
    template <class T> const T &held(const std::optional<T> &value)
    {
        if (!value)
        {
            ASSERT_FAIL("the option is unset");
        }
        return *value;
    }

    bool is_index(const viewer::ItemRef &item, uint32_t index)
    {
        const uint32_t *held = std::get_if<uint32_t>(&item);
        return held != nullptr && *held == index;
    }

    bool is_name(const viewer::ItemRef &item, std::string_view name)
    {
        const std::string *held = std::get_if<std::string>(&item);
        return held != nullptr && *held == name;
    }

    bool same(const viewer::Rgb &color, uint8_t r, uint8_t g, uint8_t b)
    {
        return color.r == r && color.g == g && color.b == b;
    }
} // namespace

TEST(viewer_command_line, defaults_match_the_help)
{
    const viewer::Settings s;
    ASSERT_EQ(s.yaw, documented("yaw").yaw);
    ASSERT_EQ(s.zoom, documented("zoom").zoom);
    ASSERT_EQ(s.fov, documented("fov").fov);
    ASSERT_EQ(s.output_fps, documented("output-fps").output_fps);
    ASSERT_TRUE(s.max_fps == documented("max-fps").max_fps);
    ASSERT_TRUE(s.screenshot_file == documented("screenshot-file").screenshot_file);
    ASSERT_TRUE(s.up == documented("up").up);
    ASSERT_EQ(s.size.width, documented("size").size.width);
    ASSERT_EQ(s.size.height, documented("size").size.height);
    ASSERT_EQ(s.bench_size.width, documented("bench-size").bench_size.width);
    ASSERT_EQ(s.bench_size.height, documented("bench-size").bench_size.height);
    ASSERT_EQ(s.bench_warmup, documented("bench-warmup").bench_warmup);
    ASSERT_EQ(s.max_anisotropy, documented("max-anisotropy").max_anisotropy);
    ASSERT_EQ(s.smooth_angle, documented("smooth-angle").smooth_angle);
    ASSERT_EQ(s.spin_speed, documented("spin-speed").spin_speed);
    ASSERT_TRUE(s.watch && s.input && s.hud && s.cull && s.textures && s.scene_lights);
    ASSERT_FALSE(s.show_fps || s.edges || s.flat_shading || s.spin || s.first_person || s.bench_json || s.play);
    // Measured, auto and "the file's default" stay unset.
    ASSERT_FALSE(s.fxaa || s.ao || s.edge_color || s.background_color || s.supersample || s.sixel_colors);
    ASSERT_FALSE(s.max_fps_given || s.target_fps || s.motion_quality);
    ASSERT_FALSE(s.threads || s.gpu || s.camera || s.variant || s.screenshot_size || s.bench);
    ASSERT_FALSE(s.animation_time || s.view || s.pitch);
    ASSERT_TRUE(s.environment.source == viewer::EnvironmentSource::Auto);
    ASSERT_TRUE(s.animation.select == viewer::AnimationSelect::Default);
}

TEST(viewer_command_line, switches)
{
    ASSERT_FALSE(settings_of({ "--no-watch" }).watch);
    ASSERT_TRUE(settings_of({ "--no-watch", "--watch" }).watch);
    ASSERT_FALSE(settings_of({ "--watch", "--no-watch" }).watch);
    ASSERT_TRUE(settings_of({ "--fxaa" }).fxaa == true);
    ASSERT_TRUE(settings_of({ "--no-fxaa" }).fxaa == false);
    ASSERT_TRUE(settings_of({ "--no-ao" }).ao == false);
    ASSERT_TRUE(settings_of({ "--transparent-background" }).transparent_background);
    expect_error({ "--watch=yes" }, "--watch: takes no value");
    expect_error({ "--no-watch=" }, "--no-watch: takes no value");
    // A file with --formats reads as asking whether it is supported, which the list does not answer.
    expect_error({ "--formats", "m.glb" }, "--formats takes no file");
    // Only switches have a no- form.
    expect_error({ "--no-fov" }, "unknown option '--no-fov'");
    expect_error({ "--no-help" }, "unknown option '--no-help'");
    expect_error({ "--no-no-watch" }, "unknown option '--no-no-watch'");
}

TEST(viewer_command_line, commands)
{
    const auto line = read({ "--help", "--formats", "--info", "-V" });
    ASSERT_TRUE(line.has_value());
    ASSERT_TRUE(line->help && line->formats && line->info && line->version);
    ASSERT_TRUE(line->assignments.empty());
    ASSERT_TRUE(read({ "-h" })->help);
    ASSERT_FALSE(read({ "m.glb" })->help);
    expect_error({ "--help=1" }, "--help: takes no value");
    // Short options do not bundle.
    expect_error({ "-hV" }, "unknown option '-hV'");
}

TEST(viewer_command_line, config_and_no_config_are_not_assignments)
{
    const auto config = read({ "--config", "a.conf", "m.glb" });
    ASSERT_TRUE(config->config == "a.conf");
    ASSERT_FALSE(config->no_config);
    ASSERT_TRUE(config->assignments.empty());
    ASSERT_TRUE(read({ "--config=b.conf" })->config == "b.conf");

    const auto both = read({ "--config", "a.conf", "--no-config" });
    ASSERT_TRUE(both->no_config && !both->config);
    const auto reversed = read({ "--no-config", "--config", "a.conf" });
    ASSERT_TRUE(!reversed->no_config && reversed->config == "a.conf");

    expect_error({ "--config=" }, "--config: needs a value");
    expect_error({ "--config" }, "--config: needs a value");
    expect_error({ "--no-config=x" }, "--no-config: takes no value");

    viewer::Settings settings;
    const viewer::Assignment help{
        .option = viewer::find_option("help"), .value = {}, .negated = false, .name = "help"
    };
    ASSERT_TRUE(viewer::apply(settings, help) == "help is not a setting");
    const viewer::Assignment path{
        .option = viewer::find_option("config"), .value = "a.conf", .negated = false, .name = "config"
    };
    ASSERT_TRUE(viewer::apply(settings, path) == "config is not a setting");
}

TEST(viewer_command_line, integers)
{
    ASSERT_TRUE(settings_of({ "--threads", "1" }).threads == 1u);
    ASSERT_TRUE(settings_of({ "--threads=1024" }).threads == 1024u);
    ASSERT_TRUE(settings_of({ "-j4" }).threads == 4u);
    ASSERT_TRUE(settings_of({ "-j", "4" }).threads == 4u);
    expect_error({ "--threads", "0" }, "--threads: '0' is not from 1 to 1024");
    expect_error({ "--threads", "1025" }, "--threads: '1025' is not from 1 to 1024");
    expect_error({ "--threads", "1.5" }, "--threads: '1.5' is not a whole number");
    expect_error({ "--threads", "+4" }, "--threads: '+4' is not a whole number");
    expect_error({ "--threads", "99999999999999999999" }, "--threads: '99999999999999999999' is not from 1 to 1024");
    expect_error({ "-jx" }, "-j: 'x' is not a whole number");
    expect_error({ "-j" }, "-j: needs a value");
    expect_error({ "--threads=" }, "--threads: needs a value");

    ASSERT_EQ(settings_of({ "--output-fps", "1000" }).output_fps, 1000u);
    expect_error({ "--output-fps", "0" }, "--output-fps: '0' is not from 1 to 1000");

    ASSERT_FALSE(settings_of({ "--max-fps", "none" }).max_fps.has_value());
    ASSERT_TRUE(settings_of({ "--max-fps", "1" }).max_fps == 1u);
    expect_error({ "--max-fps", "0" }, "--max-fps: '0' is not from 1 to 1000");
    ASSERT_TRUE(settings_of({ "--max-fps", "60" }).max_fps_given);
    ASSERT_TRUE(settings_of({ "--max-fps", "none" }).max_fps_given);
    expect_error({ "--max-fps", "unlimited" }, "--max-fps: 'unlimited' is not a whole number or none");

    ASSERT_TRUE(settings_of({ "--target-fps", "24" }).target_fps == 24u);
    ASSERT_FALSE(settings_of({ "--target-fps", "24", "--target-fps", "auto" }).target_fps.has_value());
    expect_error({ "--target-fps", "0" }, "--target-fps: '0' is not from 1 to 1000");
    expect_error({ "--target-fps", "none" }, "--target-fps: 'none' is not a whole number or auto");

    ASSERT_FALSE(settings_of({ "--supersample", "4", "--supersample", "auto" }).supersample.has_value());
    ASSERT_TRUE(settings_of({ "--supersample", "1" }).supersample == 1u);
    expect_error({ "--supersample", "5" }, "--supersample: '5' is not from 1 to 4");

    ASSERT_TRUE(settings_of({ "--bench", "1" }).bench == 1u);
    ASSERT_TRUE(settings_of({ "--bench", "4294967295" }).bench == 4294967295u);
    expect_error({ "--bench", "0" }, "--bench: '0' is not 1 or more");
    expect_error({ "--bench", "4294967296" }, "--bench: '4294967296' is too large");
    expect_error({ "--bench", "99999999999999999999" }, "--bench: '99999999999999999999' is too large");
    ASSERT_EQ(settings_of({ "--bench-warmup", "0" }).bench_warmup, 0u);
    expect_error({ "--bench-warmup", "-1" }, "--bench-warmup: '-1' is not 0 or more");

    ASSERT_EQ(settings_of({ "--max-anisotropy", "1" }).max_anisotropy, 1u);
    ASSERT_EQ(settings_of({ "--max-anisotropy=8" }).max_anisotropy, 8u);
    expect_error({ "--max-anisotropy", "0" }, "--max-anisotropy: '0' is not from 1 to 8");
    expect_error({ "--max-anisotropy", "9" }, "--max-anisotropy: '9' is not from 1 to 8");
    expect_error({ "--max-anisotropy", "x" }, "--max-anisotropy: 'x' is not a whole number");
}

TEST(viewer_command_line, sixel_colors)
{
    ASSERT_FALSE(settings_of({ "--sixel-colors", "auto" }).sixel_colors.has_value());
    const auto single = settings_of({ "--sixel-colors", "2" }).sixel_colors;
    ASSERT_TRUE(single && single->min == 2 && single->max == 2);
    const auto range = settings_of({ "--sixel-colors", "24-256" }).sixel_colors;
    ASSERT_TRUE(range && range->min == 24 && range->max == 256);
    const auto equal = settings_of({ "--sixel-colors", "64-64" }).sixel_colors;
    ASSERT_TRUE(equal && equal->min == 64 && equal->max == 64);
    expect_error({ "--sixel-colors", "1" }, "--sixel-colors: '1' is not from 2 to 256");
    expect_error({ "--sixel-colors", "24-257" }, "--sixel-colors: '257' is not from 2 to 256");
    expect_error({ "--sixel-colors", "64-24" }, "--sixel-colors: '64-24' has MIN above MAX");
    for (const std::string_view bad : { "x", "24-", "-24", "2-3-4", "AUTO" })
    {
        expect_error({ "--sixel-colors", bad }, "--sixel-colors: '" + std::string(bad) + "' is not auto, N or MIN-MAX");
    }
}

TEST(viewer_command_line, motion_quality)
{
    ASSERT_FALSE(settings_of({ "--motion-quality", "auto" }).motion_quality.has_value());
    const auto single = settings_of({ "--motion-quality", "100" }).motion_quality;
    ASSERT_TRUE(single && single->min == 100 && single->max == 100);
    const auto range = settings_of({ "--motion-quality", "1-50" }).motion_quality;
    ASSERT_TRUE(range && range->min == 1 && range->max == 50);
    expect_error({ "--motion-quality", "0" }, "--motion-quality: '0' is not from 1 to 100");
    expect_error({ "--motion-quality", "10-101" }, "--motion-quality: '101' is not from 1 to 100");
    expect_error({ "--motion-quality", "50-10" }, "--motion-quality: '50-10' has MIN above MAX");
    expect_error({ "--motion-quality", "50%" }, "--motion-quality: '50%' is not auto, N or MIN-MAX");
}

TEST(viewer_command_line, numbers)
{
    ASSERT_EQ(settings_of({ "--fov", "1" }).fov, 1.0);
    ASSERT_EQ(settings_of({ "--fov=179" }).fov, 179.0);
    expect_error({ "--fov", "0.5" }, "--fov: '0.5' is not from 1 to 179");
    expect_error({ "--fov", "179.5" }, "--fov: '179.5' is not from 1 to 179");
    ASSERT_EQ(settings_of({ "--smooth-angle", "0" }).smooth_angle, 0.0);
    ASSERT_EQ(settings_of({ "--smooth-angle", "180" }).smooth_angle, 180.0);
    expect_error({ "--smooth-angle", "-0.1" }, "--smooth-angle: '-0.1' is not from 0 to 180");

    ASSERT_EQ(settings_of({ "--point-size", "64" }).point_size, 64.0);
    ASSERT_EQ(settings_of({ "--point-size", "0.001" }).point_size, 0.001);
    expect_error({ "--point-size", "0" }, "--point-size: '0' is not above 0 and at most 64");
    expect_error({ "--point-size", "64.5" }, "--point-size: '64.5' is not above 0 and at most 64");
    ASSERT_EQ(settings_of({ "--line-width", "16" }).line_width, 16.0);
    expect_error({ "--line-width", "16.01" }, "--line-width: '16.01' is not above 0 and at most 16");

    ASSERT_EQ(settings_of({ "--zoom", "1e-9" }).zoom, 1e-9);
    expect_error({ "--zoom", "0" }, "--zoom: '0' is not above 0");
    expect_error({ "--first-person-speed", "-1" }, "--first-person-speed: '-1' is not above 0");
    ASSERT_EQ(settings_of({ "--spin-speed", "0" }).spin_speed, 0.0);
    expect_error({ "--spin-speed", "-1" }, "--spin-speed: '-1' is not 0 or more");
    ASSERT_EQ(settings_of({ "--environment-intensity", "0" }).environment_intensity, 0.0);
    expect_error({ "--environment-intensity", "-0.5" }, "--environment-intensity: '-0.5' is not from 0 to 1000000");
    expect_error({ "--environment-intensity", "1e39" }, "--environment-intensity: '1e39' is not from 0 to 1000000");
    expect_error({ "--exposure", "129" }, "--exposure: '129' is not from -32 to 32");
    ASSERT_EQ(settings_of({ "--animation-time", "0" }).animation_time.value_or(-1.0), 0.0);
    expect_error({ "--animation-time", "-1" }, "--animation-time: '-1' is not 0 or more");

    // Unbounded numbers take any finite value; a value that starts with a dash is still a value.
    ASSERT_EQ(settings_of({ "--pitch", "-30" }).pitch.value_or(0.0), -30.0);
    ASSERT_EQ(settings_of({ "--yaw=1e3" }).yaw, 1000.0);
    ASSERT_EQ(settings_of({ "--animation-speed", "-2.5" }).animation_speed, -2.5);
    ASSERT_EQ(settings_of({ "--exposure", "-3" }).exposure, -3.0);
    ASSERT_EQ(settings_of({ "--environment-rotation", "720" }).environment_rotation, 720.0);
    expect_error({ "--exposure", "inf" }, "--exposure: 'inf' is not a finite number");
    expect_error({ "--exposure", "nan" }, "--exposure: 'nan' is not a finite number");
    expect_error({ "--exposure", "1e999" }, "--exposure: '1e999' is out of range");
    expect_error({ "--exposure", "abc" }, "--exposure: 'abc' is not a number");
    // Locale-independent: a decimal comma is never accepted.
    expect_error({ "--exposure", "1,5" }, "--exposure: '1,5' is not a number");
    expect_error({ "--exposure", " 1" }, "--exposure: ' 1' is not a number");
    expect_error({ "--yaw" }, "--yaw: needs a value");
}

// The grammar of std::from_chars in its general format: no '+', whitespace or hexadecimal,
// infinity and NaN as words, and a nonzero value that rounds to zero is out of range.
TEST(viewer_command_line, number_grammar)
{
    const auto yaw = [](std::string_view text) { return settings_of({ "--yaw", text }).yaw; };
    ASSERT_EQ(yaw("1."), 1.0);
    ASSERT_EQ(yaw(".5"), 0.5);
    ASSERT_EQ(yaw("-.5"), -0.5);
    ASSERT_EQ(yaw("00012"), 12.0);
    ASSERT_EQ(yaw("1E+2"), 100.0);
    ASSERT_EQ(yaw("0.1"), 0.1);
    ASSERT_EQ(yaw("0e999999"), 0.0);
    // Past the exact fast path: 23 is above the largest exact power of ten, and the digits
    // exceed a 64-bit significand. Both must still round once from the text.
    ASSERT_EQ(yaw("1e23"), 1e23);
    ASSERT_EQ(yaw("123456789012345678901234567890"), 123456789012345678901234567890.0);
    ASSERT_EQ(yaw("1.7976931348623157e308"), 1.7976931348623157e308);
    ASSERT_TRUE(yaw("4.9e-324") > 0.0);

    for (const std::string_view bad :
         { "+1", "+inf", "0x10", "0x1p3", "-0x1",  "1 ",    "\t1",    "1\n",  ".",        "-",    "--1", "-+1", "e5",
           "1e", "1e+",  "1e-",  "._5",   "1_000", "1.5.2", "infity", "nan(", "nan(a-b)", "nan)", "1d",  "1f" })
    {
        expect_error({ "--yaw", bad }, "--yaw: '" + std::string(bad) + "' is not a number");
    }
    for (const std::string_view non_finite :
         { "INF", "-inf", "Infinity", "-INFINITY", "NaN", "-nan", "nan()", "NAN(abc_123)" })
    {
        expect_error({ "--yaw", non_finite }, "--yaw: '" + std::string(non_finite) + "' is not a finite number");
    }
    for (const std::string_view huge : { "-1e999", "1e99999999999", "2e-324", "1e-400", "-1e-400", "0.0001e-320" })
    {
        expect_error({ "--yaw", huge }, "--yaw: '" + std::string(huge) + "' is out of range");
    }
}

TEST(viewer_command_line, words)
{
    const auto s = settings_of({ "--style",
                                 "wireframe",
                                 "--solid-lighting=matcap",
                                 "--solid-color",
                                 "random",
                                 "--inspect",
                                 "uv-checker",
                                 "--point-shape",
                                 "sphere",
                                 "--tone-mapping",
                                 "none",
                                 "--background",
                                 "environment",
                                 "--view",
                                 "iso",
                                 "--projection",
                                 "orthographic",
                                 "--spin-direction",
                                 "right",
                                 "--backend",
                                 "cpu",
                                 "--graphics",
                                 "blocks",
                                 "--color",
                                 "256",
                                 "--glyphs",
                                 "full",
                                 "--bench-graphics",
                                 "kitty",
                                 "--up",
                                 "-z" });
    ASSERT_TRUE(s.style == frame::Style::Wireframe);
    ASSERT_TRUE(s.solid_lighting == frame::SolidLighting::Matcap);
    ASSERT_TRUE(s.solid_color == frame::SolidColor::Random);
    ASSERT_TRUE(s.inspect == frame::Inspect::UvChecker);
    ASSERT_TRUE(s.point_shape == frame::PointShape::Sphere);
    ASSERT_TRUE(s.tone_mapping == frame::ToneMapper::None);
    ASSERT_TRUE(s.background == frame::Background::Environment);
    ASSERT_TRUE(s.view == viewer::View::Iso);
    ASSERT_TRUE(s.projection == scene::Projection::Orthographic);
    ASSERT_TRUE(s.spin_direction == viewer::SpinDirection::Right);
    ASSERT_TRUE(s.backend == viewer::Backend::Cpu);
    ASSERT_TRUE(s.graphics == viewer::Graphics::Blocks);
    ASSERT_TRUE(s.color == viewer::ColorDepth::Palette256);
    ASSERT_TRUE(s.glyphs == viewer::Glyphs::Full);
    ASSERT_TRUE(s.bench_graphics == viewer::BenchGraphics::Kitty);
    ASSERT_TRUE(s.up == scene::Axis::NegZ);

    // Each word lands on its own enum member, in the order the words are listed.
    const auto style_words = viewer::find_option("style")->words;
    for (size_t i = 0; i < style_words.size(); ++i)
    {
        ASSERT_EQ(static_cast<size_t>(settings_of({ "--style", style_words[i] }).style), i);
    }
    ASSERT_TRUE(viewer::Settings{}.glyphs == viewer::Glyphs::Auto);
    const auto glyph_words = viewer::find_option("glyphs")->words;
    ASSERT_EQ(glyph_words.size(), size_t{ 3 });
    for (size_t i = 0; i < glyph_words.size(); ++i)
    {
        ASSERT_EQ(static_cast<size_t>(settings_of({ "--glyphs", glyph_words[i] }).glyphs), i);
    }
    const auto tone_words = viewer::find_option("tone-mapping")->words;
    for (size_t i = 0; i < tone_words.size(); ++i)
    {
        ASSERT_EQ(static_cast<size_t>(settings_of({ "--tone-mapping", tone_words[i] }).tone_mapping), i);
    }
    ASSERT_TRUE(settings_of({ "--up", "+x" }).up == scene::Axis::PosX);
    ASSERT_TRUE(settings_of({ "--up", "-y" }).up == scene::Axis::NegY);
    ASSERT_TRUE(settings_of({ "--up", "+z" }).up == scene::Axis::PosZ);

    expect_error({ "--style", "flat" }, "--style: 'flat' is not one of pbr, solid, unlit, wireframe");
    expect_error({ "--style=PBR" }, "--style: 'PBR' is not one of pbr, solid, unlit, wireframe");
    expect_error({ "--up", "y" }, "--up: 'y' is not one of +y, -y, +x, -x, +z, -z");
    // 24bit is not an alias of truecolor.
    expect_error({ "--color", "24bit" }, "--color: '24bit' is not one of auto, truecolor, 256");
    expect_error({ "--style" }, "--style: needs a value");
}

TEST(viewer_command_line, text_is_an_index_a_name_or_a_word)
{
    ASSERT_FALSE(settings_of({ "--camera", "2", "--camera", "auto" }).camera.has_value());
    ASSERT_TRUE(is_index(held(settings_of({ "--camera", "2" }).camera), 2));
    ASSERT_TRUE(is_index(held(settings_of({ "--camera", "007" }).camera), 7));
    ASSERT_TRUE(is_name(held(settings_of({ "--camera", "Main" }).camera), "Main"));
    ASSERT_TRUE(is_name(held(settings_of({ "--camera", "-1" }).camera), "-1"));
    ASSERT_TRUE(is_name(held(settings_of({ "--camera", "2b" }).camera), "2b"));
    expect_error({ "--camera", "4294967296" }, "--camera: '4294967296' is too large for an index");

    ASSERT_FALSE(settings_of({ "--gpu", "auto" }).gpu.has_value());
    ASSERT_TRUE(is_index(held(settings_of({ "--gpu", "1" }).gpu), 1));
    ASSERT_TRUE(is_name(held(settings_of({ "--gpu", "RTX" }).gpu), "RTX"));

    ASSERT_TRUE(is_index(held(settings_of({ "--variant", "0" }).variant), 0));
    ASSERT_TRUE(is_name(held(settings_of({ "--variant", "Red" }).variant), "Red"));

    ASSERT_TRUE(settings_of({ "--animation", "all" }).animation.select == viewer::AnimationSelect::All);
    ASSERT_TRUE(settings_of({ "--animation", "none" }).animation.select == viewer::AnimationSelect::None);
    const viewer::AnimationChoice index = settings_of({ "--animation", "3" }).animation;
    ASSERT_TRUE(index.select == viewer::AnimationSelect::One && is_index(index.item, 3));
    const viewer::AnimationChoice name = settings_of({ "--animation", "Walk" }).animation;
    ASSERT_TRUE(name.select == viewer::AnimationSelect::One && is_name(name.item, "Walk"));
}

TEST(viewer_command_line, paths)
{
    ASSERT_TRUE(settings_of({ "--output", "out.png" }).output == "out.png");
    ASSERT_TRUE(settings_of({ "-o", "out.png" }).output == "out.png");
    ASSERT_TRUE(settings_of({ "-oout.png" }).output == "out.png");
    // `-` after --output is its value, stdout, and not a file argument.
    const auto line = read({ "--output", "-", "m.glb" });
    ASSERT_TRUE(line->files.size() == 1 && line->files[0] == "m.glb");
    ASSERT_TRUE(settings_of({ "--output", "-" }).output == "-");
    ASSERT_TRUE(settings_of({ "--output=-" }).output == "-");
    expect_error({ "--output=" }, "--output: needs a value");
    expect_error({ "-o" }, "-o: needs a value");
    ASSERT_TRUE(settings_of({ "--screenshot-file", "shots/{n}.png" }).screenshot_file == "shots/{n}.png");

    ASSERT_TRUE(settings_of({ "--environment", "none" }).environment.source == viewer::EnvironmentSource::None);
    const auto environment = settings_of({ "--environment", "none", "--environment", "sky.hdr" }).environment;
    ASSERT_TRUE(environment.source == viewer::EnvironmentSource::File && environment.path == "sky.hdr");
    const auto reset = settings_of({ "--environment", "sky.hdr", "--environment", "default" }).environment;
    ASSERT_TRUE(reset.source == viewer::EnvironmentSource::Default && reset.path.empty());
    const auto automatic = settings_of({ "--environment", "none", "--environment", "auto" }).environment;
    ASSERT_TRUE(automatic.source == viewer::EnvironmentSource::Auto);
}

TEST(viewer_command_line, sizes)
{
    const auto size = settings_of({ "--size", "1x1" }).size;
    ASSERT_TRUE(size.width == 1 && size.height == 1);
    const auto large = settings_of({ "--screenshot-size=16384x16384" }).screenshot_size;
    ASSERT_TRUE(large && large->width == 16384 && large->height == 16384);
    const auto bench = settings_of({ "--bench-size", "640x480" }).bench_size;
    ASSERT_TRUE(bench.width == 640 && bench.height == 480);
    for (const std::string_view bad : { "0x10", "10x0", "16385x1", "1x16385", "10X10", "10x", "x10", "10x10x10", "-1x5",
                                        "1.5x2", "10 x 10", "99999999999x1" })
    {
        expect_error({ "--size", bad }, "--size: '" + std::string(bad) + "' is not WxH with each side from 1 to 16384");
    }
}

TEST(viewer_command_line, colors)
{
    ASSERT_TRUE(same(held(settings_of({ "--edge-color", "#ff8000" }).edge_color), 255, 128, 0));
    ASSERT_TRUE(same(held(settings_of({ "--edge-color", "#FF8000" }).edge_color), 255, 128, 0));
    ASSERT_TRUE(same(held(settings_of({ "--edge-color", "255,128,0" }).edge_color), 255, 128, 0));
    ASSERT_TRUE(same(held(settings_of({ "--edge-color", "0,0,0" }).edge_color), 0, 0, 0));
    for (const std::string_view bad :
         { "256,0,0", "-1,0,0", "1,2", "1,2,3,4", "1, 2, 3", "#ff80", "#ff80000", "#gg0000", "ff8000", "#+f8000" })
    {
        expect_error(
            { "--edge-color", bad },
            "--edge-color: '" + std::string(bad) + "' is not #rrggbb or r,g,b with each from 0 to 255"
        );
    }

    const auto single = held(settings_of({ "--background-color", "#102030" }).background_color);
    ASSERT_TRUE(same(single.top, 16, 32, 48) && !single.bottom);
    const auto gradient = held(settings_of({ "--background-color", "#000000/255,255,255" }).background_color);
    ASSERT_TRUE(same(gradient.top, 0, 0, 0) && gradient.bottom && same(held(gradient.bottom), 255, 255, 255));
    expect_error(
        { "--background-color", "#000000/x" }, "--background-color: 'x' is not #rrggbb or r,g,b with each from 0 to 255"
    );
    expect_error(
        { "--background-color", "#000000/" }, "--background-color: '' is not #rrggbb or r,g,b with each from 0 to 255"
    );
    expect_error(
        { "--background-color", "#000000/#000000/#000000" },
        "--background-color: '#000000/#000000/#000000' has more than two colors"
    );
}

TEST(viewer_command_line, vectors)
{
    const auto position = held(settings_of({ "--camera-position", "-1.5,0,1e3" }).camera_position);
    ASSERT_TRUE(position.x == -1.5 && position.y == 0.0 && position.z == 1000.0);
    for (const std::string_view bad : { "1,2", "1,2,3,4", "1,2,inf", "1,2,nan", "1,,3", "a,b,c", "1;2;3", "1,2,+3",
                                        "1,2,0x1", "1,2,1e-400", "1, 2,3" })
    {
        expect_error(
            { "--camera-target", bad },
            "--camera-target: '" + std::string(bad) + "' is not X,Y,Z with three finite numbers"
        );
    }
}

TEST(viewer_command_line, syntax)
{
    // `--` ends the options; `-` alone is a file.
    const auto line = read({ "--fov", "50", "--", "--style", "-", "-j4" });
    ASSERT_TRUE(line.has_value());
    ASSERT_EQ(line->assignments.size(), size_t{ 1 });
    ASSERT_TRUE(line->files == std::vector<std::string>({ "--style", "-", "-j4" }));
    ASSERT_TRUE(read({ "-" })->files == std::vector<std::string>({ "-" }));
    ASSERT_TRUE(read({ "a.glb", "--fov", "50", "b.obj" })->files == std::vector<std::string>({ "a.glb", "b.obj" }));

    // Assignments keep their order and spelling; the last one wins.
    const auto ordered = read({ "--fov", "30", "-j2", "--threads=3", "--fov=50" });
    ASSERT_EQ(ordered->assignments.size(), size_t{ 4 });
    ASSERT_TRUE(ordered->assignments[1].name == "-j" && ordered->assignments[1].value == "2");
    ASSERT_TRUE(ordered->assignments[2].name == "--threads" && ordered->assignments[2].value == "3");
    const auto s = settings_of({ "--fov", "30", "-j2", "--threads=3", "--fov=50" });
    ASSERT_EQ(s.fov, 50.0);
    ASSERT_TRUE(s.threads == 3u);

    // A value may contain `=` after the first one.
    ASSERT_TRUE(settings_of({ "--output=a=b.png" }).output == "a=b.png");
}

TEST(viewer_command_line, unknown_options)
{
    expect_error({ "--shading", "x", "m.glb" }, "unknown option '--shading'");
    expect_error({ "--shading=x" }, "unknown option '--shading'");
    // Removed and renamed names have no aliases.
    for (const std::string_view removed : { "--shading", "--lighting", "--bg", "--wireframe-color", "--texture",
                                            "--fps", "-s", "-b", "-l", "-w", "-S", "-f", "-B" })
    {
        expect_error({ removed }, "unknown option '" + std::string(removed) + "'");
    }
    // No prefix matching and no case folding.
    for (const std::string_view near : { "--sty", "--th", "--thread", "--Style", "--no-", "--=x", "---style", "-v" })
    {
        auto result = read({ near });
        ASSERT_FALSE(result.has_value());
        ASSERT_TRUE(result.error().starts_with("unknown option '"));
    }
}

TEST(viewer_command_line, validate_needs_the_whole_picture)
{
    ASSERT_TRUE(validation_error({}) == "no file given");
    ASSERT_TRUE(validation_error({ "--info" }) == "no file given");
    ASSERT_TRUE(validation_error({ "--fov", "50" }) == "no file given");
    ASSERT_TRUE(validation_error({ "--help" }).empty());
    ASSERT_TRUE(validation_error({ "--version" }).empty());
    ASSERT_TRUE(validation_error({ "--formats" }).empty());
    ASSERT_TRUE(validation_error({ "--help", "--formats", "m.glb" }).empty());
    ASSERT_TRUE(validation_error({ "m.glb" }).empty());
    ASSERT_TRUE(validation_error({ "a.glb", "b.glb" }).empty());

    ASSERT_TRUE(validation_error({ "-o", "x.png", "m.glb" }).empty());
    ASSERT_TRUE(validation_error({ "-o", "dir.v2/X.PNG", "m.glb" }).empty());
    ASSERT_TRUE(validation_error({ "-o", "frames/{frame}", "m.glb" }).empty());
    ASSERT_TRUE(
        validation_error({ "-o", "x.jpg", "m.glb" }) ==
        "--output x.jpg: the image is a PNG, so the name ends in .png or has no extension"
    );
    ASSERT_TRUE(
        validation_error({ "--screenshot-file", "{model}.webp", "m.glb" }) ==
        "--screenshot-file {model}.webp: the image is a PNG, so the name ends in .png or has no extension"
    );
    ASSERT_TRUE(validation_error({ "-o", "x.png", "a.glb", "b.glb" }) == "--output takes one file, but 2 were given");
    ASSERT_TRUE(
        validation_error({ "-o", "x.png", "--bench", "5", "m.glb" }) == "--output and --bench cannot be used together"
    );

    ASSERT_TRUE(validation_error({ "--camera-position", "0,0,5", "m.glb" }).empty());
    ASSERT_TRUE(validation_error({ "--camera-target", "0,0,0", "m.glb" }) == "--camera-target needs --camera-position");
    ASSERT_TRUE(validation_error({ "--camera-up", "0,1,0", "m.glb" }) == "--camera-up needs --camera-position");
    ASSERT_TRUE(validation_error({ "--camera-position", "0,0,5", "--camera-target", "0,0,0", "--camera-up", "0,1,0",
                                   "m.glb" })
                    .empty());
    ASSERT_TRUE(
        validation_error({ "--camera-position", "0,0,5", "--camera-up", "0,0,0", "m.glb" }) == "--camera-up is zero"
    );
    ASSERT_TRUE(
        validation_error({ "--camera-position", "1,2,3", "--camera-target", "1,2,3", "m.glb" }) ==
        "--camera-target is the same point as --camera-position"
    );
    ASSERT_TRUE(
        validation_error({ "--camera-position", "0,0,5", "--camera-target", "0,0,0", "--camera-up", "0,0,-2", "m.glb" }
        ) == "--camera-up is parallel to the view direction"
    );
}
