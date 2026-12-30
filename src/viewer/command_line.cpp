#include "src/viewer/command_line.h"

#include "src/import/numbers.h"
#include "src/math/dlinalg.h"
#include "src/platform/expected.h"
#include "src/scene/scene.h"
#include "src/viewer/filename_template.h"
#include "src/viewer/options.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace viewer
{
    namespace
    {
        using Error = std::optional<std::string>;

        constexpr uint32_t MAX_PIXELS = 16384;
        constexpr int64_t MAX_U32 = std::numeric_limits<uint32_t>::max();

        // Inclusive unless `above`, which excludes `min`. Without `max` there is no upper bound.
        struct Range
        {
            int64_t min = 0;
            std::optional<int64_t> max;
            bool above = false;
        };

        std::string describe(const Range &range)
        {
            const std::string low = std::to_string(range.min);
            if (!range.max)
            {
                return range.above ? "above " + low : low + " or more";
            }
            const std::string high = std::to_string(*range.max);
            return range.above ? "above " + low + " and at most " + high : "from " + low + " to " + high;
        }

        template <class T> bool in_range(T value, const Range &range)
        {
            const auto low = static_cast<T>(range.min);
            if (range.above ? value <= low : value < low)
            {
                return false;
            }
            return !range.max || value <= static_cast<T>(*range.max);
        }

        std::string quoted(std::string_view text)
        {
            std::string out = "'";
            out += text;
            out += '\'';
            return out;
        }

        // The whole of `text` or nothing: trailing characters make it invalid.
        template <std::integral T> std::errc parse_all(std::string_view text, T &out)
        {
            const char *first = text.data();
            const char *last = first + text.size();
            const auto [end, error] = std::from_chars(first, last, out);
            if (end != last)
            {
                return std::errc::invalid_argument;
            }
            return error;
        }

        bool equals_ignoring_case(std::string_view text, std::string_view lower)
        {
            return std::ranges::equal(
                text, lower,
                [](char a, char b) { return (a >= 'A' && a <= 'Z' ? static_cast<char>(a - 'A' + 'a') : a) == b; }
            );
        }

        // "inf", "infinity", "nan" or "nan(" letters, digits and '_' ")", in any case.
        std::optional<double> non_finite_word(std::string_view word)
        {
            if (equals_ignoring_case(word, "inf") || equals_ignoring_case(word, "infinity"))
            {
                return std::numeric_limits<double>::infinity();
            }
            if (word.size() >= 3 && equals_ignoring_case(word.substr(0, 3), "nan"))
            {
                const std::string_view rest = word.substr(3);
                const bool payload = rest.size() >= 2 && rest.front() == '(' && rest.back() == ')' &&
                                     std::ranges::all_of(
                                         rest.substr(1, rest.size() - 2),
                                         [](char c) {
                                             return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
                                                    (c >= 'A' && c <= 'Z') || c == '_';
                                         }
                                     );
                if (rest.empty() || payload)
                {
                    return std::numeric_limits<double>::quiet_NaN();
                }
            }
            return std::nullopt;
        }

        // Floating-point std::from_chars needs macOS 26, so doubles go through the importer's
        // locale-independent parser, held to from_chars's general grammar: no '+', whitespace or
        // hexadecimal, and a nonzero value that rounds to zero is out of range.
        std::errc parse_all(std::string_view text, double &out)
        {
            if (const std::optional<double> word = non_finite_word(text.starts_with('-') ? text.substr(1) : text))
            {
                out = *word;
                return {};
            }
            if (text.starts_with('+'))
            {
                return std::errc::invalid_argument;
            }
            double value = 0.0;
            switch (importer::parse_decimal(text, value))
            {
            case importer::Parsed::NotANumber:
                return std::errc::invalid_argument;
            case importer::Parsed::TooLarge:
                return std::errc::result_out_of_range;
            case importer::Parsed::Number:
                break;
            }
            const std::string_view significand = text.substr(0, text.find_first_of("eE"));
            if (value == 0.0 && significand.find_first_of("123456789") != std::string_view::npos)
            {
                return std::errc::result_out_of_range;
            }
            out = value;
            return {};
        }

        template <class T> std::errc parse_hex_all(std::string_view text, T &out)
        {
            const char *first = text.data();
            const char *last = first + text.size();
            const auto [end, error] = std::from_chars(first, last, out, 16);
            if (end != last)
            {
                return std::errc::invalid_argument;
            }
            return error;
        }

        bool all_digits(std::string_view text)
        {
            return !text.empty() && std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
        }

        std::vector<std::string_view> split(std::string_view text, char separator)
        {
            std::vector<std::string_view> parts;
            size_t start = 0;
            while (true)
            {
                const size_t at = text.find(separator, start);
                if (at == std::string_view::npos)
                {
                    parts.push_back(text.substr(start));
                    return parts;
                }
                parts.push_back(text.substr(start, at - start));
                start = at + 1;
            }
        }

        std::string join(std::span<const std::string_view> words, std::string_view separator)
        {
            std::string out;
            for (size_t i = 0; i < words.size(); ++i)
            {
                if (i > 0)
                {
                    out += separator;
                }
                out += words[i];
            }
            return out;
        }

        std::string fail(const Assignment &assignment, std::string_view message)
        {
            std::string out = assignment.name;
            out += ": ";
            out += message;
            return out;
        }

        // The words an Integer option accepts besides a number, as " or none".
        std::string alternatives(const Assignment &assignment)
        {
            if (assignment.option->words.empty())
            {
                return {};
            }
            return " or " + join(assignment.option->words, " or ");
        }

        Error read_integer(const Assignment &assignment, std::string_view text, const Range &range, uint32_t &out)
        {
            int64_t value = 0;
            const std::errc error = parse_all(text, value);
            if (error == std::errc::invalid_argument)
            {
                return fail(assignment, quoted(text) + " is not a whole number" + alternatives(assignment));
            }
            // Out of int64_t range is beyond every range's bound, unless the range has none above.
            const bool too_large = (error == std::errc::result_out_of_range && !text.starts_with('-') && !range.max) ||
                                   (error == std::errc{} && value > MAX_U32);
            if (too_large)
            {
                return fail(assignment, quoted(text) + " is too large");
            }
            if (error != std::errc{} || !in_range(value, range))
            {
                return fail(assignment, quoted(text) + " is not " + describe(range));
            }
            out = static_cast<uint32_t>(value);
            return {};
        }

        Error read_integer(const Assignment &assignment, const Range &range, uint32_t &out)
        {
            return read_integer(assignment, assignment.value, range, out);
        }

        Error read_integer(const Assignment &assignment, const Range &range, std::optional<uint32_t> &out)
        {
            uint32_t value = 0;
            if (Error error = read_integer(assignment, range, value))
            {
                return error;
            }
            out = value;
            return {};
        }

        std::optional<double> parse_number(std::string_view text)
        {
            double value = 0.0;
            if (parse_all(text, value) != std::errc{} || !std::isfinite(value))
            {
                return std::nullopt;
            }
            return value;
        }

        Error read_number(const Assignment &assignment, const std::optional<Range> &range, double &out)
        {
            const std::string_view text = assignment.value;
            double value = 0.0;
            const std::errc error = parse_all(text, value);
            if (error == std::errc::invalid_argument)
            {
                return fail(assignment, quoted(text) + " is not a number");
            }
            if (error != std::errc{})
            {
                return fail(assignment, quoted(text) + " is out of range");
            }
            if (!std::isfinite(value))
            {
                return fail(assignment, quoted(text) + " is not a finite number");
            }
            if (range && !in_range(value, *range))
            {
                return fail(assignment, quoted(text) + " is not " + describe(*range));
            }
            out = value;
            return {};
        }

        Error read_number(const Assignment &assignment, const std::optional<Range> &range, std::optional<double> &out)
        {
            double value = 0.0;
            if (Error error = read_number(assignment, range, value))
            {
                return error;
            }
            out = value;
            return {};
        }

        std::optional<size_t> word_index(const Assignment &assignment)
        {
            const std::span<const std::string_view> words = assignment.option->words;
            for (size_t i = 0; i < words.size(); ++i)
            {
                if (words[i] == assignment.value)
                {
                    return i;
                }
            }
            return std::nullopt;
        }

        std::string word_error(const Assignment &assignment)
        {
            return fail(
                assignment, quoted(assignment.value) + " is not one of " + join(assignment.option->words, ", ")
            );
        }

        // The words follow the enum's order (options.cpp).
        template <class E> Error read_word(const Assignment &assignment, E &out)
        {
            const std::optional<size_t> index = word_index(assignment);
            if (!index)
            {
                return word_error(assignment);
            }
            out = static_cast<E>(*index);
            return {};
        }

        template <class E> Error read_word(const Assignment &assignment, std::optional<E> &out)
        {
            E value{};
            if (Error error = read_word(assignment, value))
            {
                return error;
            }
            out = value;
            return {};
        }

        Error read_up(const Assignment &assignment, scene::Axis &out)
        {
            // In the order of the words: +y, -y, +x, -x, +z, -z.
            constexpr std::array AXES = { scene::Axis::PosY, scene::Axis::NegY, scene::Axis::PosX,
                                          scene::Axis::NegX, scene::Axis::PosZ, scene::Axis::NegZ };
            const std::optional<size_t> index = word_index(assignment);
            if (!index)
            {
                return word_error(assignment);
            }
            out = AXES[*index];
            return {};
        }

        Error read_item(const Assignment &assignment, ItemRef &out)
        {
            if (!all_digits(assignment.value))
            {
                out = assignment.value;
                return {};
            }
            uint32_t index = 0;
            if (parse_all(std::string_view(assignment.value), index) != std::errc{})
            {
                return fail(assignment, quoted(assignment.value) + " is too large for an index");
            }
            out = index;
            return {};
        }

        // `auto` (the option's only word) leaves `out` unset.
        Error read_auto_item(const Assignment &assignment, std::optional<ItemRef> &out)
        {
            if (word_index(assignment))
            {
                out.reset();
                return {};
            }
            ItemRef item;
            if (Error error = read_item(assignment, item))
            {
                return error;
            }
            out = std::move(item);
            return {};
        }

        Error read_size(const Assignment &assignment, PixelSize &out)
        {
            const std::vector<std::string_view> parts = split(assignment.value, 'x');
            PixelSize size;
            if (parts.size() != 2 || parse_all(parts[0], size.width) != std::errc{} ||
                parse_all(parts[1], size.height) != std::errc{} || size.width < 1 || size.width > MAX_PIXELS ||
                size.height < 1 || size.height > MAX_PIXELS)
            {
                return fail(
                    assignment,
                    quoted(assignment.value) + " is not WxH with each side from 1 to " + std::to_string(MAX_PIXELS)
                );
            }
            out = size;
            return {};
        }

        Error read_size(const Assignment &assignment, std::optional<PixelSize> &out)
        {
            PixelSize size;
            if (Error error = read_size(assignment, size))
            {
                return error;
            }
            out = size;
            return {};
        }

        std::optional<Rgb> parse_color(std::string_view text)
        {
            std::array<uint8_t, 3> bytes{};
            if (text.size() == 7 && text[0] == '#')
            {
                for (size_t i = 0; i < 3; ++i)
                {
                    if (parse_hex_all(text.substr(1 + (2 * i), 2), bytes[i]) != std::errc{})
                    {
                        return std::nullopt;
                    }
                }
            }
            else
            {
                const std::vector<std::string_view> parts = split(text, ',');
                if (parts.size() != 3)
                {
                    return std::nullopt;
                }
                for (size_t i = 0; i < 3; ++i)
                {
                    if (parse_all(parts[i], bytes[i]) != std::errc{})
                    {
                        return std::nullopt;
                    }
                }
            }
            return Rgb{ bytes[0], bytes[1], bytes[2] };
        }

        std::string color_error(const Assignment &assignment, std::string_view text)
        {
            return fail(assignment, quoted(text) + " is not #rrggbb or r,g,b with each from 0 to 255");
        }

        Error read_color(const Assignment &assignment, std::optional<Rgb> &out)
        {
            const std::optional<Rgb> color = parse_color(assignment.value);
            if (!color)
            {
                return color_error(assignment, assignment.value);
            }
            out = color;
            return {};
        }

        Error read_background_color(const Assignment &assignment, std::optional<BackgroundColor> &out)
        {
            const std::vector<std::string_view> parts = split(assignment.value, '/');
            if (parts.size() > 2)
            {
                return fail(assignment, quoted(assignment.value) + " has more than two colors");
            }
            BackgroundColor background;
            const std::optional<Rgb> top = parse_color(parts[0]);
            if (!top)
            {
                return color_error(assignment, parts[0]);
            }
            background.top = *top;
            if (parts.size() == 2)
            {
                background.bottom = parse_color(parts[1]);
                if (!background.bottom)
                {
                    return color_error(assignment, parts[1]);
                }
            }
            out = background;
            return {};
        }

        Error read_vector(const Assignment &assignment, std::optional<dvec3> &out)
        {
            const std::vector<std::string_view> parts = split(assignment.value, ',');
            std::array<double, 3> xyz{};
            bool valid = parts.size() == 3;
            for (size_t i = 0; valid && i < 3; ++i)
            {
                const std::optional<double> value = parse_number(parts[i]);
                valid = value.has_value();
                xyz[i] = value.value_or(0.0);
            }
            if (!valid)
            {
                return fail(assignment, quoted(assignment.value) + " is not X,Y,Z with three finite numbers");
            }
            out = dvec3{ xyz[0], xyz[1], xyz[2] };
            return {};
        }

        // auto, N or MIN-MAX.
        Error read_auto_range(const Assignment &assignment, Range range, std::optional<IntegerRange> &out)
        {
            if (word_index(assignment))
            {
                out.reset();
                return {};
            }
            const std::string_view text = assignment.value;
            const size_t dash = text.find('-');
            const std::string_view low = text.substr(0, dash);
            const std::string_view high = dash == std::string_view::npos ? low : text.substr(dash + 1);
            if (!all_digits(low) || !all_digits(high))
            {
                return fail(assignment, quoted(text) + " is not auto, N or MIN-MAX");
            }
            uint32_t min = 0;
            uint32_t max = 0;
            if (Error error = read_integer(assignment, low, range, min))
            {
                return error;
            }
            if (Error error = read_integer(assignment, high, range, max))
            {
                return error;
            }
            if (min > max)
            {
                return fail(assignment, quoted(text) + " has MIN above MAX");
            }
            out = IntegerRange{ .min = min, .max = max };
            return {};
        }

        EnvironmentChoice read_environment(const Assignment &assignment)
        {
            const std::optional<size_t> index = word_index(assignment);
            if (!index)
            {
                return { .source = EnvironmentSource::File, .path = assignment.value };
            }
            // In the order of the option's words.
            constexpr std::array SOURCES = { EnvironmentSource::Auto, EnvironmentSource::Default,
                                             EnvironmentSource::None };
            return { .source = SOURCES.at(*index), .path = {} };
        }

        Error read_animation(const Assignment &assignment, AnimationChoice &out)
        {
            // The words are all, then none.
            if (const std::optional<size_t> index = word_index(assignment))
            {
                out = { .select = *index == 0 ? AnimationSelect::All : AnimationSelect::None, .item = {} };
                return {};
            }
            AnimationChoice choice{ .select = AnimationSelect::One, .item = {} };
            if (Error error = read_item(assignment, choice.item))
            {
                return error;
            }
            out = std::move(choice);
            return {};
        }

        Error read_optional_integer(const Assignment &assignment, const Range &range, std::optional<uint32_t> &out)
        {
            if (word_index(assignment))
            {
                out.reset();
                return {};
            }
            return read_integer(assignment, range, out);
        }

        constexpr Range POSITIVE{ .min = 0, .max = std::nullopt, .above = true };
        constexpr Range NON_NEGATIVE{ .min = 0, .max = std::nullopt };

        bool is_zero(const dvec3 &v)
        {
            return v.x == 0.0 && v.y == 0.0 && v.z == 0.0;
        }

        // A file name with no extension, or .png in any case.
        bool png_name(std::string_view name)
        {
            const size_t slash = name.find_last_of("/\\");
            const std::string_view file = slash == std::string_view::npos ? name : name.substr(slash + 1);
            const size_t period = file.rfind('.');
            if (period == std::string_view::npos || period == 0)
            {
                return true;
            }
            const std::string_view extension = file.substr(period + 1);
            return extension.size() == 3 &&
                   std::ranges::equal(
                       extension, std::string_view("png"), [](char a, char b) { return a == b || a == b - 'a' + 'A'; }
                   );
        }
    } // namespace

    platform::Expected<CommandLine, std::string> read_command_line(std::span<const std::string_view> args)
    {
        using platform::Unexpected;
        CommandLine line;
        bool only_files = false;
        for (size_t i = 0; i < args.size(); ++i)
        {
            const std::string_view arg = args[i];
            if (only_files || arg.size() < 2 || arg[0] != '-')
            {
                line.files.emplace_back(arg);
                continue;
            }
            if (arg == "--")
            {
                only_files = true;
                continue;
            }

            const OptionInfo *info = nullptr;
            std::string name;
            std::optional<std::string_view> attached;
            bool negated = false;
            if (arg[1] == '-')
            {
                const std::string_view body = arg.substr(2);
                const size_t equals = body.find('=');
                const std::string_view long_name = body.substr(0, equals);
                if (equals != std::string_view::npos)
                {
                    attached = body.substr(equals + 1);
                }
                name = "--";
                name += long_name;
                info = find_option(long_name);
                if (info == nullptr && long_name.starts_with("no-"))
                {
                    const OptionInfo *base = find_option(long_name.substr(3));
                    if (base != nullptr && base->kind == ValueKind::Switch)
                    {
                        info = base;
                        negated = true;
                    }
                }
                if (info == nullptr)
                {
                    return Unexpected{ "unknown option " + quoted(name) };
                }
            }
            else
            {
                info = find_short_option(arg[1]);
                name = arg.substr(0, 2);
                if (arg.size() > 2)
                {
                    attached = arg.substr(2);
                }
                // A short option without a value takes nothing after its letter: -hV is not -h -V.
                if (info == nullptr ||
                    (attached && (info->kind == ValueKind::Switch || info->kind == ValueKind::Command)))
                {
                    return Unexpected{ "unknown option " + quoted(arg) };
                }
            }

            if (info->kind == ValueKind::Switch || info->kind == ValueKind::Command)
            {
                if (attached)
                {
                    return Unexpected{ name + ": takes no value" };
                }
                switch (info->option)
                {
                case Option::Help:
                    line.help = true;
                    break;
                case Option::Version:
                    line.version = true;
                    break;
                case Option::Formats:
                    line.formats = true;
                    break;
                case Option::Info:
                    line.info = true;
                    break;
                case Option::NoConfig:
                    line.no_config = true;
                    line.config.reset();
                    break;
                default:
                    line.assignments.push_back({ .option = info, .value = {}, .negated = negated, .name = name });
                    break;
                }
                continue;
            }

            std::string_view value;
            if (attached)
            {
                value = *attached;
            }
            else if (i + 1 < args.size())
            {
                // The next argument is the value even when it starts with a dash, as in --pitch -30.
                value = args[++i];
            }
            else
            {
                return Unexpected{ name + ": needs a value" };
            }
            if (info->option == Option::Config)
            {
                if (value.empty())
                {
                    return Unexpected{ name + ": needs a value" };
                }
                line.config = std::string(value);
                line.no_config = false;
                continue;
            }
            line.assignments.push_back({ .option = info, .value = std::string(value), .negated = false, .name = name });
        }
        // A file with --formats reads as asking whether it is supported, which the list does not
        // answer. Checked here because main answers --formats before validate runs.
        if (line.formats && !line.help && !line.version && !line.files.empty())
        {
            return Unexpected{ "--formats takes no file" };
        }
        return line;
    }

    std::optional<std::string> apply(Settings &settings, const Assignment &assignment)
    {
        const OptionInfo &info = *assignment.option;
        if (info.kind == ValueKind::Command || info.option == Option::Config)
        {
            return assignment.name + " is not a setting";
        }
        if (info.kind == ValueKind::Switch)
        {
            if (!assignment.value.empty())
            {
                return fail(assignment, "takes no value");
            }
        }
        else
        {
            if (assignment.negated)
            {
                return assignment.name + " is not a switch";
            }
            if (assignment.value.empty())
            {
                return fail(assignment, "needs a value");
            }
        }

        const bool on = !assignment.negated;
        Settings &s = settings;
        const Assignment &a = assignment;
        switch (info.option)
        {
        // Files and modes
        case Option::Output:
            s.output = a.value;
            return {};
        case Option::OutputFps:
            return read_integer(a, { .min = 1, .max = 1000 }, s.output_fps);
        case Option::Size:
            return read_size(a, s.size);
        case Option::ScreenshotFile:
            s.screenshot_file = a.value;
            return {};
        case Option::ScreenshotSize:
            return read_size(a, s.screenshot_size);
        case Option::Up:
            return read_up(a, s.up);
        case Option::Watch:
            s.watch = on;
            return {};
        case Option::Input:
            s.input = on;
            return {};
        case Option::Threads:
            return read_integer(a, { .min = 1, .max = 1024 }, s.threads);

        // Rendering backend and terminal output
        case Option::Backend:
            return read_word(a, s.backend);
        case Option::Gpu:
            return read_auto_item(a, s.gpu);
        case Option::Graphics:
            return read_word(a, s.graphics);
        case Option::Color:
            return read_word(a, s.color);
        case Option::Glyphs:
            return read_word(a, s.glyphs);
        case Option::SixelColors:
            return read_auto_range(a, { .min = 2, .max = 256 }, s.sixel_colors);
        case Option::MaxFps:
            s.max_fps_given = true;
            return read_optional_integer(a, { .min = 1, .max = 1000 }, s.max_fps);
        case Option::TargetFps:
            return read_optional_integer(a, { .min = 1, .max = 1000 }, s.target_fps);
        case Option::MotionQuality:
            return read_auto_range(a, { .min = 1, .max = 100 }, s.motion_quality);
        case Option::Hud:
            s.hud = on;
            return {};
        case Option::ShowFps:
            s.show_fps = on;
            return {};
        case Option::Fxaa:
            s.fxaa = on;
            return {};
        case Option::Supersample:
            return read_optional_integer(a, { .min = 1, .max = 4 }, s.supersample);
        case Option::TransparentBackground:
            s.transparent_background = on;
            return {};

        // Look
        case Option::Style:
            return read_word(a, s.style);
        case Option::SolidLighting:
            return read_word(a, s.solid_lighting);
        case Option::SolidColor:
            return read_word(a, s.solid_color);
        case Option::Inspect:
            return read_word(a, s.inspect);
        case Option::FlatShading:
            s.flat_shading = on;
            return {};
        case Option::Edges:
            s.edges = on;
            return {};
        case Option::EdgeColor:
            return read_color(a, s.edge_color);
        case Option::Cull:
            s.cull = on;
            return {};
        case Option::BackfaceHighlight:
            s.backface_highlight = on;
            return {};
        case Option::Textures:
            s.textures = on;
            return {};
        case Option::SmoothAngle:
            return read_number(a, Range{ .min = 0, .max = 180 }, s.smooth_angle);
        case Option::PointSize:
            return read_number(a, Range{ .min = 0, .max = 64, .above = true }, s.point_size);
        case Option::PointShape:
            return read_word(a, s.point_shape);
        case Option::LineWidth:
            return read_number(a, Range{ .min = 0, .max = 16, .above = true }, s.line_width);
        case Option::Variant:
        {
            ItemRef item;
            if (Error error = read_item(a, item))
            {
                return error;
            }
            s.variant = std::move(item);
            return {};
        }

        // Lighting
        case Option::Environment:
            s.environment = read_environment(a);
            return {};
        case Option::EnvironmentIntensity:
            return read_number(a, Range{ .min = 0, .max = 1'000'000 }, s.environment_intensity);
        case Option::EnvironmentRotation:
            return read_number(a, std::nullopt, s.environment_rotation);
        case Option::SceneLights:
            s.scene_lights = on;
            return {};
        case Option::Headlight:
            s.headlight = on;
            return {};
        case Option::Shadows:
            s.shadows = on;
            return {};
        case Option::Ground:
            s.ground = on;
            return {};
        case Option::Ao:
            s.ao = on;
            return {};
        case Option::Exposure:
            return read_number(a, Range{ .min = -32, .max = 32 }, s.exposure);
        case Option::ToneMapping:
            return read_word(a, s.tone_mapping);
        case Option::Background:
            return read_word(a, s.background);
        case Option::BackgroundColor:
            return read_background_color(a, s.background_color);

        // Camera
        case Option::Camera:
            return read_auto_item(a, s.camera);
        case Option::View:
            return read_word(a, s.view.emplace());
        case Option::Yaw:
            return read_number(a, std::nullopt, s.yaw);
        case Option::Pitch:
            return read_number(a, std::nullopt, s.pitch.emplace());
        case Option::Zoom:
            return read_number(a, POSITIVE, s.zoom);
        case Option::CameraPosition:
            return read_vector(a, s.camera_position);
        case Option::CameraTarget:
            return read_vector(a, s.camera_target);
        case Option::CameraUp:
            return read_vector(a, s.camera_up);
        case Option::Projection:
            return read_word(a, s.projection);
        case Option::Fov:
            return read_number(a, Range{ .min = 1, .max = 179 }, s.fov);
        case Option::FirstPerson:
            s.first_person = on;
            return {};
        case Option::FirstPersonSpeed:
            return read_number(a, POSITIVE, s.first_person_speed);
        case Option::Spin:
            s.spin = on;
            return {};
        case Option::SpinSpeed:
            return read_number(a, NON_NEGATIVE, s.spin_speed);
        case Option::SpinDirection:
            return read_word(a, s.spin_direction);

        // Animation
        case Option::Animation:
            return read_animation(a, s.animation);
        case Option::Play:
            s.play = on;
            return {};
        case Option::AnimationSpeed:
            return read_number(a, std::nullopt, s.animation_speed);
        case Option::AnimationTime:
            return read_number(a, NON_NEGATIVE, s.animation_time);

        // Developer
        case Option::Bench:
            return read_integer(a, { .min = 1, .max = std::nullopt }, s.bench);
        case Option::BenchSize:
            return read_size(a, s.bench_size);
        case Option::BenchWarmup:
            return read_integer(a, NON_NEGATIVE, s.bench_warmup);
        case Option::BenchGraphics:
            return read_word(a, s.bench_graphics);
        case Option::BenchJson:
            s.bench_json = on;
            return {};
        case Option::GpuValidation:
            s.gpu_validation = on;
            return {};
        case Option::MaxAnisotropy:
            return read_integer(a, { .min = 1, .max = 8 }, s.max_anisotropy);

        // Commands and --config were turned away above.
        case Option::Info:
        case Option::Formats:
        case Option::Config:
        case Option::NoConfig:
        case Option::Help:
        case Option::Version:
            break;
        }
        return assignment.name + " is not a setting";
    }

    std::optional<std::string> validate(const Settings &settings, const CommandLine &line)
    {
        if (line.help || line.version || line.formats)
        {
            return std::nullopt;
        }
        if (line.files.empty())
        {
            return "no file given";
        }
        if (settings.output && line.files.size() > 1)
        {
            return "--output takes one file, but " + std::to_string(line.files.size()) + " were given";
        }
        if (settings.output && settings.bench)
        {
            return "--output and --bench cannot be used together";
        }
        if (settings.output && *settings.output != "-")
        {
            const auto output = FilenameTemplate::parse(*settings.output);
            if (!output)
            {
                return "--output " + *settings.output + ": " + output.error();
            }
            if (!png_name(*settings.output))
            {
                return "--output " + *settings.output +
                       ": the image is a PNG, so the name ends in .png or has no extension";
            }
            // A sequence renders until the animation passes its end, which a speed of 0 never does.
            if (output->has_frame() && !(settings.animation_speed != 0.0))
            {
                return "--output " + *settings.output + ": an image sequence needs a nonzero --animation-speed";
            }
        }
        const auto screenshot = FilenameTemplate::parse(settings.screenshot_file);
        if (!screenshot)
        {
            return "--screenshot-file " + settings.screenshot_file + ": " + screenshot.error();
        }
        if (!png_name(settings.screenshot_file))
        {
            return "--screenshot-file " + settings.screenshot_file +
                   ": the image is a PNG, so the name ends in .png or has no extension";
        }
        if (screenshot->has_frame())
        {
            return "--screenshot-file " + settings.screenshot_file +
                   ": {frame} names image sequences, which only "
                   "--output renders";
        }
        if (!settings.camera_position)
        {
            if (settings.camera_target)
            {
                return "--camera-target needs --camera-position";
            }
            if (settings.camera_up)
            {
                return "--camera-up needs --camera-position";
            }
            return std::nullopt;
        }
        if (settings.camera_up && is_zero(*settings.camera_up))
        {
            return "--camera-up is zero";
        }
        if (settings.camera_target)
        {
            if (is_zero(*settings.camera_target - *settings.camera_position))
            {
                return "--camera-target is the same point as --camera-position";
            }
            if (settings.camera_up &&
                is_zero(cross(*settings.camera_target - *settings.camera_position, *settings.camera_up)))
            {
                return "--camera-up is parallel to the view direction";
            }
        }
        return std::nullopt;
    }
} // namespace viewer
