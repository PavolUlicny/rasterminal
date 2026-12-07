// rasterminal_compare A.png B.png [--limits parity|reference|MEAN,P99,SHARE] [--diff OUT.png]
//
// Prints the parity metric of two images as one JSON object. Exit 0 when the images pass the
// limits or none were given, 1 when they fail or their sizes differ, 2 on a usage or read error.

#include "src/import/decode/image_decode.h"
#include "src/import/resources.h"
#include "src/output/png/png.h"
#include "src/render/image.h"
#include "src/scene/image.h"
#include "src/terminal/cielab.h"
#include "tests/parity/image_diff.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    constexpr int FAILED = 1;
    constexpr int USAGE_ERROR = 2;
    constexpr std::string_view USAGE =
        "usage: rasterminal_compare A.png B.png [--limits parity|reference|MEAN,P99,SHARE] [--diff OUT.png]";

    int usage_error(const std::string &message)
    {
        std::fprintf(stderr, "rasterminal_compare: %s\n", message.c_str());
        return USAGE_ERROR;
    }

    bool parse_number(std::string_view text, double &out)
    {
        const std::string copy(text);
        char *end = nullptr;
        out = std::strtod(copy.c_str(), &end);
        return !copy.empty() && end == copy.c_str() + copy.size() && std::isfinite(out) && out >= 0.0;
    }

    std::optional<parity::Limits> parse_limits(std::string_view text)
    {
        if (text == "parity")
        {
            return parity::PARITY_LIMITS;
        }
        if (text == "reference")
        {
            return parity::REFERENCE_LIMITS;
        }
        const size_t first = text.find(',');
        const size_t second = first == std::string_view::npos ? first : text.find(',', first + 1);
        if (second == std::string_view::npos)
        {
            return std::nullopt;
        }
        parity::Limits limits;
        if (!parse_number(text.substr(0, first), limits.mean) ||
            !parse_number(text.substr(first + 1, second - first - 1), limits.p99) ||
            !parse_number(text.substr(second + 1), limits.share))
        {
            return std::nullopt;
        }
        return limits;
    }

    bool read_rgba8(const std::string &path, scene::Image &image, std::string &error)
    {
        std::vector<uint8_t> bytes;
        if (!importer::read_file(path, bytes))
        {
            error = path + ": cannot read the file";
            return false;
        }
        std::string reason;
        if (!importer::decode_image(bytes.data(), bytes.size(), image, reason))
        {
            error = path + ": " + reason;
            return false;
        }
        if (image.format != scene::PixelFormat::RGBA8 || image.levels.size() != 1)
        {
            error = path + ": not an 8-bit image with one level";
            return false;
        }
        return true;
    }

    std::string size_text(const scene::ImageLevel &level)
    {
        return std::to_string(level.width) + "x" + std::to_string(level.height);
    }

    // Image A's luminance at a quarter of its sRGB brightness as grey, with red raised to the
    // difference over 20 at full scale.
    bool write_diff(const scene::ImageLevel &a, const std::vector<float> &per_pixel, const std::string &path)
    {
        std::array<float, 256> lin{};
        for (size_t i = 0; i < lin.size(); ++i)
        {
            lin[i] = srgb_to_linear(static_cast<float>(i) / 255.0f);
        }
        // Grey by luminance in steps of 1/4096, finer than the 8-bit output needs.
        constexpr size_t STEPS = 4096;
        std::vector<uint8_t> grey_of(STEPS + 1);
        for (size_t i = 0; i <= STEPS; ++i)
        {
            const float encoded = linear_to_srgb(static_cast<float>(i) / static_cast<float>(STEPS));
            grey_of[i] = static_cast<uint8_t>(std::lround(0.25f * 255.0f * encoded));
        }

        std::vector<uint8_t> pixels(a.pixels.size());
        for (size_t i = 0; i < per_pixel.size(); ++i)
        {
            const uint8_t *p = a.pixels.data() + (i * 4);
            const float luminance = (0.2126729f * lin[p[0]]) + (0.7151522f * lin[p[1]]) + (0.0721750f * lin[p[2]]);
            const uint8_t grey =
                grey_of[std::min(STEPS, static_cast<size_t>(std::lround(luminance * static_cast<float>(STEPS))))];
            const auto red = static_cast<uint8_t>(std::lround(255.0f * std::min(1.0f, per_pixel[i] / 20.0f)));
            uint8_t *out = pixels.data() + (i * 4);
            out[0] = std::max(grey, red);
            out[1] = grey;
            out[2] = grey;
            out[3] = 255;
        }
        const render::Image image{
            .width = a.width,
            .height = a.height,
            .stride = static_cast<size_t>(a.width) * 4,
            .pixels = pixels.data(),
            .has_alpha = false,
        };
        std::string error;
        if (!output::write_png(image, path, error))
        {
            std::fprintf(stderr, "rasterminal_compare: %s\n", error.c_str());
            return false;
        }
        return true;
    }

    std::string number(double value)
    {
        std::array<char, 32> text{};
        std::snprintf(text.data(), text.size(), "%.4g", value);
        return text.data();
    }
} // namespace

int main(int argc, char *argv[])
{
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    std::vector<std::string> inputs;
    std::optional<parity::Limits> limits;
    std::string diff_path;
    for (size_t i = 0; i < args.size(); ++i)
    {
        const std::string_view arg = args[i];
        if (arg == "--limits" || arg == "--diff")
        {
            if (i + 1 == args.size())
            {
                return usage_error(std::string(arg) + " needs a value\n" + std::string(USAGE));
            }
            const std::string_view value = args[++i];
            if (arg == "--diff")
            {
                diff_path = value;
            }
            else
            {
                limits = parse_limits(value);
                if (!limits)
                {
                    return usage_error("bad limits '" + std::string(value) + "'\n" + std::string(USAGE));
                }
            }
        }
        else if (arg.starts_with("--"))
        {
            return usage_error("unknown option " + std::string(arg) + "\n" + std::string(USAGE));
        }
        else
        {
            inputs.emplace_back(arg);
        }
    }
    if (inputs.size() != 2)
    {
        return usage_error(std::string(USAGE));
    }

    scene::Image a;
    scene::Image b;
    std::string error;
    if (!read_rgba8(inputs[0], a, error) || !read_rgba8(inputs[1], b, error))
    {
        return usage_error(error);
    }
    const scene::ImageLevel &la = a.levels[0];
    const scene::ImageLevel &lb = b.levels[0];
    if (la.width != lb.width || la.height != lb.height)
    {
        std::printf("{\"error\": \"size %s against %s\"}\n", size_text(la).c_str(), size_text(lb).c_str());
        return FAILED;
    }

    std::vector<float> per_pixel;
    const parity::DiffStats stats = parity::compare(
        { .width = la.width, .height = la.height, .pixels = la.pixels.data() },
        { .width = lb.width, .height = lb.height, .pixels = lb.pixels.data() }, diff_path.empty() ? nullptr : &per_pixel
    );
    if (!diff_path.empty() && !write_diff(la, per_pixel, diff_path))
    {
        return USAGE_ERROR;
    }

    std::string json = std::string("{\"identical\": ") + (stats.identical ? "true" : "false") +
                       ", \"mean\": " + number(stats.mean) + ", \"p99\": " + number(stats.p99) +
                       ", \"max\": " + number(stats.max) + ", \"share\": " + number(stats.share);
    const bool pass = !limits || parity::within(stats, *limits);
    if (limits)
    {
        json += std::string(", \"pass\": ") + (pass ? "true" : "false");
    }
    std::printf("%s}\n", json.c_str());
    return pass ? 0 : FAILED;
}
