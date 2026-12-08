#include "src/viewer/info.h"

#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/import/import.h"
#include "src/import/resources.h"
#include "src/platform/stack_thread.h"
#include "src/platform/thread_pool.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <future>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

namespace viewer
{
    namespace
    {
        constexpr size_t MAX_ITEMS = 20;
        constexpr std::string_view INDENT = "  ";

        std::string count(size_t n, std::string_view singular, std::string_view plural)
        {
            std::string out = std::to_string(n);
            out += ' ';
            out += n == 1 ? singular : plural;
            return out;
        }

        // Names and notes print as the file stores them, except control characters, which would
        // break the report's lines.
        std::string text_from_file(std::string_view text)
        {
            std::string out(text);
            for (char &c : out)
            {
                const auto byte = static_cast<unsigned char>(c);
                if (byte < 0x20 || byte == 0x7f)
                {
                    c = '?';
                }
            }
            return out;
        }

        std::string name_of(std::string_view name)
        {
            return name.empty() ? "(unnamed)" : text_from_file(name);
        }

        // Three decimals at most, trailing zeros dropped. to_chars ignores the locale.
        std::string seconds(double value)
        {
            std::array<char, 64> buffer{};
            const auto [end, error] =
                std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, std::chars_format::fixed, 3);
            if (error != std::errc{})
            {
                return "?";
            }
            std::string out(buffer.data(), end);
            if (out.find('.') != std::string::npos)
            {
                out.erase(out.find_last_not_of('0') + 1);
                if (out.ends_with('.'))
                {
                    out.pop_back();
                }
            }
            if (out == "-0")
            {
                out = "0";
            }
            return out + " s";
        }

        enum class Numbering : uint8_t
        {
            Index, // "#<index> " first, the index the file and the options use
            None,
        };

        // "<heading>: <count><summary>", then one line per item up to MAX_ITEMS.
        template <class Item>
        void append_list(
            std::string &out,
            std::string_view heading,
            size_t n,
            std::string_view summary,
            Item item,
            Numbering numbering = Numbering::Index
        )
        {
            out += heading;
            out += ": ";
            out += std::to_string(n);
            out += summary;
            out += '\n';
            const size_t shown = std::min(n, MAX_ITEMS);
            for (size_t i = 0; i < shown; ++i)
            {
                out += INDENT;
                if (numbering == Numbering::Index)
                {
                    out += '#';
                    out += std::to_string(i);
                    out += ' ';
                }
                out += item(i);
                out += '\n';
            }
            if (n > shown)
            {
                out += INDENT;
                out += "... and ";
                out += std::to_string(n - shown);
                out += " more\n";
            }
        }

        struct GeometryCounts
        {
            size_t primitives = 0;
            size_t triangles = 0;
            size_t lines = 0;
            size_t points = 0;
            size_t vertices = 0;

            void add(const scene::Primitive &primitive)
            {
                const size_t corners =
                    primitive.indices.empty() ? primitive.vertices.positions.size() : primitive.indices.size();
                switch (primitive.topology)
                {
                case scene::Topology::Triangles:
                    triangles += corners / 3;
                    break;
                case scene::Topology::Lines:
                    lines += corners / 2;
                    break;
                case scene::Topology::Points:
                    points += corners;
                    break;
                }
                vertices += primitive.vertices.positions.size();
                ++primitives;
            }

            void add(const scene::Mesh &mesh)
            {
                for (const scene::Primitive &primitive : mesh.primitives)
                {
                    add(primitive);
                }
            }

            [[nodiscard]] std::string text() const
            {
                std::string out = count(primitives, "primitive", "primitives");
                out += ", " + count(triangles, "triangle", "triangles");
                if (lines > 0)
                {
                    out += ", " + count(lines, "line", "lines");
                }
                if (points > 0)
                {
                    out += ", " + count(points, "point", "points");
                }
                out += ", " + count(vertices, "vertex", "vertices");
                return out;
            }
        };

        std::string_view format_name(scene::PixelFormat format)
        {
            switch (format)
            {
            case scene::PixelFormat::RGBA8:
                return "RGBA8";
            case scene::PixelFormat::RGBA16:
                return "RGBA16";
            case scene::PixelFormat::RGBA32F:
                return "RGBA32F";
            }
            return "?";
        }

        std::string image_line(const scene::Image &image)
        {
            std::string out;
            if (!image.name.empty())
            {
                out = text_from_file(image.name);
            }
            else if (!image.uri.empty() && !importer::is_data_uri(image.uri))
            {
                out = text_from_file(image.uri);
            }
            else
            {
                out = "(unnamed)";
            }
            out += ": ";
            if (image.levels.empty())
            {
                return out + "not decoded";
            }
            out += std::to_string(image.levels[0].width);
            out += 'x';
            out += std::to_string(image.levels[0].height);
            out += ' ';
            out += format_name(image.format);
            if (image.levels.size() > 1)
            {
                out += ", " + count(image.levels.size(), "level", "levels");
            }
            return out;
        }

        std::string_view light_type(scene::LightType type)
        {
            switch (type)
            {
            case scene::LightType::Directional:
                return "directional";
            case scene::LightType::Point:
                return "point";
            case scene::LightType::Spot:
                return "spot";
            case scene::LightType::Area:
                return "area";
            case scene::LightType::Ambient:
                return "ambient";
            }
            return "?";
        }

        // The stated playback range, else from the earlier of 0 and the first key to the last key.
        double duration(const scene::Animation &animation)
        {
            if (std::isfinite(animation.start) && std::isfinite(animation.end))
            {
                return animation.end - animation.start;
            }
            double first = 0.0;
            double last = 0.0;
            bool any = false;
            for (const scene::AnimationSampler &sampler : animation.samplers)
            {
                if (sampler.times.empty())
                {
                    continue;
                }
                first = std::min(first, sampler.times.front());
                last = any ? std::max(last, sampler.times.back()) : sampler.times.back();
                any = true;
            }
            return any ? last - first : 0.0;
        }
    } // namespace

    std::string scene_report(const scene::Scene &scene, const importer::Diagnostics &notes)
    {
        std::string out = "Source: ";
        out += scene.source.format.empty() ? "unknown" : text_from_file(scene.source.format);
        if (!scene.source.version.empty())
        {
            out += ' ';
            out += text_from_file(scene.source.version);
        }
        out += '\n';
        if (!scene.source.generator.empty())
        {
            out += "Generator: " + text_from_file(scene.source.generator) + '\n';
        }

        append_list(
            out, "Scenes", scene.scenes.size(), "",
            [&](size_t i)
            {
                const scene::SceneRoot &root = scene.scenes[i];
                std::string line = name_of(root.name) + ": " + count(root.nodes.size(), "root node", "root nodes");
                if (scene.scenes.size() > 1 && i == scene.default_scene)
                {
                    line += " (default)";
                }
                return line;
            }
        );
        out += "Nodes: " + std::to_string(scene.nodes.size()) + '\n';

        GeometryCounts total;
        for (const scene::Mesh &mesh : scene.meshes)
        {
            total.add(mesh);
        }
        append_list(
            out, "Meshes", scene.meshes.size(), " (" + total.text() + ")",
            [&](size_t i)
            {
                GeometryCounts counts;
                counts.add(scene.meshes[i]);
                return name_of(scene.meshes[i].name) + ": " + counts.text();
            }
        );
        append_list(
            out, "Materials", scene.materials.size(), "", [&](size_t i) { return name_of(scene.materials[i].name); }
        );
        out += "Textures: " + std::to_string(scene.textures.size()) + '\n';
        append_list(out, "Images", scene.images.size(), "", [&](size_t i) { return image_line(scene.images[i]); });
        append_list(
            out, "Cameras", scene.cameras.size(), "",
            [&](size_t i)
            {
                const scene::Camera &camera = scene.cameras[i];
                return name_of(camera.name) + ": " +
                       (camera.projection == scene::Projection::Perspective ? "perspective" : "orthographic");
            }
        );
        append_list(
            out, "Lights", scene.lights.size(), "",
            [&](size_t i)
            {
                const scene::Light &light = scene.lights[i];
                return name_of(light.name) + ": " + std::string(light_type(light.type));
            }
        );
        append_list(
            out, "Image-based lights", scene.image_based_lights.size(), "",
            [&](size_t i) { return name_of(scene.image_based_lights[i].name); }
        );
        append_list(
            out, "Animations", scene.animations.size(), "",
            [&](size_t i)
            {
                const scene::Animation &animation = scene.animations[i];
                return name_of(animation.name) + ": " + seconds(duration(animation)) + ", " +
                       count(animation.channels.size(), "channel", "channels");
            }
        );
        append_list(
            out, "Skins", scene.skins.size(), "",
            [&](size_t i)
            {
                const scene::Skin &skin = scene.skins[i];
                return name_of(skin.name) + ": " + count(skin.joints.size(), "joint", "joints");
            }
        );
        append_list(out, "Variants", scene.variants.size(), "", [&](size_t i) { return name_of(scene.variants[i]); });
        // The kept messages cover every line shown: past MAX_MESSAGES, which exceeds MAX_ITEMS,
        // notes are only counted.
        append_list(
            out, "Notes", notes.messages().size() + notes.dropped(), "",
            [&](size_t i) { return text_from_file(notes.messages()[i]); }, Numbering::None
        );
        return out;
    }

    int print_info(std::span<const std::string> files, const Settings &settings, std::FILE *out, std::FILE *err)
    {
        const size_t threads = settings.threads.value_or(std::max(std::thread::hardware_concurrency(), 1u));
        platform::ThreadPool pool(threads);
        importer::ImportOptions options;
        options.pool = &pool;
        int status = 0;
        bool printed = false;
        for (const std::string &path : files)
        {
            platform::StackJob<importer::ImportResult> job(
                platform::LOAD_STACK_BYTES, [&] { return importer::import_scene(path, options); }
            );
            const importer::ImportResult result = job.result().get();
            if (!result.ok)
            {
                std::fflush(out);
                std::fprintf(err, "rasterminal: %s: %s\n", path.c_str(), result.error.c_str());
                status = 1;
                continue;
            }
            std::string report;
            if (printed)
            {
                report += '\n';
            }
            if (files.size() > 1)
            {
                report += "== " + path + '\n';
            }
            report += scene_report(result.scene, result.diagnostics);
            std::fputs(report.c_str(), out);
            printed = true;
        }
        std::fflush(out);
        return status;
    }
} // namespace viewer
