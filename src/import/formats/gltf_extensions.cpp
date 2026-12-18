#include "src/import/formats/gltf_extensions.h"

#include "src/import/context.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_json.h"
#include "src/math/linalg.h"
#include "src/scene/material.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cgltf.h"

namespace importer::gltf
{
    namespace
    {
        // The extensions this loader maps or parses itself. Sorted for binary_search.
        constexpr std::string_view SUPPORTED_EXTENSIONS[] = {
            "EXT_lights_image_based",
            "EXT_mesh_gpu_instancing",
            "EXT_meshopt_compression",
            "EXT_texture_webp",
            "KHR_animation_pointer",
            "KHR_draco_mesh_compression",
            "KHR_gaussian_splatting",
            "KHR_lights_punctual",
            "KHR_materials_anisotropy",
            "KHR_materials_clearcoat",
            "KHR_materials_diffuse_transmission",
            "KHR_materials_dispersion",
            "KHR_materials_emissive_strength",
            "KHR_materials_ior",
            "KHR_materials_iridescence",
            "KHR_materials_pbrSpecularGlossiness",
            "KHR_materials_sheen",
            "KHR_materials_specular",
            "KHR_materials_transmission",
            "KHR_materials_unlit",
            "KHR_materials_variants",
            "KHR_materials_volume",
            "KHR_materials_volume_scatter",
            "KHR_mesh_quantization",
            "KHR_meshopt_compression",
            "KHR_node_visibility",
            "KHR_texture_basisu",
            "KHR_texture_transform",
            "MSFT_lod",
            "MSFT_texture_dds",
        };

        std::string indexed_path(const char *kind, size_t index)
        {
            return std::string(kind) + ' ' + std::to_string(index);
        }

        // The raw JSON text of an extras value. cgltf's parsed copy drops the quotes around a
        // string, so the text comes from the token offsets, which are deprecated but the only
        // way to tell a string token from a bare value; a string's quotes are restored. The
        // text is read after unescape_json_strings, so `\u0041` comes back as `A`: the same
        // value, not the authored spelling.
        std::string extras_json(const cgltf_data &data, const cgltf_extras &extras)
        {
            const size_t start = extras.start_offset;
            const size_t end = extras.end_offset;
            if (data.json == nullptr || end < start || end > data.json_size)
            {
                return {};
            }
            const bool quoted = start > 0 && data.json[start - 1] == '"';
            std::string json;
            if (quoted)
            {
                json.push_back('"');
            }
            json.append(data.json + start, end - start);
            if (quoted)
            {
                json.push_back('"');
            }
            return json;
        }

        // A repeated key keeps its last value, as JsonValue::member does.
        int find_extension(const cgltf_extension *extensions, size_t count, std::string_view name)
        {
            for (size_t i = count; i > 0; --i)
            {
                if (json_text(extensions[i - 1].name) == name)
                {
                    return static_cast<int>(i - 1);
                }
            }
            return -1;
        }

        bool parse_body(const cgltf_extension &extension, const std::string &path, JsonValue &json, ImportContext &ctx)
        {
            std::string error;
            const std::string_view body =
                extension.data != nullptr ? std::string_view(extension.data) : std::string_view();
            if (!json.parse(body, error))
            {
                ctx.fail(path + ": " + json_text(extension.name) + " is not valid JSON: " + error);
                return false;
            }
            return true;
        }

        bool read_vec2(const JsonValue &json, int token, vec2 &out)
        {
            double x = 0.0;
            double y = 0.0;
            if (json.size(token) != 2 || !json.number(json.element(token, 0), x) ||
                !json.number(json.element(token, 1), y))
            {
                return false;
            }
            out = { static_cast<float>(x), static_cast<float>(y) };
            return true;
        }

        bool read_vec3(const JsonValue &json, int token, vec3 &out)
        {
            double x = 0.0;
            double y = 0.0;
            double z = 0.0;
            if (json.size(token) != 3 || !json.number(json.element(token, 0), x) ||
                !json.number(json.element(token, 1), y) || !json.number(json.element(token, 2), z))
            {
                return false;
            }
            out = { static_cast<float>(x), static_cast<float>(y), static_cast<float>(z) };
            return true;
        }

        // One glTF textureInfo, with KHR_texture_transform, under the same rules as the core
        // cgltf texture views. `path` names the texture-info field in failure messages.
        bool read_texture_info(
            const JsonValue &json,
            int token,
            const cgltf_data &data,
            const std::string &path,
            scene::TextureRef &out,
            ImportContext &ctx
        )
        {
            int64_t texture = -1;
            if (!json.integer(json.member(token, "index"), texture))
            {
                ctx.fail(path + " index is missing or not an integer");
                return false;
            }
            if (texture < 0 || static_cast<uint64_t>(texture) >= data.textures_count)
            {
                ctx.fail(path + " index is out of range");
                return false;
            }
            out.texture = static_cast<uint32_t>(texture);

            int64_t texcoord = 0;
            const int view_texcoord = json.member(token, "texCoord");
            if (view_texcoord >= 0 && !json.integer(view_texcoord, texcoord))
            {
                ctx.fail(path + " texCoord is not an integer");
                return false;
            }

            const int extensions = json.member(token, "extensions");
            const int transform = json.member(extensions, "KHR_texture_transform");
            if (transform >= 0)
            {
                scene::UvTransform uv;
                const int offset = json.member(transform, "offset");
                if (offset >= 0 && !read_vec2(json, offset, uv.offset))
                {
                    ctx.fail(path + " KHR_texture_transform offset is not 2 numbers");
                    return false;
                }
                const int rotation = json.member(transform, "rotation");
                if (rotation >= 0)
                {
                    double value = 0.0;
                    if (!json.number(rotation, value))
                    {
                        ctx.fail(path + " KHR_texture_transform rotation is not a number");
                        return false;
                    }
                    uv.rotation = static_cast<float>(value);
                }
                const int scale = json.member(transform, "scale");
                if (scale >= 0 && !read_vec2(json, scale, uv.scale))
                {
                    ctx.fail(path + " KHR_texture_transform scale is not 2 numbers");
                    return false;
                }
                const int transform_texcoord = json.member(transform, "texCoord");
                if (transform_texcoord >= 0 && !json.integer(transform_texcoord, texcoord))
                {
                    ctx.fail(path + " KHR_texture_transform texCoord is not an integer");
                    return false;
                }
                out.transform = uv;
            }
            if (texcoord < 0)
            {
                ctx.fail(path + " texCoord is negative");
                return false;
            }
            out.uv_set = static_cast<uint32_t>(texcoord);
            return true;
        }

        // MSFT_screencoverage, one entry per LOD level including the highest-detail node.
        bool read_screen_coverage(
            const cgltf_data &data,
            const cgltf_extras &extras,
            const std::string &path,
            std::vector<double> &out,
            bool &present,
            ImportContext &ctx
        )
        {
            present = false;
            JsonValue json;
            std::string error;
            if (!json.parse(extras_json(data, extras), error))
            {
                return true;
            }
            const int coverage = json.member(0, "MSFT_screencoverage");
            if (coverage < 0)
            {
                return true;
            }
            present = true;
            for (const int element : json.elements(coverage))
            {
                double value = 0.0;
                if (!json.number(element, value))
                {
                    ctx.fail(path + ": MSFT_screencoverage is not an array of numbers");
                    return false;
                }
                out.push_back(value);
            }
            return true;
        }

        bool
        read_lod(const cgltf_data &data, size_t index, const cgltf_node &source, scene::Node &out, ImportContext &ctx)
        {
            const std::string path = indexed_path("node", index);
            const int lod = find_extension(source.extensions, source.extensions_count, "MSFT_lod");
            if (lod < 0)
            {
                return true;
            }
            JsonValue json;
            if (!parse_body(source.extensions[static_cast<size_t>(lod)], path, json, ctx))
            {
                return false;
            }
            const int ids = json.member(0, "ids");
            if (ids < 0)
            {
                ctx.fail(path + ": MSFT_lod has no ids");
                return false;
            }

            scene::LodGroup group;
            group.levels.push_back(static_cast<uint32_t>(index));
            for (const int element : json.elements(ids))
            {
                int64_t id = 0;
                if (!json.integer(element, id))
                {
                    ctx.fail(path + ": MSFT_lod ids are not node indices");
                    return false;
                }
                if (id < 0 || static_cast<uint64_t>(id) >= data.nodes_count)
                {
                    ctx.fail(path + ": MSFT_lod id " + std::to_string(id) + " is out of range");
                    return false;
                }
                group.levels.push_back(static_cast<uint32_t>(id));
            }
            // Sorted, a repeat sits next to its first listing; equal nodes sort by position, so
            // the error names the earliest repeat.
            std::vector<std::pair<uint32_t, size_t>> sorted_levels(group.levels.size());
            for (size_t i = 0; i < group.levels.size(); i++)
            {
                sorted_levels[i] = { group.levels[i], i };
            }
            std::ranges::sort(sorted_levels);
            size_t repeat = group.levels.size();
            for (size_t i = 1; i < sorted_levels.size(); i++)
            {
                if (sorted_levels[i].first == sorted_levels[i - 1].first)
                {
                    repeat = std::min(repeat, sorted_levels[i].second);
                }
            }
            if (repeat < group.levels.size())
            {
                ctx.fail(path + ": MSFT_lod lists node " + std::to_string(group.levels[repeat]) + " twice");
                return false;
            }

            std::vector<double> coverage;
            bool has_coverage = false;
            if (!read_screen_coverage(data, source.extras, path, coverage, has_coverage, ctx))
            {
                return false;
            }
            if (has_coverage)
            {
                group.metric = scene::LodMetric::ScreenCoverage;
                const size_t levels = group.levels.size();
                const size_t thresholds = levels - 1;
                // Coverage shrinks from level to level and is never negative. The value after the
                // switches is where the group stops drawing; it is judged apart from them, so
                // either can be dropped alone.
                const auto ordered_through = [&coverage](size_t count)
                {
                    for (size_t i = 0; i < count; i++)
                    {
                        if (!(coverage[i] >= 0.0) || (i > 0 && coverage[i] > coverage[i - 1]))
                        {
                            return false;
                        }
                    }
                    return true;
                };
                const std::string counts = path + ": MSFT_screencoverage has " + std::to_string(coverage.size()) +
                                           " values for " + std::to_string(levels) + " LOD levels";
                if (coverage.size() < thresholds)
                {
                    ctx.diagnostics.note(counts + ", thresholds are empty");
                }
                else if (!ordered_through(thresholds))
                {
                    ctx.diagnostics.note(
                        path + ": MSFT_screencoverage values are negative or rise, thresholds are empty"
                    );
                }
                else
                {
                    group.thresholds.assign(
                        coverage.begin(), std::next(coverage.begin(), static_cast<std::ptrdiff_t>(thresholds))
                    );
                }
                if (coverage.size() > levels)
                {
                    ctx.diagnostics.note(counts + ", values after the cull value are ignored");
                }
                if (coverage.size() >= levels)
                {
                    const double cull = coverage[thresholds];
                    const auto switches = coverage.begin();
                    const auto switches_end = std::next(switches, static_cast<std::ptrdiff_t>(thresholds));
                    if (cull >= 0.0 && std::all_of(switches, switches_end, [cull](double at) { return cull <= at; }))
                    {
                        group.cull = cull;
                    }
                    else
                    {
                        ctx.diagnostics.note(
                            path + ": MSFT_screencoverage cull value is negative or above a switch, nothing is culled"
                        );
                    }
                }
            }
            out.lod = std::move(group);
            return true;
        }

        bool splat_float(const cgltf_accessor &accessor) noexcept
        {
            return accessor.component_type == cgltf_component_type_r_32f;
        }

        bool splat_snorm(const cgltf_accessor &accessor) noexcept
        {
            return accessor.normalized != 0 && (accessor.component_type == cgltf_component_type_r_8 ||
                                                accessor.component_type == cgltf_component_type_r_16);
        }

        bool splat_unsigned(const cgltf_accessor &accessor) noexcept
        {
            return accessor.component_type == cgltf_component_type_r_8u ||
                   accessor.component_type == cgltf_component_type_r_16u;
        }

        bool splat_unorm(const cgltf_accessor &accessor) noexcept
        {
            return accessor.normalized != 0 && splat_unsigned(accessor);
        }

        bool rotation_type(const cgltf_accessor &accessor) noexcept
        {
            return splat_float(accessor) || splat_snorm(accessor);
        }

        bool scale_type(const cgltf_accessor &accessor) noexcept
        {
            return splat_float(accessor) || splat_unsigned(accessor);
        }

        bool opacity_type(const cgltf_accessor &accessor) noexcept
        {
            return splat_float(accessor) || splat_unorm(accessor);
        }

        bool sh_type(const cgltf_accessor &accessor) noexcept
        {
            return splat_float(accessor);
        }

        const cgltf_attribute *find_attribute(const cgltf_primitive &primitive, std::string_view name)
        {
            for (size_t i = 0; i < primitive.attributes_count; ++i)
            {
                if (json_text(primitive.attributes[i].name) == name)
                {
                    return &primitive.attributes[i];
                }
            }
            return nullptr;
        }

        std::string splat_sh_name(unsigned degree, unsigned coefficient)
        {
            return "KHR_gaussian_splatting:SH_DEGREE_" + std::to_string(degree) + "_COEF_" +
                   std::to_string(coefficient);
        }

        bool check_splat_attribute(
            const cgltf_attribute *attribute,
            const char *name,
            cgltf_type type,
            bool (*allowed)(const cgltf_accessor &),
            std::string &reason
        )
        {
            if (attribute == nullptr)
            {
                reason = std::string(name) + " is missing";
                return false;
            }
            if (attribute->data == nullptr)
            {
                reason = std::string(name) + " has no accessor";
                return false;
            }
            if (attribute->data->type != type)
            {
                reason = std::string(name) + " has the wrong accessor type";
                return false;
            }
            if (!allowed(*attribute->data))
            {
                reason = std::string(name) + " has an unsupported component type";
                return false;
            }
            return true;
        }

        bool read_quaternion(const JsonValue &json, int token, scene::dquat &out, std::string &reason)
        {
            const int value = json.member(token, "rotation");
            if (value < 0)
            {
                return true;
            }
            if (json.size(value) != 4)
            {
                reason = "rotation is not 4 numbers";
                return false;
            }
            std::array<double, 4> parts = {};
            for (size_t i = 0; i < parts.size(); ++i)
            {
                if (!json.number(json.element(value, i), parts[i]))
                {
                    reason = "rotation is not 4 numbers";
                    return false;
                }
            }
            out = { parts[0], parts[1], parts[2], parts[3] };
            return true;
        }

        bool read_irradiance(const JsonValue &json, int token, std::array<vec3, 9> &out)
        {
            const int rows = json.member(token, "irradianceCoefficients");
            if (json.size(rows) != out.size())
            {
                return false;
            }
            std::array<vec3, 9> coefficients = {};
            for (size_t r = 0; r < coefficients.size(); ++r)
            {
                const int row = json.element(rows, r);
                if (json.size(row) != 3)
                {
                    return false;
                }
                std::array<double, 3> values = {};
                for (size_t c = 0; c < values.size(); ++c)
                {
                    if (!json.number(json.element(row, c), values[c]))
                    {
                        return false;
                    }
                }
                coefficients[r] = { static_cast<float>(values[0]), static_cast<float>(values[1]),
                                    static_cast<float>(values[2]) };
            }
            out = coefficients;
            return true;
        }

        bool read_specular_images(
            const JsonValue &json,
            int token,
            size_t image_count,
            std::vector<std::array<uint32_t, 6>> &out,
            std::string &reason
        )
        {
            const int mips = json.member(token, "specularImages");
            const std::vector<int> mip_tokens = json.elements(mips);
            const size_t mip_count = mip_tokens.size();
            if (mip_count == 0)
            {
                reason = "specularImages is missing, empty or not an array";
                return false;
            }
            std::vector<std::array<uint32_t, 6>> images;
            images.reserve(mip_count);
            for (size_t m = 0; m < mip_count; ++m)
            {
                const int mip = mip_tokens[m];
                if (json.size(mip) != 6)
                {
                    reason = "specularImages[" + std::to_string(m) + "] does not have 6 faces";
                    return false;
                }
                std::array<uint32_t, 6> faces = {};
                for (size_t f = 0; f < faces.size(); ++f)
                {
                    int64_t index = -1;
                    if (!json.integer(json.element(mip, f), index))
                    {
                        reason = "specularImages[" + std::to_string(m) + "][" + std::to_string(f) +
                                 "] is not an image index";
                        return false;
                    }
                    if (index < 0 || static_cast<uint64_t>(index) >= image_count)
                    {
                        reason = "specularImages[" + std::to_string(m) + "][" + std::to_string(f) + "] is out of range";
                        return false;
                    }
                    faces[f] = static_cast<uint32_t>(index);
                }
                images.push_back(faces);
            }
            out = std::move(images);
            return true;
        }

        bool read_image_based_light(
            const JsonValue &json, int token, size_t image_count, scene::ImageBasedLight &out, std::string &reason
        )
        {
            const int name = json.member(token, "name");
            if (name >= 0 && !json.string(name, out.name))
            {
                out.name.clear();
            }
            if (!read_quaternion(json, token, out.rotation, reason))
            {
                return false;
            }
            const int intensity = json.member(token, "intensity");
            if (intensity >= 0)
            {
                double value = 0.0;
                if (!json.number(intensity, value))
                {
                    reason = "intensity is not a number";
                    return false;
                }
                if (!(value >= 0.0) || value > static_cast<double>(std::numeric_limits<float>::max()))
                {
                    reason = "intensity is negative or too large";
                    return false;
                }
                out.intensity = static_cast<float>(value);
            }
            std::array<vec3, 9> coefficients = {};
            if (!read_irradiance(json, token, coefficients))
            {
                reason = "irradianceCoefficients is not 9 rows of 3 numbers";
                return false;
            }
            out.irradiance_coefficients = coefficients;
            int64_t size = 0;
            if (!json.integer(json.member(token, "specularImageSize"), size) || size <= 0)
            {
                reason = "specularImageSize is not a positive integer";
                return false;
            }
            out.extras.properties.push_back(scene::Property{ "specularImageSize", std::to_string(size) });
            return read_specular_images(json, token, image_count, out.specular_images, reason);
        }
    } // namespace

    bool check_required_extensions(const cgltf_data &data, ImportContext &ctx)
    {
        for (size_t i = 0; i < data.extensions_required_count; ++i)
        {
            const std::string name = json_text(data.extensions_required[i]);
            if (!std::ranges::binary_search(SUPPORTED_EXTENSIONS, std::string_view(name)))
            {
                ctx.fail("extension " + name + " is required but not supported");
                return false;
            }
        }
        return true;
    }

    bool extension_required(const cgltf_data &data, std::string_view name)
    {
        return std::any_of(
            data.extensions_required, data.extensions_required + data.extensions_required_count,
            [&](const char *required) { return json_text(required) == name; }
        );
    }

    bool may_degrade(const cgltf_data &data, std::string_view extension, const std::string &message, ImportContext &ctx)
    {
        if (extension_required(data, extension))
        {
            ctx.fail(message + ", and the file requires " + std::string(extension));
            return false;
        }
        ctx.diagnostics.note(message);
        return true;
    }

    GaussianSplat read_gaussian_splat(const cgltf_primitive &primitive)
    {
        GaussianSplat splat;
        const int extension =
            find_extension(primitive.extensions, primitive.extensions_count, "KHR_gaussian_splatting");
        if (extension < 0)
        {
            return splat;
        }
        splat.present = true;

        if (primitive.type != cgltf_primitive_type_points)
        {
            splat.reason = "mode is not POINTS";
            return splat;
        }

        const cgltf_extension &body = primitive.extensions[static_cast<size_t>(extension)];
        JsonValue json;
        std::string error;
        const std::string_view text = body.data != nullptr ? std::string_view(body.data) : std::string_view();
        if (!json.parse(text, error))
        {
            splat.reason = "the extension body is not valid JSON";
            return splat;
        }

        std::string kernel;
        if (!json.string(json.member(0, "kernel"), kernel))
        {
            splat.reason = "kernel is missing or not a string";
            return splat;
        }
        if (kernel != "ellipse")
        {
            splat.reason = R"(kernel ")" + kernel + R"(" is not "ellipse")";
            return splat;
        }

        std::string color_space;
        if (!json.string(json.member(0, "colorSpace"), color_space))
        {
            splat.reason = "colorSpace is missing or not a string";
            return splat;
        }
        if (color_space == "srgb_rec709_display")
        {
            splat.color_space = scene::ColorSpace::SRGB;
        }
        else if (color_space == "lin_rec709_display")
        {
            splat.color_space = scene::ColorSpace::Linear;
        }
        else
        {
            splat.reason = R"(colorSpace ")" + color_space + R"(" is not a defined value)";
            return splat;
        }

        splat.rotation = find_attribute(primitive, "KHR_gaussian_splatting:ROTATION");
        if (!check_splat_attribute(splat.rotation, "ROTATION", cgltf_type_vec4, rotation_type, splat.reason))
        {
            return splat;
        }
        splat.scale = find_attribute(primitive, "KHR_gaussian_splatting:SCALE");
        if (!check_splat_attribute(splat.scale, "SCALE", cgltf_type_vec3, scale_type, splat.reason))
        {
            return splat;
        }
        splat.opacity = find_attribute(primitive, "KHR_gaussian_splatting:OPACITY");
        if (!check_splat_attribute(splat.opacity, "OPACITY", cgltf_type_scalar, opacity_type, splat.reason))
        {
            return splat;
        }
        splat.base_color = find_attribute(primitive, "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0");
        if (!check_splat_attribute(splat.base_color, "SH_DEGREE_0_COEF_0", cgltf_type_vec3, sh_type, splat.reason))
        {
            return splat;
        }

        bool previous_degree = true;
        for (unsigned degree = 1; degree <= 3; ++degree)
        {
            const unsigned coefficient_count = (2 * degree) + 1;
            std::vector<const cgltf_attribute *> coefficients;
            coefficients.reserve(coefficient_count);
            bool complete = true;
            for (unsigned coefficient = 0; coefficient < coefficient_count; ++coefficient)
            {
                const cgltf_attribute *attribute = find_attribute(primitive, splat_sh_name(degree, coefficient));
                complete = complete && attribute != nullptr;
                coefficients.push_back(attribute);
            }
            const bool any =
                std::ranges::any_of(coefficients, [](const cgltf_attribute *entry) { return entry != nullptr; });
            const std::string degree_name = "SH_DEGREE_" + std::to_string(degree);
            if (any && !complete)
            {
                splat.reason = degree_name + " is incomplete";
                return splat;
            }
            if (!complete)
            {
                previous_degree = false;
                continue;
            }
            if (!previous_degree)
            {
                splat.reason = degree_name + " is present without SH_DEGREE_" + std::to_string(degree - 1);
                return splat;
            }
            for (unsigned coefficient = 0; coefficient < coefficient_count; ++coefficient)
            {
                const std::string name = degree_name + "_COEF_" + std::to_string(coefficient);
                if (!check_splat_attribute(
                        coefficients[coefficient], name.c_str(), cgltf_type_vec3, sh_type, splat.reason
                    ))
                {
                    return splat;
                }
                splat.sh.push_back(coefficients[coefficient]);
            }
        }
        return splat;
    }

    void read_passthrough(
        const cgltf_data &data,
        const cgltf_extras &extras,
        const cgltf_extension *extensions,
        size_t count,
        scene::Extras &out,
        std::initializer_list<std::string_view> mapped
    )
    {
        out.json = extras_json(data, extras);
        for (size_t i = 0; i < count; ++i)
        {
            const std::string name = json_text(extensions[i].name);
            const bool skipped = std::ranges::find(mapped, std::string_view(name)) != mapped.end();
            if (!skipped)
            {
                out.extensions.push_back(scene::Property{ name,
                                                          extensions[i].data != nullptr ? extensions[i].data : "" });
            }
        }
    }

    void read_document_extensions(const cgltf_data &data, scene::Scene &out)
    {
        read_passthrough(
            data, data.extras, data.data_extensions, data.data_extensions_count, out.extras,
            { "EXT_lights_image_based" }
        );
        std::string asset_extras = extras_json(data, data.asset.extras);
        if (!asset_extras.empty())
        {
            out.extras.properties.push_back(scene::Property{ "asset.extras", std::move(asset_extras) });
        }
        scene::Extras asset;
        read_passthrough(data, cgltf_extras{}, data.asset.extensions, data.asset.extensions_count, asset);
        for (scene::Property &extension : asset.extensions)
        {
            out.extras.properties.push_back(scene::Property{ "asset.extensions." + extension.name,
                                                             std::move(extension.value) });
        }
    }

    bool read_image_based_lights(const cgltf_data &data, scene::Scene &out, ImportContext &ctx)
    {
        const int extension =
            find_extension(data.data_extensions, data.data_extensions_count, "EXT_lights_image_based");
        if (extension < 0)
        {
            return true;
        }
        const cgltf_extension &body = data.data_extensions[static_cast<size_t>(extension)];
        JsonValue json;
        std::string error;
        const std::string_view text = body.data != nullptr ? std::string_view(body.data) : std::string_view();
        if (!json.parse(text, error))
        {
            return may_degrade(
                data, "EXT_lights_image_based", "EXT_lights_image_based is not valid JSON: " + error, ctx
            );
        }

        const int lights = json.member(0, "lights");
        const std::vector<int> light_tokens = json.elements(lights);
        out.image_based_lights.resize(light_tokens.size());
        for (size_t i = 0; i < light_tokens.size(); ++i)
        {
            std::string reason;
            scene::ImageBasedLight &light = out.image_based_lights[i];
            if (!read_image_based_light(json, light_tokens[i], data.images_count, light, reason))
            {
                light.specular_images.clear();
                if (!may_degrade(
                        data, "EXT_lights_image_based",
                        "image-based light " + std::to_string(i) + ": " + reason + ", skipped", ctx
                    ))
                {
                    return false;
                }
            }
        }
        return true;
    }

    bool read_scene_image_based_light(
        const cgltf_data &data,
        size_t index,
        const std::vector<scene::ImageBasedLight> &lights,
        scene::SceneRoot &out,
        ImportContext &ctx
    )
    {
        const cgltf_scene &source = data.scenes[index];
        const int extension = find_extension(source.extensions, source.extensions_count, "EXT_lights_image_based");
        if (extension < 0)
        {
            return true;
        }
        const auto degrade = [&](const std::string &message)
        { return may_degrade(data, "EXT_lights_image_based", message, ctx); };
        const std::string path = indexed_path("scene", index);
        const cgltf_extension &body = source.extensions[static_cast<size_t>(extension)];
        JsonValue json;
        std::string error;
        const std::string_view text = body.data != nullptr ? std::string_view(body.data) : std::string_view();
        if (!json.parse(text, error))
        {
            return degrade(path + ": EXT_lights_image_based is not valid JSON: " + error);
        }
        int64_t light = -1;
        if (!json.integer(json.member(0, "light"), light))
        {
            return degrade(path + ": EXT_lights_image_based light is missing or not an integer");
        }
        if (light < 0 || static_cast<uint64_t>(light) >= lights.size())
        {
            return degrade(path + ": EXT_lights_image_based light " + std::to_string(light) + " is out of range");
        }
        // Every light read whole has at least one level; a skipped one keeps its slot empty.
        if (lights[static_cast<size_t>(light)].specular_images.empty())
        {
            return degrade(path + ": EXT_lights_image_based light " + std::to_string(light) + " was skipped");
        }
        out.image_based_light = static_cast<uint32_t>(light);
        return true;
    }

    bool read_node_extensions(
        const cgltf_data &data, size_t index, const cgltf_node &source, scene::Node &out, ImportContext &ctx
    )
    {
        const std::string path = indexed_path("node", index);
        const int visibility = find_extension(source.extensions, source.extensions_count, "KHR_node_visibility");
        if (visibility >= 0)
        {
            JsonValue json;
            if (!parse_body(source.extensions[static_cast<size_t>(visibility)], path, json, ctx))
            {
                return false;
            }
            const int visible = json.member(0, "visible");
            if (visible >= 0)
            {
                bool value = true;
                if (!json.boolean(visible, value))
                {
                    ctx.fail(path + ": KHR_node_visibility visible is not a boolean");
                    return false;
                }
                out.visible = value;
            }
        }
        if (!read_lod(data, index, source, out, ctx))
        {
            return false;
        }
        read_passthrough(
            data, source.extras, source.extensions, source.extensions_count, out.extras,
            { "KHR_node_visibility", "MSFT_lod" }
        );
        return true;
    }

    bool read_material_extensions(
        const cgltf_data &data, size_t index, const cgltf_material &source, scene::Material &out, ImportContext &ctx
    )
    {
        // Material levels of detail have no scene field, so they pass through as raw JSON.
        if (find_extension(source.extensions, source.extensions_count, "MSFT_lod") >= 0 &&
            extension_required(data, "MSFT_lod"))
        {
            ctx.fail(indexed_path("material", index) + ": material MSFT_lod is required but not supported");
            return false;
        }
        const std::string path = indexed_path("material", index);
        const std::string extension_path = path + ": KHR_materials_volume_scatter";
        const int scatter = find_extension(source.extensions, source.extensions_count, "KHR_materials_volume_scatter");
        if (scatter >= 0)
        {
            JsonValue json;
            if (!parse_body(source.extensions[static_cast<size_t>(scatter)], path, json, ctx))
            {
                return false;
            }
            scene::VolumeScatter volume_scatter;

            int colour = json.member(0, "multiscatterColorFactor");
            const char *colour_name = "multiscatterColorFactor";
            if (colour < 0)
            {
                colour = json.member(0, "multiscatterColor");
                colour_name = "multiscatterColor";
            }
            if (colour >= 0)
            {
                vec3 value;
                if (!read_vec3(json, colour, value))
                {
                    ctx.fail(extension_path + " " + colour_name + " is not 3 numbers");
                    return false;
                }
                volume_scatter.multiscatter_color = value;
            }

            const int anisotropy = json.member(0, "scatterAnisotropy");
            if (anisotropy >= 0)
            {
                double value = 0.0;
                if (!json.number(anisotropy, value))
                {
                    ctx.fail(extension_path + " scatterAnisotropy is not a number");
                    return false;
                }
                volume_scatter.scatter_anisotropy = static_cast<float>(value);
            }

            const int texture = json.member(0, "multiscatterColorTexture");
            if (texture >= 0 && !read_texture_info(
                                    json, texture, data, extension_path + " multiscatterColorTexture",
                                    volume_scatter.multiscatter_color_texture, ctx
                                ))
            {
                return false;
            }
            out.volume_scatter = volume_scatter;
        }
        read_passthrough(
            data, source.extras, source.extensions, source.extensions_count, out.extras,
            { "KHR_materials_volume_scatter" }
        );
        return true;
    }

    bool read_texture_extensions(
        const cgltf_data &data, size_t index, const cgltf_texture &source, scene::Texture &out, ImportContext &ctx
    )
    {
        const std::string path = indexed_path("texture", index);
        const int dds = find_extension(source.extensions, source.extensions_count, "MSFT_texture_dds");
        if (dds >= 0)
        {
            JsonValue json;
            if (!parse_body(source.extensions[static_cast<size_t>(dds)], path, json, ctx))
            {
                return false;
            }
            int64_t image = -1;
            if (!json.integer(json.member(0, "source"), image))
            {
                ctx.fail(path + ": MSFT_texture_dds source is missing or not an integer");
                return false;
            }
            if (image < 0 || static_cast<uint64_t>(image) >= data.images_count)
            {
                ctx.fail(path + ": MSFT_texture_dds source is out of range");
                return false;
            }
            if (out.fallback == scene::NONE)
            {
                out.fallback = out.image;
            }
            out.image = static_cast<uint32_t>(image);
        }
        read_passthrough(
            data, source.extras, source.extensions, source.extensions_count, out.extras, { "MSFT_texture_dds" }
        );
        return true;
    }

    bool read_animation_pointer(const cgltf_animation_channel &channel, std::string &pointer, std::string &error)
    {
        pointer.clear();
        error.clear();
        const int extension = find_extension(channel.extensions, channel.extensions_count, "KHR_animation_pointer");
        if (extension < 0)
        {
            return false;
        }
        JsonValue json;
        std::string parse_error;
        const cgltf_extension &source = channel.extensions[static_cast<size_t>(extension)];
        const std::string_view body = source.data != nullptr ? std::string_view(source.data) : std::string_view();
        if (!json.parse(body, parse_error))
        {
            error = "KHR_animation_pointer is not valid JSON: " + parse_error;
            return false;
        }
        const int token = json.member(0, "pointer");
        if (token < 0)
        {
            error = "KHR_animation_pointer has no pointer";
            return false;
        }
        if (!json.string(token, pointer))
        {
            error = "KHR_animation_pointer pointer is not a string";
            return false;
        }
        if (pointer.empty())
        {
            error = "KHR_animation_pointer pointer is empty";
            return false;
        }
        return true;
    }
} // namespace importer::gltf
