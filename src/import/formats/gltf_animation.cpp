#include "src/import/formats/gltf_animation.h"

#include "src/import/context.h"
#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_extensions.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/scene/validate.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cgltf.h"

namespace importer::gltf
{
    namespace
    {
        scene::Interpolation interpolation(cgltf_interpolation_type type) noexcept
        {
            switch (type)
            {
            case cgltf_interpolation_type_step:
                return scene::Interpolation::Step;
            case cgltf_interpolation_type_cubic_spline:
                return scene::Interpolation::CubicSpline;
            case cgltf_interpolation_type_linear:
            case cgltf_interpolation_type_max_enum:
            default:
                return scene::Interpolation::Linear;
            }
        }

        bool scene_path(cgltf_animation_path_type type, scene::AnimationPath &out) noexcept
        {
            switch (type)
            {
            case cgltf_animation_path_type_translation:
                out = scene::AnimationPath::Translation;
                return true;
            case cgltf_animation_path_type_rotation:
                out = scene::AnimationPath::Rotation;
                return true;
            case cgltf_animation_path_type_scale:
                out = scene::AnimationPath::Scale;
                return true;
            case cgltf_animation_path_type_weights:
                out = scene::AnimationPath::Weights;
                return true;
            case cgltf_animation_path_type_invalid:
            case cgltf_animation_path_type_max_enum:
                break;
            }
            return false;
        }

        // Component count a node path fixes, 0 when the channel's sampler decides.
        uint32_t path_components(scene::AnimationPath path) noexcept
        {
            switch (path)
            {
            case scene::AnimationPath::Translation:
            case scene::AnimationPath::Scale:
                return 3;
            case scene::AnimationPath::Rotation:
                return 4;
            case scene::AnimationPath::Weights:
            case scene::AnimationPath::Pointer:
                return 0;
            }
            return 0;
        }

        cgltf_type path_type(scene::AnimationPath path) noexcept
        {
            switch (path)
            {
            case scene::AnimationPath::Translation:
            case scene::AnimationPath::Scale:
                return cgltf_type_vec3;
            case scene::AnimationPath::Rotation:
                return cgltf_type_vec4;
            case scene::AnimationPath::Weights:
                return cgltf_type_scalar;
            case scene::AnimationPath::Pointer:
                return cgltf_type_invalid;
            }
            return cgltf_type_invalid;
        }

        // Core node paths take float output, rotation and weights also normalized 8- and 16-bit
        // integers. KHR_animation_pointer converts any component type to float, but its
        // booleans must be unsigned bytes.
        enum class OutputComponents : uint8_t
        {
            Any,
            Float,
            FloatOrNormalized,
            UnsignedByte,
        };

        // Checks a channel's sampler output against its target. A missing output is left to the
        // sampler, which fails on it.
        std::string check_output(const cgltf_animation_sampler &sampler, cgltf_type type, OutputComponents allowed)
        {
            const cgltf_accessor *output = sampler.output;
            if (output == nullptr)
            {
                return {};
            }
            if (output->type != type)
            {
                return std::string("output is ") + type_name(output->type) + ", expected " + type_name(type);
            }
            const cgltf_component_type component = output->component_type;
            bool ok = true;
            switch (allowed)
            {
            case OutputComponents::Any:
                break;
            case OutputComponents::Float:
                ok = component == cgltf_component_type_r_32f;
                break;
            case OutputComponents::FloatOrNormalized:
                ok = component == cgltf_component_type_r_32f ||
                     (output->normalized != 0 &&
                      (component == cgltf_component_type_r_8 || component == cgltf_component_type_r_8u ||
                       component == cgltf_component_type_r_16 || component == cgltf_component_type_r_16u));
                break;
            case OutputComponents::UnsignedByte:
                ok = component == cgltf_component_type_r_8u;
                break;
            }
            if (!ok)
            {
                return std::string("output component type ") + (output->normalized != 0 ? "normalized " : "") +
                       component_type_name(component) + " is not allowed";
            }
            return {};
        }

        // What a pointer's target needs from its sampler: the value count per key, the output
        // accessor type, and whether the values are booleans. `known` is false for pointers
        // whose property type the importer does not model; their samplers keep the accessor's
        // type and component count.
        struct PointerTarget
        {
            bool known = false;
            uint32_t components = 0;
            cgltf_type type = cgltf_type_invalid;
            bool boolean = false;
        };

        // Weights of a mesh: one value per morph target, which every primitive shares.
        std::string morph_target_count(const scene::Scene &scene, uint32_t mesh, uint32_t &count)
        {
            if (mesh == scene::NONE || mesh >= scene.meshes.size() || scene.meshes[mesh].primitives.empty())
            {
                return "targets weights on a node without a mesh";
            }
            const size_t targets = scene.meshes[mesh].primitives[0].targets.size();
            if (targets == 0)
            {
                return "targets weights on a mesh without morph targets";
            }
            count = static_cast<uint32_t>(targets);
            return {};
        }

        // The KHR_animation_pointer properties whose type the scene fixes. Booleans from the
        // node extensions (KHR_node_visibility and the KHR_node_* interactivity flags) are
        // one value per key.
        std::string pointer_target(const std::string &pointer, const scene::Scene &scene, PointerTarget &out)
        {
            uint32_t node = scene::NONE;
            scene::AnimationPath path = scene::AnimationPath::Pointer;
            if (scene::node_pointer(pointer, node, path))
            {
                if (node >= scene.nodes.size())
                {
                    return "targets " + pointer + ", a node that does not exist";
                }
                out.known = true;
                out.type = path_type(path);
                if (path == scene::AnimationPath::Weights)
                {
                    return morph_target_count(scene, scene.nodes[node].mesh, out.components);
                }
                out.components = path_components(path);
                return {};
            }
            constexpr std::string_view kMeshes = "/meshes/";
            constexpr std::string_view kWeights = "/weights";
            const std::string_view text = pointer;
            if (text.size() > kMeshes.size() + kWeights.size() && text.starts_with(kMeshes) &&
                text.substr(text.size() - kWeights.size()) == kWeights)
            {
                const std::string_view digits =
                    text.substr(kMeshes.size(), text.size() - kMeshes.size() - kWeights.size());
                if (!digits.empty() && digits.size() <= 9 && (digits.size() == 1 || digits[0] != '0') &&
                    digits.find_first_not_of("0123456789") == std::string_view::npos)
                {
                    out.known = true;
                    out.type = cgltf_type_scalar;
                    return morph_target_count(
                        scene, static_cast<uint32_t>(std::stoul(std::string(digits))), out.components
                    );
                }
            }
            for (const std::string_view flag :
                 { "/extensions/KHR_node_visibility/visible", "/extensions/KHR_node_selectability/selectable",
                   "/extensions/KHR_node_hoverability/hoverable" })
            {
                if (text.starts_with("/nodes/") && text.size() > flag.size() &&
                    text.substr(text.size() - flag.size()) == flag)
                {
                    out.known = true;
                    out.components = 1;
                    out.type = cgltf_type_scalar;
                    out.boolean = true;
                    return {};
                }
            }
            return {};
        }

        // cgltf keeps the extras and unparsed extensions of a channel's target object and skips
        // the channel object's own, so the target's are kept, named as the target's, and the
        // channel's are not read.
        void read_target_passthrough(const cgltf_data &data, const cgltf_animation_channel &channel, scene::Extras &out)
        {
            scene::Extras target;
            read_passthrough(
                data, channel.extras, channel.extensions, channel.extensions_count, target, { "KHR_animation_pointer" }
            );
            if (!target.json.empty())
            {
                out.properties.push_back(scene::Property{ "target.extras", std::move(target.json) });
            }
            for (scene::Property &extension : target.extensions)
            {
                out.properties.push_back(scene::Property{ "target.extensions." + extension.name,
                                                          std::move(extension.value) });
            }
        }

        // Orders '/' before every other character, so the targets within another one directly
        // follow it.
        bool target_less(const std::string &a, const std::string &b)
        {
            const auto rank = [](char c) { return c == '/' ? 0 : static_cast<int>(static_cast<unsigned char>(c)) + 1; };
            return std::ranges::lexicographical_compare(a, b, {}, rank, rank);
        }

        // Fills `out` with the scene animation, or returns the reason it is malformed. On
        // success the channels whose target cgltf could not represent are reported as notes.
        std::string read_animation(
            const cgltf_data &data,
            const scene::Scene &scene,
            size_t index,
            const cgltf_animation &source,
            scene::Animation &out,
            ImportContext &ctx,
            ZeroFillBudget &budget
        )
        {
            out.name = json_text(source.name);
            read_passthrough(data, source.extras, source.extensions, source.extensions_count, out.extras);

            // The component count each sampler must carry, fixed by the channels driving it.
            std::vector<uint32_t> needed(source.samplers_count, 0);
            std::vector<uint8_t> boolean(source.samplers_count, 0);
            const auto require = [&](size_t sampler, uint32_t components, bool is_boolean) -> std::string
            {
                if ((needed[sampler] != 0 && needed[sampler] != components) ||
                    (needed[sampler] != 0 && (boolean[sampler] != 0) != is_boolean))
                {
                    return "sampler " + std::to_string(sampler) +
                           " is shared by channels that need different component counts or types";
                }
                needed[sampler] = components;
                boolean[sampler] = is_boolean ? 1 : 0;
                return {};
            };
            std::vector<size_t> skipped_channels;
            std::vector<size_t> unsupported_channels;
            std::vector<std::pair<size_t, uint32_t>> matrix_channels;
            std::vector<scene::AnimationChannel> channels;
            channels.reserve(source.channels_count);

            for (size_t j = 0; j < source.channels_count; ++j)
            {
                const cgltf_animation_channel &source_channel = source.channels[j];
                if (source_channel.target_node == nullptr)
                {
                    std::string pointer;
                    std::string pointer_error;
                    if (read_animation_pointer(source_channel, pointer, pointer_error))
                    {
                        if (source_channel.sampler == nullptr)
                        {
                            return "channel " + std::to_string(j) + " has no sampler";
                        }
                        uint32_t target = scene::NONE;
                        scene::AnimationPath target_path = scene::AnimationPath::Pointer;
                        if (scene::node_pointer(pointer, target, target_path) && target < scene.nodes.size() &&
                            target_path != scene::AnimationPath::Weights &&
                            scene.nodes[target].local.matrix.has_value())
                        {
                            matrix_channels.emplace_back(j, target);
                            continue;
                        }
                        const size_t sampler_index = cgltf_animation_sampler_index(&source, source_channel.sampler);
                        PointerTarget target_type;
                        std::string problem = pointer_target(pointer, scene, target_type);
                        if (problem.empty() && target_type.known)
                        {
                            problem = require(sampler_index, target_type.components, target_type.boolean);
                            if (problem.empty())
                            {
                                problem = check_output(
                                    *source_channel.sampler, target_type.type,
                                    target_type.boolean ? OutputComponents::UnsignedByte : OutputComponents::Any
                                );
                            }
                        }
                        if (!problem.empty())
                        {
                            return "channel " + std::to_string(j) + " " + problem;
                        }
                        scene::AnimationChannel channel;
                        channel.sampler = static_cast<uint32_t>(sampler_index);
                        channel.path = scene::AnimationPath::Pointer;
                        channel.pointer = std::move(pointer);
                        read_target_passthrough(data, source_channel, channel.extras);
                        channels.push_back(std::move(channel));
                    }
                    else if (!pointer_error.empty())
                    {
                        return "channel " + std::to_string(j) + ": " + pointer_error;
                    }
                    else
                    {
                        skipped_channels.push_back(j);
                    }
                    continue;
                }

                scene::AnimationPath animation_path = scene::AnimationPath::Translation;
                if (!scene_path(source_channel.target_path, animation_path))
                {
                    unsupported_channels.push_back(j);
                    continue;
                }
                if (source_channel.sampler == nullptr)
                {
                    return "channel " + std::to_string(j) + " has no sampler";
                }
                const size_t sampler = cgltf_animation_sampler_index(&source, source_channel.sampler);
                const auto node = static_cast<uint32_t>(cgltf_node_index(&data, source_channel.target_node));

                // glTF forbids transform channels on a matrix node, and the scene's transform
                // cannot hold both.
                const bool transform_path = animation_path == scene::AnimationPath::Translation ||
                                            animation_path == scene::AnimationPath::Rotation ||
                                            animation_path == scene::AnimationPath::Scale;
                if (transform_path && scene.nodes[node].local.matrix.has_value())
                {
                    matrix_channels.emplace_back(j, node);
                    continue;
                }

                uint32_t components = path_components(animation_path);
                if (animation_path == scene::AnimationPath::Weights)
                {
                    const std::string problem = morph_target_count(scene, scene.nodes[node].mesh, components);
                    if (!problem.empty())
                    {
                        return "channel " + std::to_string(j) + " " + problem;
                    }
                }
                std::string shared = require(sampler, components, false);
                if (!shared.empty())
                {
                    return shared;
                }
                const bool float_only = animation_path == scene::AnimationPath::Translation ||
                                        animation_path == scene::AnimationPath::Scale;
                const std::string output = check_output(
                    *source_channel.sampler, path_type(animation_path),
                    float_only ? OutputComponents::Float : OutputComponents::FloatOrNormalized
                );
                if (!output.empty())
                {
                    return "channel " + std::to_string(j) + " " + output;
                }

                scene::AnimationChannel channel;
                channel.sampler = static_cast<uint32_t>(sampler);
                channel.node = node;
                channel.path = animation_path;
                read_target_passthrough(data, source_channel, channel.extras);
                channels.push_back(std::move(channel));
            }

            std::vector<uint8_t> used(source.samplers_count, 0);
            for (const scene::AnimationChannel &channel : channels)
            {
                used[channel.sampler] = 1;
            }
            // A sampler that only skipped channels name stays empty, so the channel indices hold:
            // how many values its keys have is not known, and nothing plays it.
            out.samplers.resize(source.samplers_count);
            for (size_t k = 0; k < source.samplers_count; ++k)
            {
                if (used[k] == 0)
                {
                    continue;
                }
                const cgltf_animation_sampler &source_sampler = source.samplers[k];
                const std::string sampler_path = "sampler " + std::to_string(k);
                if (source_sampler.input == nullptr || source_sampler.output == nullptr)
                {
                    return sampler_path + " has no input or output accessor";
                }
                if (source_sampler.input->type != cgltf_type_scalar ||
                    source_sampler.input->component_type != cgltf_component_type_r_32f)
                {
                    return sampler_path + " input is not float SCALAR";
                }

                scene::AnimationSampler &sampler = out.samplers[k];
                read_passthrough(
                    data, source_sampler.extras, source_sampler.extensions, source_sampler.extensions_count,
                    sampler.extras
                );
                std::string error;
                std::vector<float> times;
                if (!read_floats(*source_sampler.input, times, budget, error))
                {
                    return std::string(sampler_path).append(" input: ").append(error);
                }
                sampler.times.assign(times.begin(), times.end());
                for (size_t t = 0; t < sampler.times.size(); ++t)
                {
                    if (!std::isfinite(sampler.times[t]))
                    {
                        return sampler_path + " times[" + std::to_string(t) + "] is not finite";
                    }
                    if (t > 0 && !(sampler.times[t] > sampler.times[t - 1]))
                    {
                        return sampler_path + " times are not strictly increasing at times[" + std::to_string(t) + "]";
                    }
                }
                if (!sampler.times.empty() && sampler.times[0] < 0.0)
                {
                    return sampler_path + " times start below 0";
                }
                if (!read_floats(*source_sampler.output, sampler.values, budget, error))
                {
                    return std::string(sampler_path).append(" output: ").append(error);
                }
                for (size_t v = 0; v < sampler.values.size(); ++v)
                {
                    if (!std::isfinite(sampler.values[v]))
                    {
                        return sampler_path + " values[" + std::to_string(v) + "] is not finite";
                    }
                }

                if (boolean[k] != 0)
                {
                    // KHR_animation_pointer stores booleans as unsigned bytes, any nonzero one
                    // true; the scene holds 0 or 1.
                    std::ranges::transform(
                        sampler.values, sampler.values.begin(), [](float value) { return value != 0.0f ? 1.0f : 0.0f; }
                    );
                }
                sampler.interpolation = interpolation(source_sampler.interpolation);
                if (boolean[k] != 0 && sampler.interpolation != scene::Interpolation::Step)
                {
                    return sampler_path + " drives a boolean and is not STEP";
                }
                if (sampler.interpolation == scene::Interpolation::CubicSpline && sampler.times.size() < 2)
                {
                    return sampler_path + " is CUBICSPLINE with fewer than two keys";
                }
                sampler.components =
                    needed[k] != 0 ? needed[k] : static_cast<uint32_t>(component_count(*source_sampler.output));
                const uint64_t per_key = sampler.interpolation == scene::Interpolation::CubicSpline
                                             ? uint64_t{ sampler.components } * 3
                                             : uint64_t{ sampler.components };
                if (per_key == 0 || sampler.values.size() % per_key != 0 ||
                    sampler.values.size() / per_key != sampler.times.size())
                {
                    return sampler_path + " has " + std::to_string(sampler.values.size()) + " values for " +
                           std::to_string(sampler.times.size()) + " keys of " + std::to_string(sampler.components) +
                           " components";
                }
            }

            for (const size_t j : skipped_channels)
            {
                ctx.diagnostics.note(
                    "animation " + std::to_string(index) + " channel " + std::to_string(j) +
                    ": no node target and no KHR_animation_pointer, skipped"
                );
            }
            for (const size_t j : unsupported_channels)
            {
                ctx.diagnostics.note(
                    "animation " + std::to_string(index) + " channel " + std::to_string(j) +
                    ": target path is not supported, skipped"
                );
            }
            for (const auto &[channel, node] : matrix_channels)
            {
                ctx.diagnostics.note(
                    "animation " + std::to_string(index) + " channel " + std::to_string(channel) + ": node " +
                    std::to_string(node) + " has a matrix, channel skipped"
                );
            }
            // glTF lets each property be animated by one channel per animation; a node path and a
            // pointer naming the same property count as the same target, and KHR_animation_pointer
            // forbids an array beside one of its elements (/nodes/0/weights and /nodes/0/weights/1).
            std::vector<std::string> targets;
            targets.reserve(channels.size());
            for (const scene::AnimationChannel &channel : channels)
            {
                if (channel.path == scene::AnimationPath::Pointer)
                {
                    targets.push_back(channel.pointer);
                    continue;
                }
                constexpr const char *kNames[] = { "translation", "rotation", "scale", "weights" };
                targets.push_back(
                    "/nodes/" + std::to_string(channel.node) + "/" + kNames[static_cast<size_t>(channel.path)]
                );
            }
            std::ranges::sort(targets, target_less);
            for (size_t t = 1; t < targets.size(); ++t)
            {
                const std::string &outer = targets[t - 1];
                const std::string &inner = targets[t];
                if (inner == outer)
                {
                    return "two channels target " + inner;
                }
                if (inner.starts_with(outer) && inner[outer.size()] == '/')
                {
                    return std::string("channels target both ")
                        .append(outer)
                        .append(" and ")
                        .append(inner)
                        .append(" within it");
                }
            }
            out.channels = std::move(channels);
            return {};
        }
    } // namespace

    void read_animations(const cgltf_data &data, scene::Scene &out, ImportContext &ctx, ZeroFillBudget &budget)
    {
        out.animations.resize(data.animations_count);
        for (size_t i = 0; i < data.animations_count; ++i)
        {
            scene::Animation animation;
            const std::string problem = read_animation(data, out, i, data.animations[i], animation, ctx, budget);
            // The whole animation goes: its other channels alone would play motion the file does
            // not describe, such as a rotation without the translation keyed with it.
            if (!problem.empty())
            {
                ctx.diagnostics.note("animation " + std::to_string(i) + ": " + problem + ", skipped");
                animation.channels.clear();
                animation.samplers.clear();
            }
            out.animations[i] = std::move(animation);
        }
    }
} // namespace importer::gltf
