#include "src/import/formats/gltf_animation.h"

#include "src/import/context.h"
#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_extensions.h"
#include "src/scene/animation_target.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <span>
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

        // The accessor type that holds `components` values per key.
        cgltf_type value_type(uint32_t components) noexcept
        {
            constexpr cgltf_type kTypes[] = { cgltf_type_scalar, cgltf_type_vec2, cgltf_type_vec3, cgltf_type_vec4 };
            return components >= 1 && components <= 4 ? kTypes[components - 1] : cgltf_type_invalid;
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

        // What a target needs from its sampler: how many values a key has, and the type of the output
        // accessor, where the weights of several morph targets are several scalars.
        struct Needs
        {
            uint32_t values = 0;
            cgltf_type type = cgltf_type_invalid;
        };

        // Fills `out`, or returns why the target takes no values.
        std::string target_needs(const scene::Scene &scene, const scene::AnimationTarget &target, Needs &out)
        {
            using Kind = scene::AnimationTarget::Kind;
            const uint32_t components = scene::target_components(target);
            out = { components, value_type(components) };
            if (target.kind != Kind::Weights && target.kind != Kind::Weight)
            {
                return {};
            }
            if (scene.nodes[target.index].mesh == scene::NONE)
            {
                return "targets weights on a node without a mesh";
            }
            const uint32_t count = scene::morph_target_count(scene, target.index);
            if (count == 0)
            {
                return "targets weights on a mesh without morph targets";
            }
            if (target.kind == Kind::Weight)
            {
                return target.field < count ? std::string() : "targets a weight past the mesh's morph targets";
            }
            out = { count, cgltf_type_scalar };
            return {};
        }

        bool ends_with_flag(std::string_view pointer, std::string_view flag)
        {
            return pointer.starts_with("/nodes/") && pointer.ends_with(flag);
        }

        // Flags of the interactivity extensions, which change nothing that is drawn.
        bool interaction_flag(std::string_view pointer)
        {
            return ends_with_flag(pointer, "/extensions/KHR_node_selectability/selectable") ||
                   ends_with_flag(pointer, "/extensions/KHR_node_hoverability/hoverable");
        }

        // Blender writes a dot where the object model has a slash.
        void fix_cone_angle(std::string &pointer)
        {
            const size_t spot = pointer.rfind("/spot.");
            if (spot != std::string::npos)
            {
                pointer[spot + 5] = '/';
            }
        }

        // The mesh of "/meshes/N/weights", which the object model had until January 2026.
        std::optional<uint32_t> weights_of_mesh(std::string_view pointer)
        {
            constexpr std::string_view kMeshes = "/meshes/";
            constexpr std::string_view kWeights = "/weights";
            if (pointer.size() <= kMeshes.size() + kWeights.size() || !pointer.starts_with(kMeshes) ||
                !pointer.ends_with(kWeights))
            {
                return std::nullopt;
            }
            const std::string_view digits =
                pointer.substr(kMeshes.size(), pointer.size() - kMeshes.size() - kWeights.size());
            if (digits.size() > 9 || (digits.size() > 1 && digits[0] == '0') ||
                digits.find_first_not_of("0123456789") != std::string_view::npos)
            {
                return std::nullopt;
            }
            return static_cast<uint32_t>(std::stoul(std::string(digits)));
        }

        // A channel that plays, with its number in the file.
        struct Playable
        {
            scene::AnimationChannel channel;
            scene::AnimationTarget target;
            size_t source = 0;
        };

        // glTF allows one channel per property and KHR_animation_pointer no array beside one of its
        // elements, but files have both, the sample AnimationPointerUVs among them. Of two channels
        // the later one wins. Removes the ones without effect, and adds the numbers of those that
        // another one overrides, in part or as a whole, to `overridden`.
        void remove_overridden(std::vector<Playable> &channels, std::vector<size_t> &overridden)
        {
            using Kind = scene::AnimationTarget::Kind;
            std::set<scene::AnimationTarget> later;
            std::vector<Playable> kept;
            kept.reserve(channels.size());
            for (size_t i = channels.size(); i-- > 0;)
            {
                const scene::AnimationTarget &target = channels[i].target;
                const uint32_t node = target.index;
                bool gone = later.contains(target);
                bool partly = false;
                if (target.kind == Kind::Weight)
                {
                    gone = gone || later.contains({ Kind::Weights, node });
                }
                else if (target.kind == Kind::Weights)
                {
                    const auto weight = later.lower_bound({ Kind::Weight, node, 0 });
                    partly = weight != later.end() && weight->kind == Kind::Weight && weight->index == node;
                }
                if (gone || partly)
                {
                    overridden.push_back(channels[i].source);
                }
                if (!gone)
                {
                    later.insert(target);
                    kept.push_back(std::move(channels[i]));
                }
            }
            std::ranges::reverse(kept);
            std::ranges::sort(overridden);
            channels = std::move(kept);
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

        // Fills `out` with the scene animation, or returns the reason it is malformed. On
        // success the channels that do not play are reported as notes. `default_weights` has, per mesh, the
        // nodes that take their morph weights from it.
        std::string read_animation(
            const cgltf_data &data,
            const scene::Scene &scene,
            size_t index,
            const cgltf_animation &source,
            std::span<const std::vector<uint32_t>> default_weights,
            scene::Animation &out,
            ImportContext &ctx,
            ZeroFillBudget &budget
        )
        {
            out.name = json_text(source.name);
            read_passthrough(data, source.extras, source.extensions, source.extensions_count, out.extras);

            // The values per key of each sampler, which the channels it drives decide.
            std::vector<uint32_t> needed(source.samplers_count, 0);
            const auto require = [&](size_t sampler, uint32_t values) -> std::string
            {
                if (needed[sampler] != 0 && needed[sampler] != values)
                {
                    return "shares sampler " + std::to_string(sampler) +
                           " with a channel that needs another number of values";
                }
                needed[sampler] = values;
                return {};
            };
            std::vector<size_t> skipped_channels;
            std::vector<size_t> unsupported_channels;
            std::vector<std::pair<size_t, uint32_t>> matrix_channels;
            std::vector<std::pair<size_t, std::string>> faulty_channels;
            std::vector<Playable> channels;
            channels.reserve(source.channels_count);
            // The channel of each "/meshes/N/weights", the last one when there are several.
            std::map<uint32_t, Playable> mesh_weights;
            std::vector<size_t> overridden;

            // Adds the channel of a pointer, or returns why it cannot play.
            const auto add_pointer = [&](size_t j, std::string pointer) -> std::string
            {
                const cgltf_animation_channel &source_channel = source.channels[j];
                const auto sampler =
                    static_cast<uint32_t>(cgltf_animation_sampler_index(&source, source_channel.sampler));
                scene::AnimationChannel channel;
                channel.sampler = sampler;
                if (const std::optional<uint32_t> mesh = weights_of_mesh(pointer))
                {
                    if (*mesh >= scene.meshes.size())
                    {
                        return "targets " + pointer + ", a mesh that does not exist";
                    }
                    const auto &primitives = scene.meshes[*mesh].primitives;
                    if (primitives.empty() || primitives[0].targets.empty())
                    {
                        return "targets weights on a mesh without morph targets";
                    }
                    std::string problem =
                        check_output(*source_channel.sampler, cgltf_type_scalar, OutputComponents::Any);
                    if (problem.empty())
                    {
                        problem = require(sampler, static_cast<uint32_t>(primitives[0].targets.size()));
                    }
                    if (problem.empty())
                    {
                        channel.path = scene::AnimationPath::Weights;
                        read_target_passthrough(data, source_channel, channel.extras);
                        const auto [entry, first] = mesh_weights.try_emplace(*mesh);
                        if (!first)
                        {
                            overridden.push_back(entry->second.source);
                        }
                        entry->second = { std::move(channel), {}, j };
                    }
                    return problem;
                }

                fix_cone_angle(pointer);
                channel.path = scene::AnimationPath::Pointer;
                channel.pointer = std::move(pointer);
                const scene::TargetLookup lookup = scene::animation_target(scene, channel);
                if (!lookup.target)
                {
                    return "targets " + channel.pointer + ", " + lookup.problem;
                }
                Needs needs;
                std::string problem = target_needs(scene, *lookup.target, needs);
                const bool boolean = lookup.target->kind == scene::AnimationTarget::Kind::Visible;
                if (problem.empty())
                {
                    problem = check_output(
                        *source_channel.sampler, needs.type,
                        boolean ? OutputComponents::UnsignedByte : OutputComponents::Any
                    );
                }
                if (problem.empty() && boolean &&
                    interpolation(source_channel.sampler->interpolation) != scene::Interpolation::Step)
                {
                    problem = "drives a boolean and is not STEP";
                }
                if (problem.empty())
                {
                    problem = require(sampler, needs.values);
                }
                if (problem.empty())
                {
                    read_target_passthrough(data, source_channel, channel.extras);
                    channels.push_back({ std::move(channel), *lookup.target, j });
                }
                return problem;
            };

            for (size_t j = 0; j < source.channels_count; ++j)
            {
                const cgltf_animation_channel &source_channel = source.channels[j];
                if (source_channel.target_node == nullptr)
                {
                    std::string pointer;
                    std::string problem;
                    if (read_animation_pointer(source_channel, pointer, problem))
                    {
                        if (source_channel.sampler == nullptr)
                        {
                            return "channel " + std::to_string(j) + " has no sampler";
                        }
                        if (interaction_flag(pointer))
                        {
                            continue;
                        }
                        problem = add_pointer(j, std::move(pointer));
                    }
                    else if (problem.empty())
                    {
                        skipped_channels.push_back(j);
                    }
                    if (!problem.empty())
                    {
                        faulty_channels.emplace_back(j, std::move(problem));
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

                scene::AnimationChannel channel;
                channel.sampler = static_cast<uint32_t>(sampler);
                channel.node = node;
                channel.path = animation_path;
                const scene::TargetLookup lookup = scene::animation_target(scene, channel);
                if (!lookup.target)
                {
                    return "channel " + std::to_string(j) + " targets " + lookup.problem;
                }
                Needs needs;
                std::string problem = target_needs(scene, *lookup.target, needs);
                if (problem.empty())
                {
                    problem = require(sampler, needs.values);
                }
                if (problem.empty())
                {
                    const bool float_only = animation_path == scene::AnimationPath::Translation ||
                                            animation_path == scene::AnimationPath::Scale;
                    problem = check_output(
                        *source_channel.sampler, needs.type,
                        float_only ? OutputComponents::Float : OutputComponents::FloatOrNormalized
                    );
                }
                if (!problem.empty())
                {
                    return "channel " + std::to_string(j) + " " + problem;
                }
                read_target_passthrough(data, source_channel, channel.extras);
                channels.push_back({ std::move(channel), *lookup.target, j });
            }

            remove_overridden(channels, overridden);
            // The weights of a mesh are the default of the nodes without their own, so what animates
            // a node's own comes later and wins.
            for (auto &[mesh, playable] : mesh_weights)
            {
                const std::vector<uint32_t> &nodes = default_weights[mesh];
                if (!budget.take(nodes.size() * sizeof(scene::AnimationChannel)))
                {
                    faulty_channels.emplace_back(playable.source, "moves too many nodes for the file's size");
                    continue;
                }
                for (const uint32_t node : nodes)
                {
                    scene::AnimationChannel channel = playable.channel;
                    channel.node = node;
                    // Once is enough: a copy per node would multiply what the file holds.
                    playable.channel.extras = {};
                    out.channels.push_back(std::move(channel));
                }
            }
            for (Playable &playable : channels)
            {
                out.channels.push_back(std::move(playable.channel));
            }

            std::vector<uint8_t> used(source.samplers_count, 0);
            for (const scene::AnimationChannel &channel : out.channels)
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

                sampler.interpolation = interpolation(source_sampler.interpolation);
                if (sampler.interpolation == scene::Interpolation::CubicSpline && sampler.times.size() < 2)
                {
                    return sampler_path + " is CUBICSPLINE with fewer than two keys";
                }
                sampler.components = needed[k];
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
            for (const auto &[channel, problem] : faulty_channels)
            {
                ctx.diagnostics.note(
                    "animation " + std::to_string(index) + " channel " + std::to_string(channel) + ": " + problem +
                    ", skipped"
                );
            }
            for (const size_t j : overridden)
            {
                ctx.diagnostics.note(
                    "animation " + std::to_string(index) + " channel " + std::to_string(j) +
                    ": a later channel animates the same property and wins"
                );
            }
            return {};
        }
    } // namespace

    void read_animations(const cgltf_data &data, scene::Scene &out, ImportContext &ctx, ZeroFillBudget &budget)
    {
        out.animations.resize(data.animations_count);
        std::vector<std::vector<uint32_t>> default_weights(out.meshes.size());
        for (uint32_t n = 0; n < out.nodes.size(); ++n)
        {
            if (out.nodes[n].mesh < out.meshes.size() && out.nodes[n].morph_weights.empty())
            {
                default_weights[out.nodes[n].mesh].push_back(n);
            }
        }
        for (size_t i = 0; i < data.animations_count; ++i)
        {
            scene::Animation animation;
            const std::string problem =
                read_animation(data, out, i, data.animations[i], default_weights, animation, ctx, budget);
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
