#include "src/import/formats/gltf_animation.h"

#include "src/import/context.h"
#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_extensions.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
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
                        scene::AnimationChannel channel;
                        channel.sampler =
                            static_cast<uint32_t>(cgltf_animation_sampler_index(&source, source_channel.sampler));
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
                    const uint32_t mesh = scene.nodes[node].mesh;
                    if (mesh == scene::NONE || scene.meshes[mesh].primitives.empty())
                    {
                        return "channel " + std::to_string(j) + " targets weights on a node without a mesh";
                    }
                    const size_t targets = scene.meshes[mesh].primitives[0].targets.size();
                    if (targets == 0)
                    {
                        return "channel " + std::to_string(j) + " targets weights on a mesh without morph targets";
                    }
                    components = static_cast<uint32_t>(targets);
                }
                if (needed[sampler] != 0 && needed[sampler] != components)
                {
                    return "sampler " + std::to_string(sampler) +
                           " is shared by channels that need different component counts";
                }
                needed[sampler] = components;

                scene::AnimationChannel channel;
                channel.sampler = static_cast<uint32_t>(sampler);
                channel.node = node;
                channel.path = animation_path;
                read_target_passthrough(data, source_channel, channel.extras);
                channels.push_back(std::move(channel));
            }

            out.samplers.resize(source.samplers_count);
            for (size_t k = 0; k < source.samplers_count; ++k)
            {
                const cgltf_animation_sampler &source_sampler = source.samplers[k];
                const std::string sampler_path = "sampler " + std::to_string(k);
                if (source_sampler.input == nullptr || source_sampler.output == nullptr)
                {
                    return sampler_path + " has no input or output accessor";
                }
                if (source_sampler.input->type != cgltf_type_scalar)
                {
                    return sampler_path + " input is not SCALAR";
                }

                scene::AnimationSampler &sampler = out.samplers[k];
                read_passthrough(
                    data, source_sampler.extras, source_sampler.extensions, source_sampler.extensions_count,
                    sampler.extras
                );
                std::string error;
                if (!read_floats(*source_sampler.input, sampler.times, budget, error))
                {
                    return std::string(sampler_path).append(" input: ").append(error);
                }
                for (size_t t = 0; t < sampler.times.size(); ++t)
                {
                    if (!std::isfinite(sampler.times[t]))
                    {
                        return sampler_path + " times are not finite";
                    }
                    if (t > 0 && !(sampler.times[t] > sampler.times[t - 1]))
                    {
                        return sampler_path + " times are not strictly increasing";
                    }
                }
                if (!read_floats(*source_sampler.output, sampler.values, budget, error))
                {
                    return std::string(sampler_path).append(" output: ").append(error);
                }

                sampler.interpolation = interpolation(source_sampler.interpolation);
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
