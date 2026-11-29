#include "src/import/formats/fbx_animation.h"

#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/import/formats/fbx_props.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ufbx.h"

// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) ufbx public structs store fields in anonymous unions

namespace importer::fbx
{
    namespace
    {
        using BakedAnimPtr = std::unique_ptr<ufbx_baked_anim, void (*)(ufbx_baked_anim *)>;

        // Keys already converted to the scene's float time and value arrays.
        struct Keys
        {
            std::vector<float> times;
            std::vector<float> values;
        };

        // Empty when the keys can be a sampler, otherwise the reason they cannot.
        const char *keys_problem(const Keys &keys) noexcept
        {
            for (size_t i = 0; i < keys.times.size(); i++)
            {
                if (!std::isfinite(keys.times[i]))
                {
                    return "not finite";
                }
                if (i > 0 && !(keys.times[i] > keys.times[i - 1]))
                {
                    return "not strictly increasing";
                }
            }
            if (std::any_of(keys.values.begin(), keys.values.end(), [](float value) { return !std::isfinite(value); }))
            {
                return "not finite";
            }
            return nullptr;
        }

        // Adds one sampler and the channel driving it, or notes why the keys cannot be one.
        void add_channel(
            scene::Animation &animation,
            const std::string &node_name,
            const char *path,
            Keys keys,
            uint32_t components,
            scene::Interpolation interpolation,
            uint32_t node,
            scene::AnimationPath channel_path,
            ImportContext &ctx,
            std::string pointer = {}
        )
        {
            if (const char *problem = keys_problem(keys); problem != nullptr)
            {
                ctx.diagnostics.note(
                    "animation '" + animation.name + "': node '" + node_name + "' " + path + " keys are " + problem +
                    ", dropped"
                );
                return;
            }

            scene::AnimationSampler sampler;
            sampler.components = components;
            sampler.interpolation = interpolation;
            sampler.times = std::move(keys.times);
            sampler.values = std::move(keys.values);

            scene::AnimationChannel channel;
            channel.sampler = static_cast<uint32_t>(animation.samplers.size());
            channel.node = node;
            channel.path = channel_path;
            channel.pointer = std::move(pointer);

            animation.samplers.push_back(std::move(sampler));
            animation.channels.push_back(std::move(channel));
        }

        // How many of a baked channel's keys the scene keeps: one for a constant channel.
        size_t key_count(size_t count, bool constant) noexcept
        {
            return constant ? std::min<size_t>(count, 1) : count;
        }

        Keys vec3_keys(const ufbx_baked_vec3_list &list, size_t count)
        {
            Keys keys;
            keys.times.resize(count);
            keys.values.reserve(count * 3);
            for (size_t i = 0; i < count; i++)
            {
                const ufbx_baked_vec3 &key = list.data[i];
                keys.times[i] = static_cast<float>(key.time);
                keys.values.push_back(static_cast<float>(key.value.x));
                keys.values.push_back(static_cast<float>(key.value.y));
                keys.values.push_back(static_cast<float>(key.value.z));
            }
            return keys;
        }

        Keys quat_keys(const ufbx_baked_quat_list &list, size_t count)
        {
            Keys keys;
            keys.times.resize(count);
            keys.values.reserve(count * 4);
            for (size_t i = 0; i < count; i++)
            {
                const ufbx_baked_quat &key = list.data[i];
                keys.times[i] = static_cast<float>(key.time);
                keys.values.push_back(static_cast<float>(key.value.x));
                keys.values.push_back(static_cast<float>(key.value.y));
                keys.values.push_back(static_cast<float>(key.value.z));
                keys.values.push_back(static_cast<float>(key.value.w));
            }
            return keys;
        }

        // A blend channel the animation drives, with its DeformPercent keys (0 to 100).
        struct BlendKeys
        {
            const ufbx_blend_channel *channel = nullptr;
            Keys keys;
        };

        std::vector<BlendKeys> read_blend_keys(const ufbx_scene &fbx, const ufbx_baked_anim &baked)
        {
            std::vector<BlendKeys> blends;
            for (size_t e = 0; e < baked.elements.count; e++)
            {
                const ufbx_baked_element &element = baked.elements.data[e];
                if (element.element_id >= fbx.elements.count)
                {
                    continue;
                }
                const ufbx_blend_channel *channel = ufbx_as_blend_channel(fbx.elements.data[element.element_id]);
                if (channel == nullptr)
                {
                    continue;
                }
                for (size_t p = 0; p < element.props.count; p++)
                {
                    const ufbx_baked_prop &prop = element.props.data[p];
                    if (text(prop.name) != "DeformPercent")
                    {
                        continue;
                    }
                    BlendKeys blend;
                    blend.channel = channel;
                    blend.keys.times.resize(prop.keys.count);
                    blend.keys.values.resize(prop.keys.count);
                    for (size_t k = 0; k < prop.keys.count; k++)
                    {
                        blend.keys.times[k] = static_cast<float>(prop.keys.data[k].time);
                        blend.keys.values[k] = static_cast<float>(prop.keys.data[k].value.x);
                    }
                    blends.push_back(std::move(blend));
                }
            }
            return blends;
        }

        // The percent at `time`, one of the union's key times, held at the channel's first and
        // last value outside its own key range.
        float percent_at(const BlendKeys &blend, float time) noexcept
        {
            const std::vector<float> &times = blend.keys.times;
            const std::vector<float> &values = blend.keys.values;
            if (time <= times.front())
            {
                return values.front();
            }
            if (time >= times.back())
            {
                return values.back();
            }
            const auto upper = std::upper_bound(times.begin(), times.end(), time);
            const size_t b = static_cast<size_t>(upper - times.begin());
            if (times[b - 1] == time)
            {
                return values[b - 1];
            }
            const double span = static_cast<double>(times[b]) - static_cast<double>(times[b - 1]);
            const double ratio = (static_cast<double>(time) - static_cast<double>(times[b - 1])) / span;
            return static_cast<float>(
                static_cast<double>(values[b - 1]) +
                ((static_cast<double>(values[b]) - static_cast<double>(values[b - 1])) * ratio)
            );
        }

        // One Weights channel per node whose mesh has an animated blend channel, with one value
        // per morph target, in the target order read_deformers built.
        void add_weights_channel(
            const scene::Scene &out,
            size_t node_index,
            const ufbx_mesh &mesh,
            const std::vector<BlendKeys> &blends,
            scene::Animation &animation,
            ImportContext &ctx
        )
        {
            std::vector<const ufbx_blend_channel *> channels;
            for (size_t d = 0; d < mesh.blend_deformers.count; d++)
            {
                const ufbx_blend_deformer &deformer = *mesh.blend_deformers.data[d];
                for (size_t c = 0; c < deformer.channels.count; c++)
                {
                    channels.push_back(deformer.channels.data[c]);
                }
            }
            if (channels.empty())
            {
                return;
            }

            std::vector<const BlendKeys *> animated(channels.size(), nullptr);
            bool any = false;
            for (size_t t = 0; t < channels.size(); t++)
            {
                const auto found = std::find_if(
                    blends.begin(), blends.end(), [channel = channels[t]](const BlendKeys &blend)
                    { return blend.channel == channel && !blend.keys.times.empty(); }
                );
                if (found != blends.end())
                {
                    animated[t] = &*found;
                    any = true;
                }
            }
            if (!any)
            {
                return;
            }

            const std::string &node_name = out.nodes[node_index].name;
            for (const BlendKeys *blend : animated)
            {
                if (blend == nullptr)
                {
                    continue;
                }
                if (const char *problem = keys_problem(blend->keys); problem != nullptr)
                {
                    ctx.diagnostics.note(
                        "animation '" + animation.name + "': node '" + node_name + "' weights keys are " + problem +
                        ", dropped"
                    );
                    return;
                }
            }

            Keys keys;
            for (const BlendKeys *blend : animated)
            {
                if (blend != nullptr)
                {
                    keys.times.insert(keys.times.end(), blend->keys.times.begin(), blend->keys.times.end());
                }
            }
            std::sort(keys.times.begin(), keys.times.end());
            keys.times.erase(std::unique(keys.times.begin(), keys.times.end()), keys.times.end());

            keys.values.reserve(keys.times.size() * channels.size());
            for (const float time : keys.times)
            {
                for (size_t t = 0; t < channels.size(); t++)
                {
                    if (animated[t] != nullptr)
                    {
                        keys.values.push_back(percent_at(*animated[t], time) / 100.0f);
                    }
                    else
                    {
                        keys.values.push_back(static_cast<float>(channels[t]->weight));
                    }
                }
            }

            add_channel(
                animation, node_name, "weights", std::move(keys), static_cast<uint32_t>(channels.size()),
                scene::Interpolation::Linear, static_cast<uint32_t>(node_index), scene::AnimationPath::Weights, ctx
            );
        }

        void add_visibility_channels(
            const ufbx_scene &fbx,
            const ufbx_baked_anim &baked,
            const scene::Scene &out,
            scene::Animation &animation,
            ImportContext &ctx
        )
        {
            for (size_t e = 0; e < baked.elements.count; e++)
            {
                const ufbx_baked_element &element = baked.elements.data[e];
                if (element.element_id >= fbx.elements.count)
                {
                    continue;
                }
                const ufbx_node *node = ufbx_as_node(fbx.elements.data[element.element_id]);
                if (node == nullptr)
                {
                    continue;
                }
                for (size_t p = 0; p < element.props.count; p++)
                {
                    const ufbx_baked_prop &prop = element.props.data[p];
                    if (text(prop.name) != "Visibility")
                    {
                        continue;
                    }

                    Keys keys;
                    keys.times.resize(prop.keys.count);
                    keys.values.resize(prop.keys.count);
                    for (size_t k = 0; k < prop.keys.count; k++)
                    {
                        keys.times[k] = static_cast<float>(prop.keys.data[k].time);
                        const double value = prop.keys.data[k].value.x;
                        // ufbx treats the property as an integer, so a truncated zero hides.
                        keys.values[k] = std::isfinite(value) && std::trunc(value) != 0.0 ? 1.0f : 0.0f;
                    }
                    if (!keys.times.empty())
                    {
                        add_channel(
                            animation, out.nodes[node->typed_id].name, "visibility", std::move(keys), 1,
                            scene::Interpolation::Step, node->typed_id, scene::AnimationPath::Pointer, ctx,
                            "/nodes/" + std::to_string(node->typed_id) + "/extensions/KHR_node_visibility/visible"
                        );
                    }
                }
            }
        }
    } // namespace

    namespace
    {
        // ufbx reads a stack's range from its own properties or, failing that, from the
        // FbxAnimStack template in Definitions, which states no range of this stack's.
        // Legacy takes add their times to the stack's own properties.
        bool authors_range(const ufbx_anim_stack &stack)
        {
            const auto own = [&](std::string_view name)
            {
                const ufbx_prop_list &list = stack.props.props;
                return std::any_of(
                    list.data, list.data + list.count, [&](const ufbx_prop &prop) { return text(prop.name) == name; }
                );
            };
            return (own("LocalStart") && own("LocalStop")) || (own("ReferenceStart") && own("ReferenceStop"));
        }
    } // namespace

    void read_animations(
        const ufbx_scene &fbx, const std::vector<const ufbx_mesh *> &mesh_sources, ImportContext &ctx, scene::Scene &out
    )
    {
        out.animations.resize(fbx.anim_stacks.count);
        for (size_t i = 0; i < fbx.anim_stacks.count; i++)
        {
            const ufbx_anim_stack &stack = *fbx.anim_stacks.data[i];
            scene::Animation &animation = out.animations[i];
            animation.name = text(stack.name);
            animation.extras.properties = properties(stack.props, true);

            if (stack.anim == nullptr)
            {
                ctx.diagnostics.note("animation '" + animation.name + "': no animation data, skipped");
                continue;
            }

            ufbx_bake_opts opts{};
            // Key reduction drops keys a linear interpolation reproduces, and a spherical one
            // for rotations, which is what the scene's Linear interpolation means.
            opts.key_reduction_enabled = true;
            opts.key_reduction_rotation = true;
            ufbx_error error{};
            const BakedAnimPtr baked(ufbx_bake_anim(&fbx, stack.anim, &opts, &error), ufbx_free_baked_anim);
            if (baked == nullptr)
            {
                ctx.diagnostics.note("animation '" + animation.name + "': " + text(error.description) + ", skipped");
                continue;
            }

            // ufbx leaves the playback range at 0 when no range is stated, and only a range that
            // begins before it ends is one.
            if (authors_range(stack) && baked->playback_time_begin < baked->playback_time_end)
            {
                animation.start = baked->playback_time_begin;
                animation.end = baked->playback_time_end;
            }

            for (size_t n = 0; n < baked->nodes.count; n++)
            {
                const ufbx_baked_node &node = baked->nodes.data[n];
                if (node.typed_id >= out.nodes.size())
                {
                    continue;
                }
                const std::string &node_name = out.nodes[node.typed_id].name;

                Keys translation =
                    vec3_keys(node.translation_keys, key_count(node.translation_keys.count, node.constant_translation));
                if (!translation.times.empty())
                {
                    add_channel(
                        animation, node_name, "translation", std::move(translation), 3, scene::Interpolation::Linear,
                        node.typed_id, scene::AnimationPath::Translation, ctx
                    );
                }
                Keys rotation =
                    quat_keys(node.rotation_keys, key_count(node.rotation_keys.count, node.constant_rotation));
                if (!rotation.times.empty())
                {
                    add_channel(
                        animation, node_name, "rotation", std::move(rotation), 4, scene::Interpolation::Linear,
                        node.typed_id, scene::AnimationPath::Rotation, ctx
                    );
                }
                Keys scale = vec3_keys(node.scale_keys, key_count(node.scale_keys.count, node.constant_scale));
                if (!scale.times.empty())
                {
                    add_channel(
                        animation, node_name, "scale", std::move(scale), 3, scene::Interpolation::Linear, node.typed_id,
                        scene::AnimationPath::Scale, ctx
                    );
                }
            }

            const std::vector<BlendKeys> blends = read_blend_keys(fbx, *baked);
            for (size_t n = 0; n < out.nodes.size(); n++)
            {
                const uint32_t mesh = out.nodes[n].mesh;
                if (mesh == scene::NONE || mesh >= mesh_sources.size() || mesh_sources[mesh] == nullptr)
                {
                    continue;
                }
                add_weights_channel(out, n, *mesh_sources[mesh], blends, animation, ctx);
            }

            add_visibility_channels(fbx, *baked, out, animation, ctx);
        }
    }
} // namespace importer::fbx

// NOLINTEND(cppcoreguidelines-pro-type-union-access)
