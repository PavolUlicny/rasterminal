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
#include <limits>
#include <memory>
#include <numbers>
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

        // Keys already converted to the scene's time and value arrays, with each key's
        // ufbx_baked_key_flags.
        struct Keys
        {
            std::vector<double> times;
            std::vector<float> values;
            std::vector<uint32_t> flags;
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
            if (std::ranges::any_of(keys.values, [](float value) { return !std::isfinite(value); }))
            {
                return "not finite";
            }
            return nullptr;
        }

        // Adds one sampler and the channel driving it, or notes why the keys cannot be one. `owner`
        // names the animated object in notes, as "node 'Arm'".
        void add_channel(
            scene::Animation &animation,
            const std::string &owner,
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
                    "animation '" + animation.name + "': " + owner + " " + path + " keys are " + problem + ", dropped"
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

        // ufbx bakes a stepped segment as two keys at one time (UFBX_BAKE_STEP_HANDLING_IDENTICAL_TIME):
        // a STEP_LEFT key holding the old value before the step, or a STEP_RIGHT key starting the
        // next value right after a constant-next key. Each such edge moves one double off its key,
        // so Linear interpolation reproduces the step exactly. Next to time 0 that double is
        // subnormal, which a consumer that flushes subnormals reads as 0, so there the edge moves
        // to the smallest normal double on its side instead.
        void place_steps(Keys &keys, uint32_t components)
        {
            const auto nudge = [](double time, double toward)
            {
                const double next = std::nextafter(time, toward);
                return std::fabs(next) < std::numeric_limits<double>::min()
                           ? std::copysign(std::numeric_limits<double>::min(), toward)
                           : next;
            };
            const auto copy_values = [&](size_t from, size_t to)
            {
                std::copy_n(
                    keys.values.begin() + static_cast<std::ptrdiff_t>(from * components), components,
                    keys.values.begin() + static_cast<std::ptrdiff_t>(to * components)
                );
            };
            size_t kept = 0;
            for (size_t k = 0; k < keys.times.size(); k++)
            {
                double time = keys.times[k];
                if ((keys.flags[k] & UFBX_BAKED_KEY_STEP_LEFT) != 0)
                {
                    time = nudge(time, -std::numeric_limits<double>::infinity());
                    if (kept > 0 && !(time > keys.times[kept - 1]))
                    {
                        continue;
                    }
                }
                else if ((keys.flags[k] & UFBX_BAKED_KEY_STEP_RIGHT) != 0)
                {
                    time = nudge(time, std::numeric_limits<double>::infinity());
                    if (k + 1 < keys.times.size() && !(time < keys.times[k + 1]))
                    {
                        continue;
                    }
                }
                keys.times[kept] = time;
                keys.flags[kept] = keys.flags[k];
                copy_values(k, kept);
                kept++;
            }
            keys.times.resize(kept);
            keys.flags.resize(kept);
            keys.values.resize(kept * components);
        }

        // The first `count` keys of a baked list, `components` floats from each value through
        // `value`, with their steps placed.
        template <typename List, typename Value>
        Keys baked_keys(const List &list, size_t count, uint32_t components, Value value)
        {
            Keys keys;
            keys.times.resize(count);
            keys.flags.resize(count);
            keys.values.reserve(count * components);
            for (size_t i = 0; i < count; i++)
            {
                keys.times[i] = list.data[i].time;
                keys.flags[i] = static_cast<uint32_t>(list.data[i].flags);
                value(list.data[i].value, keys.values);
            }
            place_steps(keys, components);
            return keys;
        }

        void push_vec3(const ufbx_vec3 &value, std::vector<float> &out)
        {
            out.push_back(static_cast<float>(value.x));
            out.push_back(static_cast<float>(value.y));
            out.push_back(static_cast<float>(value.z));
        }

        Keys vec3_keys(const ufbx_baked_vec3_list &list, size_t count)
        {
            return baked_keys(list, count, 3, push_vec3);
        }

        Keys quat_keys(const ufbx_baked_quat_list &list, size_t count)
        {
            return baked_keys(
                list, count, 4,
                [](const ufbx_quat &value, std::vector<float> &out)
                {
                    out.push_back(static_cast<float>(value.x));
                    out.push_back(static_cast<float>(value.y));
                    out.push_back(static_cast<float>(value.z));
                    out.push_back(static_cast<float>(value.w));
                }
            );
        }

        // A baked property's keys, its first component mapped through `convert`.
        template <typename Convert> Keys scalar_keys(const ufbx_baked_prop &prop, Convert convert)
        {
            return baked_keys(
                prop.keys, key_count(prop.keys.count, prop.constant_value), 1,
                [&](const ufbx_vec3 &value, std::vector<float> &out)
                { out.push_back(static_cast<float>(convert(value.x))); }
            );
        }

        Keys color_keys(const ufbx_baked_prop &prop)
        {
            return vec3_keys(prop.keys, key_count(prop.keys.count, prop.constant_value));
        }

        // After place_steps, a stepped segment ends in a STEP_LEFT key one double before the next
        // key, holding the segment's value. When every segment steps or
        // holds its value, the keys without those edge keys are a Step sampler. A STEP_RIGHT
        // key (constant-next) jumps right after its key, which Step cannot express.
        scene::Interpolation fold_steps(Keys &keys, uint32_t components)
        {
            const auto edge = [&](size_t k) { return (keys.flags[k] & UFBX_BAKED_KEY_STEP_LEFT) != 0; };
            const auto same = [&](size_t a, size_t b)
            {
                const float *first = keys.values.data() + (a * components);
                return std::equal(first, first + components, keys.values.data() + (b * components));
            };
            if (std::ranges::any_of(
                    keys.flags, [](uint32_t flags) { return (flags & UFBX_BAKED_KEY_STEP_RIGHT) != 0; }
                ))
            {
                return scene::Interpolation::Linear;
            }
            bool stepped = false;
            size_t held = 0;
            for (size_t k = 1; k < keys.flags.size(); k++)
            {
                if (!same(held, k))
                {
                    if (edge(k) || !edge(k - 1))
                    {
                        return scene::Interpolation::Linear;
                    }
                    stepped = true;
                }
                if (!edge(k))
                {
                    held = k;
                }
            }
            if (!stepped)
            {
                return scene::Interpolation::Linear;
            }

            size_t kept = 0;
            for (size_t k = 0; k < keys.flags.size(); k++)
            {
                if (edge(k))
                {
                    continue;
                }
                keys.times[kept] = keys.times[k];
                std::copy_n(
                    keys.values.begin() + static_cast<std::ptrdiff_t>(k * components), components,
                    keys.values.begin() + static_cast<std::ptrdiff_t>(kept * components)
                );
                kept++;
            }
            keys.times.resize(kept);
            keys.values.resize(kept * components);
            return scene::Interpolation::Step;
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
                    blend.keys = scalar_keys(prop, [](double percent) { return percent; });
                    blends.push_back(std::move(blend));
                }
            }
            return blends;
        }

        // The percent at `time`, one of the union's key times, held at the channel's first and
        // last value outside its own key range.
        float percent_at(const BlendKeys &blend, double time) noexcept
        {
            const std::vector<double> &times = blend.keys.times;
            const std::vector<float> &values = blend.keys.values;
            if (time <= times.front())
            {
                return values.front();
            }
            if (time >= times.back())
            {
                return values.back();
            }
            const auto upper = std::ranges::upper_bound(times, time);
            const size_t b = static_cast<size_t>(upper - times.begin());
            if (times[b - 1] == time)
            {
                return values[b - 1];
            }
            const double span = times[b] - times[b - 1];
            const double ratio = (time - times[b - 1]) / span;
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
                const auto found = std::ranges::find_if(
                    blends, [channel = channels[t]](const BlendKeys &blend)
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
                        "animation '" + animation.name + "': node '" + node_name + "' blend channel '" +
                        text(blend->channel->name) + "' keys are " + problem + ", the node's weights are dropped"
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
            std::ranges::sort(keys.times);
            const auto [first, last] = std::ranges::unique(keys.times);
            keys.times.erase(first, last);

            keys.values.reserve(keys.times.size() * channels.size());
            for (const double time : keys.times)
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
                animation, "node '" + node_name + "'", "weights", std::move(keys),
                static_cast<uint32_t>(channels.size()), scene::Interpolation::Linear, static_cast<uint32_t>(node_index),
                scene::AnimationPath::Weights, ctx
            );
        }

        constexpr double kRadiansPerDegree = std::numbers::pi / 180.0;

        // A light property the scene animates through a KHR_lights_punctual pointer.
        bool add_light_channel(
            const ufbx_light &light,
            std::string_view name,
            const ufbx_baked_prop &prop,
            scene::Animation &animation,
            ImportContext &ctx
        )
        {
            const std::string owner = "light '" + text(light.name) + "'";
            const std::string base = "/extensions/KHR_lights_punctual/lights/" + std::to_string(light.typed_id);
            const auto add = [&](const char *path, Keys keys, uint32_t components, const std::string &pointer)
            {
                add_channel(
                    animation, owner, path, std::move(keys), components, scene::Interpolation::Linear, scene::NONE,
                    scene::AnimationPath::Pointer, ctx, base + pointer
                );
                return true;
            };
            if (name == "Intensity")
            {
                // FBX states percent, as read_light divides.
                return add("intensity", scalar_keys(prop, [](double v) { return v / 100.0; }), 1, "/intensity");
            }
            if (name == "Color")
            {
                return add("color", color_keys(prop), 3, "/color");
            }
            if (light.type == UFBX_LIGHT_SPOT && (name == "InnerAngle" || name == "OuterAngle"))
            {
                // Full cone angles in degrees, as read_light converts them.
                const auto half = [](double v) { return v * kRadiansPerDegree / 2.0; };
                return name == "InnerAngle" ? add("inner cone", scalar_keys(prop, half), 1, "/spot/innerConeAngle")
                                            : add("outer cone", scalar_keys(prop, half), 1, "/spot/outerConeAngle");
            }
            return false;
        }

        // A camera property that sets the vertical field of view under the camera's aperture
        // mode, converted as ufbx derives the static values read_camera reads.
        bool add_camera_channel(
            const ufbx_camera &camera,
            std::string_view name,
            const ufbx_baked_prop &prop,
            scene::Animation &animation,
            ImportContext &ctx
        )
        {
            if (camera.projection_mode != UFBX_PROJECTION_MODE_PERSPECTIVE)
            {
                return false;
            }
            const std::string owner = "camera '" + text(camera.name) + "'";
            const std::string pointer = "/cameras/" + std::to_string(camera.typed_id) + "/perspective/";
            Keys keys;
            switch (camera.aperture_mode)
            {
            case UFBX_APERTURE_MODE_VERTICAL:
                if (name != "FieldOfView")
                {
                    return false;
                }
                keys = scalar_keys(prop, [](double v) { return v * kRadiansPerDegree; });
                break;
            case UFBX_APERTURE_MODE_HORIZONTAL_AND_VERTICAL:
                if (name != "FieldOfViewY")
                {
                    return false;
                }
                keys = scalar_keys(prop, [](double v) { return v * kRadiansPerDegree; });
                // FieldOfViewX holds still while the vertical angle moves, so the aspect moves
                // with it. Linear keys are exact at the keys only, as the aspect is not linear
                // in the angle.
                add_channel(
                    animation, owner, "aspect ratio",
                    scalar_keys(
                        prop, [width = camera.field_of_view_tan.x](double v)
                        { return width / std::tan(v * kRadiansPerDegree / 2.0); }
                    ),
                    1, scene::Interpolation::Linear, scene::NONE, scene::AnimationPath::Pointer, ctx,
                    pointer + "aspectRatio"
                );
                break;
            case UFBX_APERTURE_MODE_HORIZONTAL:
                if (name != "FieldOfView")
                {
                    return false;
                }
                keys = scalar_keys(
                    prop, [aspect = camera.aspect_ratio](double v)
                    { return 2.0 * std::atan(std::tan(v * kRadiansPerDegree / 2.0) / aspect); }
                );
                break;
            case UFBX_APERTURE_MODE_FOCAL_LENGTH:
                if (name != "FocalLength")
                {
                    return false;
                }
                keys = scalar_keys(
                    prop, [height = camera.aperture_size_inch.y](double v)
                    { return 2.0 * std::atan(height / (v / 25.4) / 2.0); }
                );
                break;
            case UFBX_APERTURE_MODE_FORCE_32BIT:
                return false;
            }
            add_channel(
                animation, owner, "field of view", std::move(keys), 1, scene::Interpolation::Linear, scene::NONE,
                scene::AnimationPath::Pointer, ctx, pointer + "yfov"
            );
            return true;
        }

        // Whether a curve drives the property. Maya's animation layers name properties without one,
        // which ufbx bakes as 0.
        bool has_curve(const ufbx_anim &anim, const ufbx_element &element, const char *prop)
        {
            return std::any_of(
                anim.layers.data, anim.layers.data + anim.layers.count,
                [&](const ufbx_anim_layer *layer)
                {
                    const ufbx_anim_prop *found = ufbx_find_anim_prop(layer, &element, prop);
                    return found != nullptr && found->anim_value->curves[0] != nullptr;
                }
            );
        }

        // Whether any key hides the node.
        bool add_visibility_channel(
            const ufbx_node &node,
            const ufbx_baked_prop &prop,
            const scene::Scene &out,
            scene::Animation &animation,
            ImportContext &ctx
        )
        {
            // As for the static property, only 0 hides.
            Keys keys =
                scalar_keys(prop, [](double value) { return std::isfinite(value) && value != 0.0 ? 1.0 : 0.0; });
            const bool hides = std::ranges::find(keys.values, 0.0f) != keys.values.end();
            add_channel(
                animation, "node '" + out.nodes[node.typed_id].name + "'", "visibility", std::move(keys), 1,
                scene::Interpolation::Step, node.typed_id, scene::AnimationPath::Pointer, ctx,
                "/nodes/" + std::to_string(node.typed_id) + "/extensions/KHR_node_visibility/visible"
            );
            return hides;
        }

        // VisibilityInheritance 0 keeps a node shown while an ancestor is hidden, which the
        // scene cannot express. The node reader notes statically hidden ancestors; this notes
        // the ones the animation hides, indexed by node in `hiding`.
        void note_animated_inheritance(
            const ufbx_scene &fbx,
            const scene::Scene &out,
            const std::vector<char> &hiding,
            const scene::Animation &animation,
            ImportContext &ctx
        )
        {
            for (size_t i = 0; i < fbx.nodes.count; i++)
            {
                const ufbx_node &node = *fbx.nodes.data[i];
                if (!out.nodes[i].visible || ufbx_find_int(&node.props, "VisibilityInheritance", 1) != 0)
                {
                    continue;
                }
                for (const ufbx_node *parent = node.parent; parent != nullptr; parent = parent->parent)
                {
                    if (hiding[parent->typed_id] != 0)
                    {
                        ctx.diagnostics.note(
                            "animation '" + animation.name + "': node '" + out.nodes[i].name +
                            "' does not inherit its parent's visibility, hidden while '" +
                            out.nodes[parent->typed_id].name + "' is hidden"
                        );
                        break;
                    }
                }
            }
        }

        // A property that holds one value through the animation, the value the file stores
        // outside it, changes nothing.
        bool unchanged(const ufbx_element &element, const ufbx_baked_prop &prop)
        {
            if (!prop.constant_value || prop.keys.count == 0)
            {
                return false;
            }
            const ufbx_prop *stored = ufbx_find_prop_len(&element.props, prop.name.data, prop.name.length);
            const ufbx_vec3 &value = prop.keys.data[0].value;
            return stored != nullptr && stored->value_vec3.x == value.x && stored->value_vec3.y == value.y &&
                   stored->value_vec3.z == value.z;
        }

        const char *element_kind(ufbx_element_type type) noexcept
        {
            switch (type)
            {
            case UFBX_ELEMENT_NODE:
                return "node";
            case UFBX_ELEMENT_LIGHT:
                return "light";
            case UFBX_ELEMENT_CAMERA:
                return "camera";
            case UFBX_ELEMENT_MATERIAL:
                return "material";
            case UFBX_ELEMENT_TEXTURE:
                return "texture";
            default:
                return "object";
            }
        }

        // Pointer channels for the animated properties the scene holds outside node transforms
        // and morph weights; the rest are noted once per object.
        void add_property_channels(
            const ufbx_scene &fbx,
            const ufbx_anim &anim,
            const ufbx_baked_anim &baked,
            const scene::Scene &out,
            scene::Animation &animation,
            ImportContext &ctx
        )
        {
            std::vector<char> hiding;
            for (size_t e = 0; e < baked.elements.count; e++)
            {
                const ufbx_baked_element &element = baked.elements.data[e];
                if (element.element_id >= fbx.elements.count)
                {
                    continue;
                }
                const ufbx_element &source = *fbx.elements.data[element.element_id];
                // ufbx_bake_anim applies layer weights to the keys it bakes.
                if (source.type == UFBX_ELEMENT_ANIM_LAYER)
                {
                    continue;
                }
                std::string dropped;
                for (size_t p = 0; p < element.props.count; p++)
                {
                    const ufbx_baked_prop &prop = element.props.data[p];
                    const std::string name = text(prop.name);
                    if (prop.keys.count == 0)
                    {
                        continue;
                    }
                    bool held = false;
                    if (const ufbx_node *node = ufbx_as_node(&source); node != nullptr && name == "Visibility")
                    {
                        if (has_curve(anim, source, "Visibility") &&
                            add_visibility_channel(*node, prop, out, animation, ctx))
                        {
                            hiding.resize(fbx.nodes.count, 0);
                            hiding[node->typed_id] = 1;
                        }
                        held = true;
                    }
                    else if (source.type == UFBX_ELEMENT_BLEND_CHANNEL && name == "DeformPercent")
                    {
                        held = true;
                    }
                    else if (const ufbx_light *light = ufbx_as_light(&source); light != nullptr)
                    {
                        held = add_light_channel(*light, name, prop, animation, ctx);
                    }
                    else if (const ufbx_camera *camera = ufbx_as_camera(&source); camera != nullptr)
                    {
                        held = add_camera_channel(*camera, name, prop, animation, ctx);
                    }
                    if (!held && !unchanged(source, prop))
                    {
                        dropped += (dropped.empty() ? "" : ", ") + name;
                    }
                }
                if (!dropped.empty())
                {
                    ctx.diagnostics.note(
                        "animation '" + animation.name + "': " + element_kind(source.type) + " '" + text(source.name) +
                        "' animates " + dropped + ", which the scene does not hold, dropped"
                    );
                }
            }
            if (!hiding.empty())
            {
                note_animated_inheritance(fbx, out, hiding, animation, ctx);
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
            opts.step_handling = UFBX_BAKE_STEP_HANDLING_IDENTICAL_TIME;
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
                    const scene::Interpolation translation_interpolation = fold_steps(translation, 3);
                    add_channel(
                        animation, "node '" + node_name + "'", "translation", std::move(translation), 3,
                        translation_interpolation, node.typed_id, scene::AnimationPath::Translation, ctx
                    );
                }
                Keys rotation =
                    quat_keys(node.rotation_keys, key_count(node.rotation_keys.count, node.constant_rotation));
                if (!rotation.times.empty())
                {
                    const scene::Interpolation rotation_interpolation = fold_steps(rotation, 4);
                    add_channel(
                        animation, "node '" + node_name + "'", "rotation", std::move(rotation), 4,
                        rotation_interpolation, node.typed_id, scene::AnimationPath::Rotation, ctx
                    );
                }
                Keys scale = vec3_keys(node.scale_keys, key_count(node.scale_keys.count, node.constant_scale));
                if (!scale.times.empty())
                {
                    const scene::Interpolation scale_interpolation = fold_steps(scale, 3);
                    add_channel(
                        animation, "node '" + node_name + "'", "scale", std::move(scale), 3, scale_interpolation,
                        node.typed_id, scene::AnimationPath::Scale, ctx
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

            add_property_channels(fbx, *stack.anim, *baked, out, animation, ctx);
        }
    }
} // namespace importer::fbx

// NOLINTEND(cppcoreguidelines-pro-type-union-access)
