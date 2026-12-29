#include "src/frame/animation.h"

#include "src/frame/frame_input.h"
#include "src/math/dlinalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/animation_target.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace frame
{
    namespace
    {
        PlaybackRange range_of(const scene::Animation &animation)
        {
            if (!std::isnan(animation.start) && !std::isnan(animation.end))
            {
                return { animation.start, animation.end };
            }
            double first = std::numeric_limits<double>::infinity();
            double last = -std::numeric_limits<double>::infinity();
            for (const scene::AnimationSampler &sampler : animation.samplers)
            {
                if (!sampler.times.empty())
                {
                    first = std::min(first, sampler.times.front());
                    last = std::max(last, sampler.times.back());
                }
            }
            if (first > last)
            {
                return {};
            }
            return { std::min(0.0, first), last };
        }
    } // namespace

    PlaybackRange playback_range(const scene::Scene &scene, uint32_t animation)
    {
        if (animation < scene.animations.size())
        {
            return range_of(scene.animations[animation]);
        }
        if (animation != ALL_ANIMATIONS || scene.animations.empty())
        {
            return {};
        }
        PlaybackRange all = range_of(scene.animations.front());
        for (const scene::Animation &a : scene.animations)
        {
            const PlaybackRange r = range_of(a);
            all.start = std::min(all.start, r.start);
            all.end = std::max(all.end, r.end);
        }
        return all;
    }

    bool animations_independent(const scene::Scene &scene)
    {
        using Kind = scene::AnimationTarget::Kind;
        std::map<scene::AnimationTarget, size_t> owners;
        for (size_t a = 0; a < scene.animations.size(); ++a)
        {
            for (const scene::AnimationChannel &channel : scene.animations[a].channels)
            {
                const std::optional<scene::AnimationTarget> target = scene::animation_target(scene, channel).target;
                if (target && owners.try_emplace(*target, a).first->second != a)
                {
                    return false;
                }
            }
        }
        // All weights of a node overlap each single one.
        return std::ranges::none_of(
            owners,
            [&](const auto &all)
            {
                const uint32_t node = all.first.index;
                return all.first.kind == Kind::Weights && std::any_of(
                                                              owners.lower_bound({ Kind::Weight, node, 0 }),
                                                              owners.upper_bound({ Kind::Weight, node, scene::NONE }),
                                                              [&](const auto &one) { return one.second != all.second; }
                                                          );
            }
        );
    }
} // namespace frame

namespace frame::detail
{
    namespace
    {
        using Kind = scene::AnimationTarget::Kind;

        // The segment [times[k], times[k + 1]) holding t, for t strictly inside the keys. The
        // neighbors of the last segment are tried before a binary search.
        uint32_t find_segment(std::span<const double> times, double t, uint32_t &key)
        {
            const auto holds = [&](size_t k) { return k + 1 < times.size() && times[k] <= t && t < times[k + 1]; };
            if (holds(key))
            {
                return key;
            }
            if (holds(size_t{ key } + 1))
            {
                return ++key;
            }
            if (key > 0 && holds(key - 1))
            {
                return --key;
            }
            const auto upper = std::ranges::upper_bound(times, t);
            key = static_cast<uint32_t>(upper - times.begin() - 1);
            return key;
        }

        dquat quat_at(std::span<const float> values, size_t offset) noexcept
        {
            return { static_cast<double>(values[offset]), static_cast<double>(values[offset + 1]),
                     static_cast<double>(values[offset + 2]), static_cast<double>(values[offset + 3]) };
        }
    } // namespace

    double playback_time(const PlaybackRange &range, double time) noexcept
    {
        const double span = range.end - range.start;
        if (!(span > 0.0) || !std::isfinite(span) || !std::isfinite(time))
        {
            return range.start;
        }
        double m = std::fmod(time, span);
        if (m < 0.0)
        {
            m += span;
        }
        // A tiny negative remainder plus the span rounds to the span itself.
        if (m >= span)
        {
            m = 0.0;
        }
        return range.start + m;
    }

    void sample(const scene::AnimationSampler &sampler, double t, bool rotation, uint32_t &key, std::span<double> out)
    {
        const std::span<const double> times(sampler.times);
        const std::span<const float> values(sampler.values);
        const size_t c = sampler.components;
        const bool cubic = sampler.interpolation == scene::Interpolation::CubicSpline;
        const size_t stride = cubic ? 3 * c : c;
        const size_t value_offset = cubic ? c : 0; // a cubic key is in-tangent, value, out-tangent
        const auto copy_key = [&](size_t k)
        {
            for (size_t i = 0; i < c; ++i)
            {
                out[i] = static_cast<double>(values[(k * stride) + value_offset + i]);
            }
        };

        const size_t n = times.size();
        if (n == 1 || t <= times.front())
        {
            copy_key(0);
            return;
        }
        if (t >= times.back())
        {
            copy_key(n - 1);
            return;
        }
        const size_t k = find_segment(times, t, key);
        const double dt = times[k + 1] - times[k];
        const double u = (t - times[k]) / dt;
        switch (sampler.interpolation)
        {
        case scene::Interpolation::Step:
            copy_key(k);
            return;
        case scene::Interpolation::Linear:
            if (rotation && c == 4)
            {
                const dquat q = slerp(quat_at(values, k * stride), quat_at(values, (k + 1) * stride), u);
                out[0] = q.x;
                out[1] = q.y;
                out[2] = q.z;
                out[3] = q.w;
                return;
            }
            for (size_t i = 0; i < c; ++i)
            {
                const auto a = static_cast<double>(values[(k * stride) + i]);
                const auto b = static_cast<double>(values[((k + 1) * stride) + i]);
                out[i] = a + ((b - a) * u);
            }
            return;
        case scene::Interpolation::CubicSpline:
            break;
        }

        // glTF Appendix C: the Hermite basis with tangents scaled by the key interval.
        const double u2 = u * u;
        const double u3 = u2 * u;
        const double h00 = (2.0 * u3) - (3.0 * u2) + 1.0;
        const double h10 = (u3 - (2.0 * u2) + u) * dt;
        const double h01 = (-2.0 * u3) + (3.0 * u2);
        const double h11 = (u3 - u2) * dt;
        const size_t a = k * stride;
        const size_t b = (k + 1) * stride;
        for (size_t i = 0; i < c; ++i)
        {
            const auto v0 = static_cast<double>(values[a + c + i]);
            const auto out_tangent = static_cast<double>(values[a + (2 * c) + i]);
            const auto in_tangent = static_cast<double>(values[b + i]);
            const auto v1 = static_cast<double>(values[b + c + i]);
            out[i] = (h00 * v0) + (h10 * out_tangent) + (h01 * v1) + (h11 * in_tangent);
        }
        if (rotation && c == 4)
        {
            const dquat q = normalize(dquat{ out[0], out[1], out[2], out[3] });
            out[0] = q.x;
            out[1] = q.y;
            out[2] = q.z;
            out[3] = q.w;
        }
    }

    Animator::Animator(const scene::Scene &scene, std::span<const prep::PreparedMesh> meshes) : m_scene(&scene)
    {
        const size_t node_count = scene.nodes.size();
        m_weight_at.assign(node_count, scene::NONE);
        m_weight_count.assign(node_count, 0);
        for (size_t n = 0; n < node_count; ++n)
        {
            const scene::Node &node = scene.nodes[n];
            if (node.mesh >= meshes.size())
            {
                continue;
            }
            const prep::PreparedMesh &mesh = meshes[node.mesh];
            const size_t count = std::accumulate(
                mesh.primitives.begin(), mesh.primitives.end(), size_t{ 0 },
                [](size_t most, const prep::PreparedPrimitive &p) { return std::max(most, p.targets.size()); }
            );
            if (count == 0)
            {
                continue;
            }
            m_weight_at[n] = static_cast<uint32_t>(m_defaults.size());
            m_weight_count[n] = static_cast<uint32_t>(count);
            const std::vector<float> &own = node.morph_weights;
            const std::vector<float> &fallback = mesh.morph_weights;
            for (size_t i = 0; i < count; ++i)
            {
                m_defaults.push_back(own.size() == count ? own[i] : fallback.size() == count ? fallback[i] : 0.0f);
            }
        }
        m_weights = m_defaults;
        m_next = m_defaults;
        m_weights_changed.assign(node_count, 1);

        size_t components = 0;
        std::vector<uint8_t> moved(node_count, 0);
        m_ranges.reserve(scene.animations.size());
        for (size_t a = 0; a < scene.animations.size(); ++a)
        {
            const scene::Animation &animation = scene.animations[a];
            m_ranges.push_back(playback_range(scene, static_cast<uint32_t>(a)));
            m_channel_begin.push_back(static_cast<uint32_t>(m_channels.size()));
            m_sampler_base.push_back(static_cast<uint32_t>(m_keys.size()));
            m_keys.resize(m_keys.size() + animation.samplers.size(), 0);
            for (const scene::AnimationChannel &source : animation.channels)
            {
                const std::optional<scene::AnimationTarget> target = scene::animation_target(scene, source).target;
                if (!target || source.sampler >= animation.samplers.size() ||
                    animation.samplers[source.sampler].times.empty())
                {
                    continue;
                }
                switch (target->kind)
                {
                case Kind::Translation:
                case Kind::Rotation:
                case Kind::Scale:
                    moved[target->index] = 1;
                    break;
                case Kind::Weights:
                case Kind::Weight:
                    if (target->kind == Kind::Weights
                            ? m_weight_count[target->index] != animation.samplers[source.sampler].components
                            : target->field >= m_weight_count[target->index])
                    {
                        continue;
                    }
                    break;
                case Kind::Visible:
                    m_moved_visible.push_back(target->index);
                    break;
                case Kind::Light:
                    m_moved_lights.push_back(target->index);
                    break;
                case Kind::Camera:
                    m_moved_cameras.push_back(target->index);
                    break;
                case Kind::Material:
                    m_material_fields.push_back(*target);
                    break;
                }
                const uint32_t have = animation.samplers[source.sampler].components;
                components = std::max<size_t>(components, have);
                m_channels.push_back({ source.sampler, *target });
            }
        }
        for (std::vector<uint32_t> *indices : { &m_moved_lights, &m_moved_cameras, &m_moved_visible })
        {
            std::ranges::sort(*indices);
            const auto [first, last] = std::ranges::unique(*indices);
            indices->erase(first, last);
        }
        std::ranges::sort(m_material_fields);
        const auto [first_equal, end] = std::ranges::unique(m_material_fields);
        m_material_fields.erase(first_equal, end);
        m_channel_begin.push_back(static_cast<uint32_t>(m_channels.size()));
        m_all = playback_range(scene, ALL_ANIMATIONS);
        m_values.resize(components);

        m_pose.resize(node_count);
        m_posed.assign(node_count, 0);
        for (size_t n = 0; n < node_count; ++n)
        {
            if (moved[n] != 0)
            {
                m_moved.push_back(static_cast<uint32_t>(n));
            }
        }
    }

    // At the first update, so that an animator that only gives the default weights copies nothing.
    void Animator::copy_scene()
    {
        if (!m_moved_lights.empty())
        {
            m_lights = m_scene->lights;
        }
        if (!m_moved_cameras.empty())
        {
            m_cameras = m_scene->cameras;
        }
        if (!m_moved_visible.empty())
        {
            m_visible.resize(m_scene->nodes.size());
            std::ranges::transform(
                m_scene->nodes, m_visible.begin(), [](const scene::Node &node) { return node.visible ? 1 : 0; }
            );
            m_next_visible = m_visible;
        }
        if (!m_material_fields.empty())
        {
            m_material_at.assign(m_scene->materials.size(), scene::NONE);
            for (const scene::AnimationTarget &field : m_material_fields)
            {
                uint32_t &at = m_material_at[field.index];
                if (at == scene::NONE)
                {
                    at = static_cast<uint32_t>(m_materials.size());
                    m_materials.push_back(m_scene->materials[field.index]);
                }
            }
        }
    }

    void Animator::apply(uint32_t animation, double t)
    {
        const scene::Animation &source = m_scene->animations[animation];
        for (uint32_t i = m_channel_begin[animation]; i < m_channel_begin[animation + 1]; ++i)
        {
            const Channel &channel = m_channels[i];
            const scene::AnimationSampler &sampler = source.samplers[channel.sampler];
            const std::span<double> value = std::span(m_values).first(sampler.components);
            uint32_t &key = m_keys[m_sampler_base[animation] + channel.sampler];
            const scene::AnimationTarget &target = channel.target;
            sample(sampler, t, target.kind == Kind::Rotation, key, value);
            const uint32_t node = target.index;
            switch (target.kind)
            {
            case Kind::Translation:
                m_pose[node].translation = { value[0], value[1], value[2] };
                m_posed[node] = 1;
                break;
            case Kind::Rotation:
                m_pose[node].rotation = { value[0], value[1], value[2], value[3] };
                m_posed[node] = 1;
                break;
            case Kind::Scale:
                m_pose[node].scale = { value[0], value[1], value[2] };
                m_posed[node] = 1;
                break;
            case Kind::Weights:
                std::ranges::transform(
                    value, std::span(m_next).subspan(m_weight_at[node]).begin(),
                    [](double weight) { return static_cast<float>(weight); }
                );
                break;
            case Kind::Weight:
                m_next[m_weight_at[node] + target.field] = static_cast<float>(value[0]);
                break;
            case Kind::Visible:
                m_next_visible[node] = value[0] != 0.0 ? 1 : 0;
                break;
            case Kind::Light:
                scene::set_animated_value(m_lights[target.index], target.field, value);
                break;
            case Kind::Camera:
                scene::set_animated_value(m_cameras[target.index], target.field, value);
                break;
            case Kind::Material:
                scene::set_animated_value(m_materials[m_material_at[target.index]], target.field, value);
                break;
            }
        }
    }

    bool Animator::update(uint32_t animation, double time, std::span<const dmat4> rest, std::span<dmat4> local)
    {
        const size_t count = m_scene->animations.size();
        uint32_t selection = scene::NONE;
        double t = 0.0;
        if (animation < count)
        {
            selection = animation;
            t = playback_time(m_ranges[animation], time);
        }
        else if (animation == ALL_ANIMATIONS && count > 0)
        {
            selection = animation;
            t = playback_time(m_all, time);
        }
        if (m_started && selection == m_selection && t == m_time)
        {
            std::ranges::fill(m_weights_changed, 0);
            m_visible_changed = false;
            m_lights_changed = false;
            m_materials_changed = false;
            return false;
        }
        if (!m_started)
        {
            copy_scene();
        }

        for (const uint32_t n : m_moved)
        {
            m_pose[n] = m_scene->nodes[n].local.trs;
            m_posed[n] = 0;
        }
        std::ranges::copy(m_defaults, m_next.begin());
        for (const uint32_t light : m_moved_lights)
        {
            m_lights[light] = m_scene->lights[light];
        }
        for (const uint32_t camera : m_moved_cameras)
        {
            m_cameras[camera] = m_scene->cameras[camera];
        }
        for (const uint32_t n : m_moved_visible)
        {
            m_next_visible[n] = m_scene->nodes[n].visible ? 1 : 0;
        }
        for (const scene::AnimationTarget &field : m_material_fields)
        {
            scene::copy_animated_value(
                m_materials[m_material_at[field.index]], m_scene->materials[field.index], field.field
            );
        }
        if (selection == ALL_ANIMATIONS)
        {
            // One clock for all: each animation holds its ends outside its own range. Later
            // animations win where several drive the same property.
            for (size_t a = 0; a < count; ++a)
            {
                apply(static_cast<uint32_t>(a), std::min(std::max(t, m_ranges[a].start), m_ranges[a].end));
            }
        }
        else if (selection != scene::NONE)
        {
            apply(selection, t);
        }

        for (const uint32_t n : m_moved)
        {
            const scene::Trs &pose = m_pose[n];
            local[n] = rest[n];
            if (m_posed[n] == 0)
            {
                continue;
            }
            // Only the translation of a matrix can be animated, which leaves its other columns.
            if (m_scene->nodes[n].local.matrix)
            {
                local[n].m[12] = pose.translation.x;
                local[n].m[13] = pose.translation.y;
                local[n].m[14] = pose.translation.z;
                continue;
            }
            local[n] = from_trs(pose.translation, normalize(pose.rotation), pose.scale);
        }
        for (size_t n = 0; n < m_weight_at.size(); ++n)
        {
            const uint32_t at = m_weight_at[n];
            if (at == scene::NONE)
            {
                continue;
            }
            const auto now = std::span(m_next).subspan(at, m_weight_count[n]);
            const auto before = std::span(m_weights).subspan(at, m_weight_count[n]);
            m_weights_changed[n] = !m_started || !std::ranges::equal(now, before) ? 1 : 0;
        }
        std::swap(m_weights, m_next);
        m_visible_changed = !m_visible.empty() && (!m_started || m_visible != m_next_visible);
        std::swap(m_visible, m_next_visible);
        m_lights_changed = !m_moved_lights.empty();
        m_materials_changed = !m_material_fields.empty();

        m_started = true;
        m_selection = selection;
        m_time = t;
        return true;
    }

    std::span<const float> Animator::weights(uint32_t node) const noexcept
    {
        if (node >= m_weight_at.size() || m_weight_at[node] == scene::NONE)
        {
            return {};
        }
        return std::span(m_weights).subspan(m_weight_at[node], m_weight_count[node]);
    }
} // namespace frame::detail
