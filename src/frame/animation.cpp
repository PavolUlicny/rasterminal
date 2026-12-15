#include "src/frame/animation.h"

#include "src/frame/frame_input.h"
#include "src/frame/hierarchy.h"
#include "src/math/dlinalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/scene/validate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <string>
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
        std::map<std::pair<uint32_t, scene::AnimationPath>, size_t> nodes;
        std::map<std::string, size_t> pointers;
        const auto claim = [](auto &owners, auto key, size_t animation)
        { return owners.try_emplace(std::move(key), animation).first->second == animation; };
        for (size_t a = 0; a < scene.animations.size(); ++a)
        {
            for (const scene::AnimationChannel &channel : scene.animations[a].channels)
            {
                uint32_t node = channel.node;
                scene::AnimationPath path = channel.path;
                const bool node_target =
                    path != scene::AnimationPath::Pointer || scene::node_pointer(channel.pointer, node, path);
                if (node_target ? !claim(nodes, std::pair{ node, path }, a) : !claim(pointers, channel.pointer, a))
                {
                    return false;
                }
            }
        }
        return true;
    }
} // namespace frame

namespace frame::detail
{
    namespace
    {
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

    bool decompose(const dmat4 &m, scene::Trs &out) noexcept
    {
        const std::array<double, 16> &a = m.m;
        const dvec3 c0{ a[0], a[1], a[2] };
        const dvec3 c1{ a[4], a[5], a[6] };
        const dvec3 c2{ a[8], a[9], a[10] };
        out.translation = { a[12], a[13], a[14] };
        // A mirror goes into the x scale, so the rotation stays proper.
        const double sign = dot(c0, cross(c1, c2)) < 0.0 ? -1.0 : 1.0;
        out.scale = { sign * length(c0), length(c1), length(c2) };
        const dvec3 x = normalize(c0) * sign;
        const dvec3 y = normalize(c1 - (x * dot(x, c1)));
        out.rotation = dot(x, x) == 0.0 || dot(y, y) == 0.0 ? dquat{} : rotation_quat(x, y, cross(x, y));

        // Relative to the column lengths, so float-authored rotations do not count as shear.
        constexpr double TOLERANCE = 1e-5;
        const auto skew = [&](const dvec3 &p, const dvec3 &q)
        { return std::abs(dot(p, q)) > TOLERANCE * length(p) * length(q); };
        return !(skew(c0, c1) || skew(c1, c2) || skew(c0, c2));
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
            bool unplayed = false;
            for (const scene::AnimationChannel &source : animation.channels)
            {
                uint32_t node = source.node;
                scene::AnimationPath path = source.path;
                if (path == scene::AnimationPath::Pointer && !scene::node_pointer(source.pointer, node, path))
                {
                    unplayed = true;
                    continue;
                }
                if (node >= node_count || source.sampler >= animation.samplers.size() ||
                    animation.samplers[source.sampler].times.empty())
                {
                    continue;
                }
                const uint32_t have = animation.samplers[source.sampler].components;
                const uint32_t need = path == scene::AnimationPath::Rotation  ? 4
                                      : path == scene::AnimationPath::Weights ? m_weight_count[node]
                                                                              : 3;
                if (have != need)
                {
                    continue;
                }
                components = std::max<size_t>(components, have);
                moved[node] = moved[node] != 0 || path != scene::AnimationPath::Weights ? 1 : 0;
                m_channels.push_back({ source.sampler, node, path });
            }
            if (unplayed)
            {
                const std::string label = animation.name.empty() ? std::to_string(a) : "\"" + animation.name + "\"";
                m_notes.push_back(
                    "animation " + label +
                    ": animated properties other than node transforms and morph weights are not played yet"
                );
            }
        }
        m_channel_begin.push_back(static_cast<uint32_t>(m_channels.size()));
        m_all = playback_range(scene, ALL_ANIMATIONS);
        m_values.resize(components);

        m_rest.resize(node_count);
        m_pose.resize(node_count);
        m_posed.assign(node_count, 0);
        bool sheared = false;
        for (size_t n = 0; n < node_count; ++n)
        {
            if (moved[n] == 0)
            {
                continue;
            }
            m_moved.push_back(static_cast<uint32_t>(n));
            // scene.h forbids these channels on a matrix node, but a scene built in code can
            // still have them: the matrix is split once and the channels replace its parts.
            const scene::Transform &local = scene.nodes[n].local;
            m_rest[n] = local.trs;
            if (local.matrix.has_value())
            {
                sheared = !decompose(*local.matrix, m_rest[n]) || sheared;
            }
        }
        if (sheared)
        {
            m_notes.emplace_back("animated nodes whose matrix has shear are played without the shear");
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
            sample(sampler, t, channel.path == scene::AnimationPath::Rotation, key, value);
            scene::Trs &pose = m_pose[channel.node];
            switch (channel.path)
            {
            case scene::AnimationPath::Translation:
                pose.translation = { value[0], value[1], value[2] };
                m_posed[channel.node] = 1;
                break;
            case scene::AnimationPath::Rotation:
                pose.rotation = { value[0], value[1], value[2], value[3] };
                m_posed[channel.node] = 1;
                break;
            case scene::AnimationPath::Scale:
                pose.scale = { value[0], value[1], value[2] };
                m_posed[channel.node] = 1;
                break;
            case scene::AnimationPath::Weights:
            {
                const uint32_t at = m_weight_at[channel.node];
                for (size_t w = 0; w < value.size(); ++w)
                {
                    m_next[at + w] = static_cast<float>(value[w]);
                }
                break;
            }
            case scene::AnimationPath::Pointer:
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
            return false;
        }

        for (const uint32_t n : m_moved)
        {
            m_pose[n] = m_rest[n];
            m_posed[n] = 0;
        }
        std::ranges::copy(m_defaults, m_next.begin());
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
            local[n] = m_posed[n] != 0 ? from_trs(pose.translation, normalize(pose.rotation), pose.scale) : rest[n];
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
