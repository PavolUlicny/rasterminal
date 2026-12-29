#include "tests/allocations.h"
#include "tests/material_fixtures.h"
#include "tests/test.h"

#include "src/frame/animation.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/runtime.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace
{
    constexpr double PI = std::numbers::pi;

    scene::AnimationSampler sampler_of(
        std::vector<double> times,
        std::vector<float> values,
        uint32_t components,
        scene::Interpolation interpolation = scene::Interpolation::Linear
    )
    {
        scene::AnimationSampler s;
        s.times = std::move(times);
        s.values = std::move(values);
        s.components = components;
        s.interpolation = interpolation;
        return s;
    }

    // One channel driving `path` of `node` through a sampler of its own.
    scene::Animation animation_of(uint32_t node, scene::AnimationPath path, scene::AnimationSampler sampler)
    {
        scene::Animation a;
        a.samplers.push_back(std::move(sampler));
        scene::AnimationChannel channel;
        channel.sampler = 0;
        channel.node = node;
        channel.path = path;
        a.channels.push_back(channel);
        return a;
    }

    std::vector<double> sample_at(const scene::AnimationSampler &s, double t, bool rotation = false)
    {
        std::vector<double> out(s.components);
        uint32_t key = 0;
        frame::detail::sample(s, t, rotation, key, out);
        return out;
    }

    void assert_values(const std::vector<double> &got, const std::vector<double> &want, double eps)
    {
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < got.size(); ++i)
        {
            ASSERT_NEAR(got[i], want[i], eps);
        }
    }

    void assert_vec3_near(const vec3 &a, const vec3 &b, float eps)
    {
        ASSERT_NEAR(a.x, b.x, eps);
        ASSERT_NEAR(a.y, b.y, eps);
        ASSERT_NEAR(a.z, b.z, eps);
    }

    dquat quat_of(const std::vector<double> &v)
    {
        return { v[0], v[1], v[2], v[3] };
    }

    prep::PreparedPrimitive triangle()
    {
        prep::PreparedPrimitive p;
        p.positions = { { -1.0f, -1.0f, 0.0f }, { 1.0f, -1.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } };
        p.vertex_count = p.positions.size();
        p.normals = { { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f } };
        p.indices = { 0, 1, 2 };
        p.bounds.min = { -1.0f, -1.0f, 0.0f };
        p.bounds.max = { 1.0f, 1.0f, 0.0f };
        p.bounds.radius = 1.5f;
        return p;
    }

    // A one-triangle mesh and no nodes.
    prep::PreparedScene scene_with_mesh()
    {
        prep::PreparedScene s;
        s.materials.push_back(prep::Material{});
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(triangle());
        s.meshes.push_back(std::move(mesh));
        s.metadata.scenes.emplace_back();
        s.metadata.default_scene = 0;
        return s;
    }

    uint32_t add_root(prep::PreparedScene &s, scene::Node node)
    {
        const auto index = static_cast<uint32_t>(s.metadata.nodes.size());
        s.metadata.scenes[0].nodes.push_back(index);
        s.metadata.nodes.push_back(std::move(node));
        return index;
    }

    // A free camera at the origin looking down -Z.
    frame::FrameInput input_at_time(uint32_t animation, double time)
    {
        frame::FrameInput input;
        input.camera.yfov = PI / 2.0;
        input.output_width = 100;
        input.output_height = 100;
        input.animation = animation;
        input.time = time;
        return input;
    }

    vec3 instance_translation(const frame::FrameDesc &desc, size_t i)
    {
        const frame::InstanceTransform &t = desc.instances[i];
        return { t.rows[0].w, t.rows[1].w, t.rows[2].w };
    }
} // namespace

TEST(frame_animation, playback_range_is_stated_or_runs_over_the_keys)
{
    scene::Scene s;
    s.animations.push_back(
        animation_of(0, scene::AnimationPath::Scale, sampler_of({ 1.0, 3.0 }, { 0, 0, 0, 1, 1, 1 }, 3))
    );
    s.animations.push_back(
        animation_of(0, scene::AnimationPath::Scale, sampler_of({ -1.0, 2.0 }, { 0, 0, 0, 1, 1, 1 }, 3))
    );
    scene::Animation stated =
        animation_of(0, scene::AnimationPath::Scale, sampler_of({ 0.0, 9.0 }, { 0, 0, 0, 1, 1, 1 }, 3));
    stated.start = 0.5;
    stated.end = 1.5;
    s.animations.push_back(stated);

    // Keys from 1 to 3 still start the range at 0, as glTF players do.
    const frame::PlaybackRange derived = frame::playback_range(s, 0);
    ASSERT_EQ(derived.start, 0.0);
    ASSERT_EQ(derived.end, 3.0);
    ASSERT_EQ(frame::playback_range(s, 1).start, -1.0);
    ASSERT_EQ(frame::playback_range(s, 2).start, 0.5);
    ASSERT_EQ(frame::playback_range(s, 2).end, 1.5);
    // The stated range wins over the keys at 9 seconds.
    const frame::PlaybackRange all = frame::playback_range(s, frame::ALL_ANIMATIONS);
    ASSERT_EQ(all.start, -1.0);
    ASSERT_EQ(all.end, 3.0);
    ASSERT_EQ(frame::playback_range(s, scene::NONE).end, 0.0);
    ASSERT_EQ(frame::playback_range(s, 7).end, 0.0);
}

// Animations clash when two drive one property, a KHR_animation_pointer path to a node's
// property included.
TEST(frame_animation, independent_animations_drive_different_properties)
{
    const auto channel = [](uint32_t node, scene::AnimationPath path, std::string pointer = {})
    {
        scene::AnimationChannel c;
        c.node = node;
        c.path = path;
        c.pointer = std::move(pointer);
        return c;
    };
    const auto scene_of = [](std::vector<std::vector<scene::AnimationChannel>> channels)
    {
        scene::Scene s;
        s.nodes.resize(3);
        s.materials.resize(1);
        for (std::vector<scene::AnimationChannel> &list : channels)
        {
            s.animations.emplace_back().channels = std::move(list);
        }
        return s;
    };
    using enum scene::AnimationPath;
    const std::string color = "/materials/0/pbrMetallicRoughness/baseColorFactor";
    const std::string metallic = "/materials/0/pbrMetallicRoughness/metallicFactor";
    ASSERT_TRUE(frame::animations_independent(scene::Scene{}));
    // One animation may drive a property through several channels.
    ASSERT_TRUE(frame::animations_independent(scene_of({ { channel(0, Rotation), channel(0, Rotation) } })));
    ASSERT_TRUE(frame::animations_independent(scene_of({ { channel(0, Translation), channel(1, Rotation) },
                                                         { channel(0, Rotation), channel(1, Scale) } })));
    ASSERT_FALSE(frame::animations_independent(scene_of({ { channel(0, Weights) }, { channel(0, Weights) } })));
    ASSERT_FALSE(frame::animations_independent(
        scene_of({ { channel(2, Translation) }, { channel(scene::NONE, Pointer, "/nodes/2/translation") } })
    ));
    ASSERT_TRUE(frame::animations_independent(scene_of({ { channel(scene::NONE, Pointer, color) },
                                                         { channel(scene::NONE, Pointer, "/nodes/2/scale") } })));
    ASSERT_FALSE(frame::animations_independent(scene_of({ { channel(scene::NONE, Pointer, color) },
                                                          { channel(scene::NONE, Pointer, color) } })));
    ASSERT_TRUE(frame::animations_independent(scene_of({ { channel(scene::NONE, Pointer, color) },
                                                         { channel(scene::NONE, Pointer, metallic) } })));
    const scene::AnimationChannel first = channel(scene::NONE, Pointer, "/nodes/1/weights/0");
    const scene::AnimationChannel second = channel(scene::NONE, Pointer, "/nodes/1/weights/1");
    ASSERT_TRUE(frame::animations_independent(scene_of({ { first }, { second } })));
    ASSERT_FALSE(frame::animations_independent(scene_of({ { second }, { channel(1, Weights) } })));
    ASSERT_FALSE(frame::animations_independent(scene_of({ { channel(1, Weights) }, { second } })));
    ASSERT_TRUE(frame::animations_independent(scene_of({ { channel(1, Weights), second }, { channel(2, Weights) } })));
}

TEST(frame_animation, playback_time_loops_both_ways)
{
    const frame::PlaybackRange range{ 1.0, 4.0 };
    ASSERT_NEAR(frame::detail::playback_time(range, 0.5), 1.5, 1e-12);
    ASSERT_NEAR(frame::detail::playback_time(range, 4.0), 2.0, 1e-12);
    ASSERT_NEAR(frame::detail::playback_time(range, 3.0), 1.0, 1e-12);
    // Backward playback: -0.5 is 2.5 seconds into the range.
    ASSERT_NEAR(frame::detail::playback_time(range, -0.5), 3.5, 1e-12);
    ASSERT_NEAR(frame::detail::playback_time(range, -6.0), 1.0, 1e-12);
    ASSERT_EQ(frame::detail::playback_time({ 2.0, 2.0 }, 5.0), 2.0);
    ASSERT_EQ(frame::detail::playback_time(range, std::numeric_limits<double>::infinity()), 1.0);
}

TEST(frame_animation, translation_by_step_linear_and_cubic_spline)
{
    const std::vector<float> values = { 0, 0, 0, 2, 0, 0, 2, 4, 0 };
    const scene::AnimationSampler step = sampler_of({ 0.0, 1.0, 3.0 }, values, 3, scene::Interpolation::Step);
    assert_values(sample_at(step, 0.5), { 0, 0, 0 }, 0.0);
    assert_values(sample_at(step, 1.0), { 2, 0, 0 }, 0.0);
    assert_values(sample_at(step, 2.9), { 2, 0, 0 }, 0.0);

    const scene::AnimationSampler linear = sampler_of({ 0.0, 1.0, 3.0 }, values, 3);
    assert_values(sample_at(linear, 0.5), { 1, 0, 0 }, 1e-12);
    assert_values(sample_at(linear, 1.0), { 2, 0, 0 }, 1e-12);
    assert_values(sample_at(linear, 2.0), { 2, 2, 0 }, 1e-12);
    assert_values(sample_at(linear, -1.0), { 0, 0, 0 }, 0.0);
    assert_values(sample_at(linear, 5.0), { 2, 4, 0 }, 0.0);

    // Keys 0 and 1 at times 0 and 2 on x, out-tangent 1, in-tangent 0. Midway the Hermite
    // basis gives 0.5 * 0 + 0.25 * 1 * dt + 0.5 * 1 = 0.75 with the tangent scaled by dt = 2;
    // unscaled it would be 0.625. y holds 3 with zero tangents.
    const scene::AnimationSampler cubic = sampler_of(
        { 0.0, 2.0 }, { 0, 0, 0, 0, 3, 0, 1, 0, 0, 0, 0, 0, 1, 3, 0, 5, 0, 0 }, 3, scene::Interpolation::CubicSpline
    );
    assert_values(sample_at(cubic, 1.0), { 0.75, 3, 0 }, 1e-12);
    assert_values(sample_at(cubic, 0.0), { 0, 3, 0 }, 0.0);
    assert_values(sample_at(cubic, 2.0), { 1, 3, 0 }, 0.0);
    // Held outside: the value, never a tangent.
    assert_values(sample_at(cubic, -1.0), { 0, 3, 0 }, 0.0);
    assert_values(sample_at(cubic, 9.0), { 1, 3, 0 }, 0.0);

    const scene::AnimationSampler single = sampler_of({ 4.0 }, { 7, 8, 9 }, 3);
    assert_values(sample_at(single, 0.0), { 7, 8, 9 }, 0.0);
}

// The cached segment must give what a fresh search gives, whichever way time moves.
TEST(frame_animation, the_cached_key_matches_a_fresh_search)
{
    std::vector<double> times;
    std::vector<float> values;
    for (int i = 0; i < 50; ++i)
    {
        times.push_back(0.1 * i);
        values.push_back(static_cast<float>((i * 7) % 13));
    }
    const scene::AnimationSampler s = sampler_of(times, values, 1);
    uint32_t key = 0;
    std::vector<double> cached(1);
    for (const double t : { 0.05, 0.13, 0.21, 2.0, 1.95, 1.87, 4.8, 0.31, 3.33, 3.25 })
    {
        frame::detail::sample(s, t, false, key, cached);
        ASSERT_EQ(cached[0], sample_at(s, t)[0]);
    }
}

TEST(frame_animation, rotation_slerps_along_the_shorter_arc)
{
    // The second key is the 90 degree turn about Z with its sign flipped: the same rotation, so
    // the shorter arc turns 45 degrees halfway.
    const double h = std::sqrt(0.5);
    const scene::AnimationSampler s =
        sampler_of({ 0.0, 1.0 }, { 0, 0, 0, 1, 0, 0, static_cast<float>(-h), static_cast<float>(-h) }, 4);
    const dvec3 x = rotate(quat_of(sample_at(s, 0.5, true)), { 1.0, 0.0, 0.0 });
    ASSERT_NEAR(x.x, h, 1e-7);
    ASSERT_NEAR(x.y, h, 1e-7);

    // A quarter of the way slerp turns exactly 22.5 degrees; normalized lerp would give 21.6.
    const dvec3 q = rotate(quat_of(sample_at(s, 0.25, true)), { 1.0, 0.0, 0.0 });
    ASSERT_NEAR(std::atan2(q.y, q.x), PI / 8.0, 1e-7);
}

TEST(frame_animation, cubic_rotation_is_normalized)
{
    const double h = std::sqrt(0.5);
    const auto f = [](double v) { return static_cast<float>(v); };
    const scene::AnimationSampler s = sampler_of(
        { 0.0, 1.0 }, { 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, f(h), f(h), 0, 0, 0, 0 }, 4,
        scene::Interpolation::CubicSpline
    );
    const dquat q = quat_of(sample_at(s, 0.5, true));
    ASSERT_NEAR((q.x * q.x) + (q.y * q.y) + (q.z * q.z) + (q.w * q.w), 1.0, 1e-12);
}

TEST(frame_animation, a_weights_channel_drives_the_morph)
{
    prep::PreparedScene s = scene_with_mesh();
    scene::MorphTarget target;
    scene::MorphShape shape;
    shape.positions.assign(3, { 0.0f, 0.0f, 1.0f });
    target.shapes.push_back(shape);
    s.meshes[0].primitives[0].targets.push_back(target);
    scene::Node node;
    node.mesh = 0;
    add_root(s, node);
    s.metadata.animations.push_back(
        animation_of(0, scene::AnimationPath::Weights, sampler_of({ 0.0, 2.0 }, { 0, 2 }, 1))
    );

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input_at_time(0, 0.5), out);
    ASSERT_EQ(out.deformed.size(), size_t{ 1 });
    ASSERT_EQ(out.draws[0].deformed, uint32_t{ 0 });
    ASSERT_NEAR(out.deformed[0].positions[2].z, 0.5f, 1e-6f);
    ASSERT_EQ(out.deformed[0].positions[2].y, 1.0f);

    // The rest pose takes the default weights, zero here.
    runtime.update(input_at_time(scene::NONE, 0.5), out);
    ASSERT_TRUE(out.deformed[0].changed);
    ASSERT_EQ(out.deformed[0].positions[2].z, 0.0f);
}

TEST(frame_animation, default_weights_come_from_the_node_then_the_mesh_then_zero)
{
    prep::PreparedScene s = scene_with_mesh();
    scene::MorphTarget target;
    target.shapes.emplace_back();
    s.meshes[0].primitives[0].targets = { target, target };
    s.meshes[0].morph_weights = { 0.3f, 0.4f };
    s.meshes.push_back(s.meshes[0]);
    s.meshes[1].morph_weights.clear();
    s.meshes.push_back(scene_with_mesh().meshes[0]);

    scene::Node own;
    own.mesh = 0;
    own.morph_weights = { 0.1f, 0.2f };
    add_root(s, own);
    scene::Node from_mesh;
    from_mesh.mesh = 0;
    add_root(s, from_mesh);
    scene::Node zero;
    zero.mesh = 1;
    add_root(s, zero);
    scene::Node none;
    none.mesh = 2;
    add_root(s, none);

    const frame::detail::Animator animator(s.metadata, s.meshes);
    const auto weights = [&](uint32_t n)
    {
        const std::span<const float> w = animator.weights(n);
        return std::vector<float>(w.begin(), w.end());
    };
    ASSERT_TRUE(weights(0) == std::vector<float>({ 0.1f, 0.2f }));
    ASSERT_TRUE(weights(1) == std::vector<float>({ 0.3f, 0.4f }));
    ASSERT_TRUE(weights(2) == std::vector<float>({ 0.0f, 0.0f }));
    ASSERT_TRUE(weights(3).empty());
}

TEST(frame_animation, a_pointer_moves_a_node_like_the_node_path)
{
    prep::PreparedScene s = scene_with_mesh();
    scene::Node node;
    node.mesh = 0;
    add_root(s, node);
    scene::Animation a =
        animation_of(0, scene::AnimationPath::Pointer, sampler_of({ 0.0, 1.0 }, { 0, 0, 0, 0, 0, 4 }, 3));
    a.channels[0].pointer = "/nodes/0/translation";
    s.metadata.animations.push_back(a);

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input_at_time(0, 0.5), out);
    ASSERT_TRUE(runtime.notes().empty());
    ASSERT_NEAR(instance_translation(out, 0).z, 2.0f, 1e-6f);
}

// Only the last column moves, so a matrix that no translation, rotation and scale can express stays.
TEST(frame_animation, a_pointer_moves_the_translation_of_a_matrix)
{
    prep::PreparedScene s = scene_with_mesh();
    scene::Node node;
    node.mesh = 0;
    dmat4 sheared = from_trs({ 1.0, 2.0, 3.0 }, dquat{}, { 2.0, 3.0, 4.0 });
    sheared.m[4] = 0.5;
    node.local.matrix = sheared;
    add_root(s, node);
    scene::Animation a = animation_of(0, scene::AnimationPath::Pointer, sampler_of({ 0.0 }, { 7, 8, 9 }, 3));
    a.channels[0].pointer = "/nodes/0/translation";
    s.metadata.animations.push_back(a);

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input_at_time(0, 0.0), out);
    const frame::InstanceTransform &t = out.instances[0];
    assert_vec3_near({ t.rows[0].w, t.rows[1].w, t.rows[2].w }, { 7.0f, 8.0f, 9.0f }, 1e-6f);
    assert_vec3_near({ t.rows[0].x, t.rows[1].x, t.rows[2].x }, { 2.0f, 0.0f, 0.0f }, 1e-6f);
    assert_vec3_near({ t.rows[0].y, t.rows[1].y, t.rows[2].y }, { 0.5f, 3.0f, 0.0f }, 1e-6f);
    runtime.update(input_at_time(scene::NONE, 0.0), out);
    ASSERT_NEAR(instance_translation(out, 0).x, 1.0f, 1e-6f);
}

TEST(frame_animation, single_weights_leave_the_others)
{
    prep::PreparedScene s = scene_with_mesh();
    scene::MorphTarget target;
    target.shapes.emplace_back();
    s.meshes[0].primitives[0].targets = { target, target, target };
    s.meshes[0].morph_weights = { 0.25f, 0.5f, 0.75f };
    scene::Node node;
    node.mesh = 0;
    add_root(s, node);
    scene::Animation &a = s.metadata.animations.emplace_back();
    a.samplers = { sampler_of({ 0.0 }, { 1, 2, 3 }, 3), sampler_of({ 0.0 }, { 9 }, 1) };
    a.channels = { fixtures::pointer_channel("/nodes/0/weights/1", 1) };
    s.metadata.animations.push_back(a);
    s.metadata.animations[1].channels.insert(
        s.metadata.animations[1].channels.begin(), fixtures::pointer_channel("/nodes/0/weights", 0)
    );

    frame::detail::Animator animator(s.metadata, s.meshes);
    std::vector<dmat4> local(1);
    const auto weights = [&](uint32_t animation)
    {
        animator.update(animation, 0.0, local, local);
        const std::span<const float> w = animator.weights(0);
        return std::vector<float>(w.begin(), w.end());
    };
    ASSERT_TRUE(weights(0) == std::vector<float>({ 0.25f, 9.0f, 0.75f }));
    ASSERT_TRUE(weights(1) == std::vector<float>({ 1.0f, 9.0f, 3.0f }));
    ASSERT_TRUE(weights(scene::NONE) == std::vector<float>({ 0.25f, 0.5f, 0.75f }));
}

namespace
{
    // STEP keys that show and hide.
    scene::AnimationSampler switched(std::vector<double> times, std::vector<float> values)
    {
        return sampler_of(std::move(times), std::move(values), 1, scene::Interpolation::Step);
    }

    std::string visible_pointer(uint32_t node)
    {
        return "/nodes/" + std::to_string(node) + "/extensions/KHR_node_visibility/visible";
    }

    // The scene with nothing but one frame's values, and the frame.
    frame::FrameDesc frame_at(const prep::PreparedScene &s, const frame::FrameInput &input)
    {
        frame::Runtime runtime(s);
        frame::FrameDesc out;
        runtime.update(input, out);
        return out;
    }
} // namespace

TEST(frame_animation, lights_play_and_return_to_the_file)
{
    prep::PreparedScene s = scene_with_mesh();
    s.metadata.lights.resize(2);
    s.metadata.lights[0].type = scene::LightType::Spot;
    s.metadata.lights[0].intensity = 5.0f;
    s.metadata.lights[0].range = 7.0f;
    scene::Node node;
    node.light = 0;
    add_root(s, node);
    node.light = 1;
    add_root(s, node);
    const std::string base = "/extensions/KHR_lights_punctual/lights/0/";
    scene::Animation &a = s.metadata.animations.emplace_back();
    a.samplers = { sampler_of({ 0.0, 1.0 }, { 1, 1, 1, 0, 0.5f, 1 }, 3), sampler_of({ 0.0, 1.0 }, { 2, 4 }, 1),
                   sampler_of({ 0.0 }, { 0 }, 1), sampler_of({ 0.0 }, { 0.25f }, 1) };
    a.channels = { fixtures::pointer_channel(base + "color", 0), fixtures::pointer_channel(base + "intensity", 1),
                   fixtures::pointer_channel(base + "range", 2),
                   fixtures::pointer_channel(base + "spot/outerConeAngle", 3) };
    scene::Animation &other = s.metadata.animations.emplace_back();
    other.samplers = { sampler_of({ 0.0 }, { 9 }, 1) };
    other.channels = { fixtures::pointer_channel("/extensions/KHR_lights_punctual/lights/1/intensity") };

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input_at_time(0, 0.5), out);
    ASSERT_TRUE(runtime.notes().empty());
    assert_vec3_near(out.lights[0].radiance, { 1.5f, 2.25f, 3.0f }, 1e-6f);
    ASSERT_EQ(out.lights[0].range, std::numeric_limits<float>::infinity());
    ASSERT_EQ(out.lights[0].outer_cone, 0.25f);
    ASSERT_EQ(out.lights[1].radiance.x, s.metadata.lights[1].intensity);
    runtime.update(input_at_time(frame::ALL_ANIMATIONS, 0.5), out);
    ASSERT_TRUE(out.dirty.lights);
    ASSERT_FALSE(out.dirty.shadow_casters_changed());
    ASSERT_NEAR(out.lights[0].radiance.x, 1.5f, 1e-6f);
    ASSERT_EQ(out.lights[1].radiance.x, 9.0f);
    runtime.update(input_at_time(frame::ALL_ANIMATIONS, 0.5), out);
    ASSERT_FALSE(out.dirty.lights);
    runtime.update(input_at_time(scene::NONE, 0.5), out);
    assert_vec3_near(out.lights[0].radiance, { 5.0f, 5.0f, 5.0f }, 1e-6f);
    ASSERT_EQ(out.lights[0].range, 7.0f);
}

TEST(frame_animation, a_camera_lens_plays)
{
    prep::PreparedScene s = scene_with_mesh();
    s.metadata.cameras.resize(2);
    s.metadata.cameras[0].yfov = 1.0;
    s.metadata.cameras[1].projection = scene::Projection::Orthographic;
    scene::Node node;
    node.camera = 0;
    add_root(s, node);
    node.camera = 1;
    add_root(s, node);
    scene::Animation &a = s.metadata.animations.emplace_back();
    a.samplers = { sampler_of({ 0.0, 1.0 }, { 0.5f, 1.5f }, 1), sampler_of({ 0.0 }, { 3 }, 1) };
    a.channels = { fixtures::pointer_channel("/cameras/0/perspective/yfov", 0),
                   fixtures::pointer_channel("/cameras/1/orthographic/ymag", 1) };

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = input_at_time(0, 0.25);
    input.scene_camera = 0;
    runtime.update(input, out);
    ASSERT_NEAR(runtime.cameras()[0].yfov, 0.75, 1e-9);
    ASSERT_NEAR(out.view.projection.m[1][1], 1.0f / std::tan(0.375f), 1e-5f);
    input.scene_camera = 1;
    runtime.update(input, out);
    ASSERT_NEAR(std::abs(out.view.projection.m[1][1]), 1.0f / 3.0f, 1e-6f);
    input.animation = scene::NONE;
    runtime.update(input, out);
    ASSERT_EQ(runtime.cameras()[0].yfov, 1.0);
}

// A node takes its subtree and its light along, and the shadow maps know.
TEST(frame_animation, visibility_hides_and_shows_a_subtree)
{
    prep::PreparedScene s = scene_with_mesh();
    s.metadata.lights.resize(1);
    s.metadata.cameras.resize(1);
    scene::Node parent;
    parent.visible = false;
    parent.children = { 1 };
    add_root(s, parent);
    scene::Node child;
    child.parent = 0;
    child.mesh = 0;
    child.light = 0;
    child.camera = 0;
    child.instances.resize(3);
    s.metadata.nodes.push_back(child);
    scene::Node still;
    still.mesh = 0;
    add_root(s, still);
    s.metadata.animations.emplace_back().samplers = { switched({ 0.0, 1.0, 2.0, 3.0 }, { 0, 255, 0, 0 }) };
    s.metadata.animations[0].channels = { fixtures::pointer_channel(visible_pointer(0)) };

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = input_at_time(0, 0.5);
    input.scene_camera = 0;
    runtime.update(input, out);
    ASSERT_EQ(out.instances.size(), size_t{ 1 });
    ASSERT_TRUE(out.lights.empty());
    input.time = 0.75;
    runtime.update(input, out);
    ASSERT_FALSE(out.dirty.shadow_casters_changed());
    input.time = 1.5;
    runtime.update(input, out);
    ASSERT_EQ(out.instances.size(), size_t{ 4 });
    ASSERT_EQ(out.lights.size(), size_t{ 1 });
    ASSERT_TRUE(out.dirty.geometry);
    ASSERT_TRUE(out.dirty.lights);
    ASSERT_FALSE(out.dirty.transforms);
    input.time = 2.5;
    runtime.update(input, out);
    ASSERT_EQ(out.instances.size(), size_t{ 1 });
    ASSERT_TRUE(out.dirty.geometry);
    // Two frames that show it, so that no earlier state holds the file's value.
    input.time = 1.5;
    runtime.update(input, out);
    input.time = 1.75;
    runtime.update(input, out);
    input.animation = scene::NONE;
    runtime.update(input, out);
    ASSERT_EQ(out.instances.size(), size_t{ 1 });
}

TEST(frame_animation, a_node_that_shows_counts_for_the_level_of_detail)
{
    prep::PreparedScene s = scene_with_mesh();
    s.meshes.push_back(s.meshes[0]);
    scene::Node owner;
    owner.mesh = 0;
    owner.children = { 1 };
    owner.lod =
        scene::LodGroup{ .levels = { 0, 2 }, .thresholds = { 0.1 }, .metric = scene::LodMetric::ScreenCoverage };
    add_root(s, owner);
    scene::Node large;
    large.parent = 0;
    large.mesh = 0;
    large.visible = false;
    large.local.trs.scale = { 10.0, 10.0, 10.0 };
    s.metadata.nodes.push_back(large);
    scene::Node coarse;
    coarse.mesh = 1;
    s.metadata.nodes.push_back(coarse);
    s.metadata.animations.emplace_back().samplers = { switched({ 0.0, 1.0, 2.0, 3.0 }, { 0, 1, 0, 0 }) };
    s.metadata.animations[0].channels = { fixtures::pointer_channel(visible_pointer(1)) };

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    const auto mesh_at = [&](double time)
    {
        frame::FrameInput input = input_at_time(0, time);
        input.camera.position = { 0.0, 0.0, 6.0 };
        runtime.update(input, out);
        ASSERT_TRUE(!out.draws.empty());
        return out.draws[0].mesh;
    };
    ASSERT_EQ(mesh_at(0.5), 1U);
    ASSERT_EQ(mesh_at(1.5), 0U);
    ASSERT_EQ(mesh_at(2.5), 1U);
}

// What a node was while it did not show does not stay in its streams.
TEST(frame_animation, a_morphed_node_comes_back_in_its_present_shape)
{
    prep::PreparedScene s = scene_with_mesh();
    scene::MorphTarget target;
    target.shapes.emplace_back().positions.assign(3, { 0.0f, 0.0f, 1.0f });
    s.meshes[0].primitives[0].targets.push_back(target);
    scene::Node node;
    node.mesh = 0;
    add_root(s, node);
    scene::Animation &a = s.metadata.animations.emplace_back();
    a.samplers = { switched({ 0.0, 1.0, 2.0, 4.0 }, { 1, 0, 1, 1 }), sampler_of({ 0.0, 4.0 }, { 0, 4 }, 1) };
    a.channels = { fixtures::pointer_channel(visible_pointer(0), 0), fixtures::pointer_channel("/nodes/0/weights", 1) };

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    for (const double time : { 0.5, 1.5, 1.75, 3.0 })
    {
        runtime.update(input_at_time(0, time), out);
    }
    ASSERT_EQ(out.draws.size(), size_t{ 1 });
    ASSERT_TRUE(out.deformed[0].changed);
    ASSERT_NEAR(out.deformed[0].positions[0].z, 3.0f, 1e-6f);
}

// The launch camera frames what appears later, and a light that an animation switches on leaves the
// automatic headlight on, or a file without another light would open black.
TEST(frame_animation, bounds_hold_what_an_animation_shows)
{
    prep::PreparedScene s = scene_with_mesh();
    s.metadata.lights.resize(1);
    scene::Node node;
    node.mesh = 0;
    add_root(s, node);
    node.local.trs.translation = { 10.0, 0.0, 0.0 };
    node.visible = false;
    node.light = 0;
    add_root(s, node);
    node.local.trs.translation = { 0.0, 50.0, 0.0 };
    add_root(s, node);
    scene::Animation &a = s.metadata.animations.emplace_back();
    a.samplers = { switched({ 0.0, 1.0 }, { 0, 1 }), switched({ 0.0, 1.0 }, { 0, 0 }) };
    a.channels = { fixtures::pointer_channel(visible_pointer(1), 0), fixtures::pointer_channel(visible_pointer(2), 1) };

    const prep::WorldBounds bounds = frame::world_bounds(s, scene::Axis::PosY);
    ASSERT_NEAR(bounds.max.x, 11.0, 1e-9);
    ASSERT_NEAR(bounds.max.y, 1.0, 1e-9);
    ASSERT_FALSE(frame::has_direct_light(s.metadata));
    ASSERT_EQ(frame_at(s, input_at_time(scene::NONE, 0.0)).instances.size(), size_t{ 1 });
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input_at_time(scene::NONE, 0.0), out);
    ASSERT_NEAR(runtime.bounds().max.x, 11.0, 1e-9);
}

namespace
{
    // One node with a triangle in `material`, whose properties the one animation moves: each through the values of
    // consecutive seconds.
    prep::PreparedScene
    scene_with_material(scene::Material material, std::vector<std::pair<std::string, std::vector<float>>> moves)
    {
        prep::PreparedScene s = scene_with_mesh();
        scene::Node node;
        node.mesh = 0;
        add_root(s, node);
        s.metadata.source.format = "glTF";
        s.metadata.materials.push_back(std::move(material));
        scene::Image &image = s.metadata.images.emplace_back();
        image.source_channels = scene::SourceChannels::RGBA;
        image.levels.push_back({ .width = 1, .height = 1, .pixels = { 128, 128, 128, 128 } });
        s.metadata.textures.push_back({ .image = 0 });
        scene::Animation &a = s.metadata.animations.emplace_back();
        for (auto &[path, values] : moves)
        {
            const uint32_t components = path.ends_with("baseColorFactor") ? 4 : 1;
            std::vector<double> times(values.size() / components);
            std::iota(times.begin(), times.end(), 0.0);
            const auto sampler = static_cast<uint32_t>(a.samplers.size());
            a.channels.push_back(fixtures::pointer_channel("/materials/0/" + path, sampler));
            a.samplers.push_back(sampler_of(std::move(times), std::move(values), components));
        }
        prep::MaterialResult prepared = prep::prepare_materials(s.metadata, nullptr);
        s.materials = std::move(prepared.materials);
        s.layer_table = std::move(prepared.layer_table);
        s.animated_materials = std::move(prepared.animated);
        s.meshes[0].primitives[0].material = 1;
        return s;
    }

    const std::string TRANSMISSION = "extensions/KHR_materials_transmission/transmissionFactor";
    const std::string THICKNESS = "extensions/KHR_materials_volume/thicknessFactor";
    const std::string METALLIC = "pbrMetallicRoughness/metallicFactor";
} // namespace

TEST(frame_animation, a_frame_has_the_values_of_its_moment)
{
    scene::Material m;
    m.alpha_mode = scene::AlphaMode::Opaque;
    m.metallic = 0.25f;
    const prep::PreparedScene s = scene_with_material(m, { { METALLIC, { 0.0f, 1.0f, 1.0f, 0.0f } } });
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input_at_time(scene::NONE, 0.0), out);
    ASSERT_EQ(out.materials.size(), size_t{ 1 });
    ASSERT_EQ(out.materials[0].material, 1U);
    ASSERT_TRUE(out.materials[0].changed);
    ASSERT_EQ(out.materials[0].values.metallic, 0.25f);
    runtime.update(input_at_time(0, 0.5), out);
    ASSERT_TRUE(out.materials[0].changed);
    ASSERT_EQ(out.materials[0].values.metallic, 0.5f);
    ASSERT_TRUE(&frame::material_in(out, s.materials, 1) == &out.materials[0].values);
    ASSERT_TRUE(&frame::material_in(out, s.materials, 0) == s.materials.data());
    // At the same time, and at another with the same value.
    runtime.update(input_at_time(0, 0.5), out);
    ASSERT_FALSE(out.materials[0].changed);
    runtime.update(input_at_time(0, 1.25), out);
    ASSERT_TRUE(out.materials[0].changed);
    runtime.update(input_at_time(0, 1.75), out);
    ASSERT_FALSE(out.materials[0].changed);

    // What no backend rendered stays marked, and another description starts from nothing.
    runtime.update(input_at_time(0, 0.5), out);
    runtime.refill(input_at_time(0, 0.5), out);
    ASSERT_TRUE(out.materials[0].changed);
    runtime.update(input_at_time(0, 1.25), out);
    runtime.refill(input_at_time(0, 1.75), out);
    ASSERT_TRUE(out.materials[0].changed);
    frame::FrameDesc other;
    runtime.update(input_at_time(0, 0.5), other);
    ASSERT_TRUE(other.materials[0].changed);
    ASSERT_EQ(other.materials[0].values.metallic, 0.5f);
    runtime.update(input_at_time(scene::NONE, 0.0), out);
    ASSERT_EQ(out.materials[0].values.metallic, 0.25f);
}

TEST(frame_animation, glass_draws_as_glass_only_while_it_transmits)
{
    scene::Material m;
    m.alpha_mode = scene::AlphaMode::Opaque;
    m.sidedness = scene::Sidedness::Double;
    m.transmission.emplace();
    m.volume.emplace();
    const prep::PreparedScene s =
        scene_with_material(m, { { TRANSMISSION, { 0.0f, 0.0f, 1.0f } }, { THICKNESS, { 0.0f, 1.0f, 1.0f } } });
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    const auto draw_at = [&](double time) -> const frame::Draw &
    {
        runtime.update(input_at_time(0, time), out);
        ASSERT_EQ(out.draws.size(), size_t{ 1 });
        return out.draws[0];
    };
    // Without transmission the thickness means nothing.
    ASSERT_TRUE(draw_at(0.5).draw_class == frame::DrawClass::Opaque);
    ASSERT_FALSE(out.draws[0].cull_back);
    ASSERT_TRUE(draw_at(1.5).draw_class == frame::DrawClass::Blend);
    ASSERT_TRUE(out.draws[0].cull_back);
    ASSERT_TRUE(out.dirty.caster_materials);
    ASSERT_TRUE(draw_at(1.75).draw_class == frame::DrawClass::Blend);
    ASSERT_FALSE(out.dirty.caster_materials);
    ASSERT_TRUE(draw_at(0.75).draw_class == frame::DrawClass::Opaque);
    ASSERT_FALSE(out.draws[0].cull_back);
    ASSERT_TRUE(out.dirty.caster_materials);
}

// Redrawing the maps costs more than everything else a color animation does.
TEST(frame_animation, shadow_maps_follow_only_what_they_show)
{
    const auto casters_change = [](scene::AlphaMode mode, const std::string &path, std::vector<float> values)
    {
        scene::Material m;
        m.alpha_mode = mode;
        m.base_color_texture.texture = 0;
        const prep::PreparedScene s = scene_with_material(m, { { path, std::move(values) } });
        ASSERT_EQ(s.animated_materials.size(), size_t{ 1 });
        frame::Runtime runtime(s);
        frame::FrameDesc out;
        runtime.update(input_at_time(0, 0.25), out);
        ASSERT_TRUE(out.dirty.caster_materials);
        runtime.update(input_at_time(0, 0.75), out);
        ASSERT_TRUE(out.materials[0].changed);
        return out.dirty.shadow_casters_changed();
    };
    ASSERT_FALSE(casters_change(scene::AlphaMode::Opaque, METALLIC, { 0.1f, 0.9f }));
    ASSERT_FALSE(casters_change(scene::AlphaMode::Mask, METALLIC, { 0.1f, 0.9f }));
    ASSERT_TRUE(casters_change(scene::AlphaMode::Mask, "alphaCutoff", { 0.1f, 0.9f }));
    const std::string color = "pbrMetallicRoughness/baseColorFactor";
    ASSERT_FALSE(casters_change(scene::AlphaMode::Mask, color, { 0, 0, 0, 0.9f, 1, 1, 1, 0.9f }));
    ASSERT_TRUE(casters_change(scene::AlphaMode::Mask, color, { 1, 1, 1, 0.6f, 1, 1, 1, 0.9f }));
    const std::string rotation = "pbrMetallicRoughness/baseColorTexture/extensions/KHR_texture_transform/rotation";
    ASSERT_TRUE(casters_change(scene::AlphaMode::Mask, rotation, { 0.1f, 0.9f }));
    ASSERT_FALSE(casters_change(scene::AlphaMode::Opaque, rotation, { 0.1f, 0.9f }));

    // A diffuse transmission changes which faces of a closed mesh cast.
    scene::Material m;
    m.alpha_mode = scene::AlphaMode::Opaque;
    m.diffuse_transmission.emplace();
    prep::PreparedScene s = scene_with_material(
        m, { { "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionFactor", { 0.0f, 0.0f, 1.0f } } }
    );
    s.meshes[0].primitives[0].closure = prep::Closure::Closed;
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input_at_time(0, 0.5), out);
    ASSERT_TRUE(out.draws[0].casters == frame::CasterFaces::Both);
    runtime.update(input_at_time(0, 1.5), out);
    ASSERT_TRUE(out.draws[0].casters == frame::CasterFaces::Backs);
    ASSERT_TRUE(out.dirty.caster_materials);
}

// The viewer lets an animation wait for what these frames need, so most files must have none.
TEST(frame_animation, only_what_changes_pipelines_asks_ahead)
{
    const auto frames_ahead = [](const prep::PreparedScene &s)
    {
        frame::Runtime runtime(s);
        frame::FrameDesc now;
        runtime.update(input_at_time(0, 0.0), now);
        std::vector<frame::FrameDesc> out(3);
        runtime.ahead(now, out);
        return out;
    };
    scene::Material m;
    m.alpha_mode = scene::AlphaMode::Opaque;
    m.transmission.emplace().factor = 0.5f;
    ASSERT_TRUE(frames_ahead(scene_with_material(m, { { METALLIC, { 0.0f, 1.0f } } })).empty());
    ASSERT_TRUE(frames_ahead(scene_with_material(m, { { TRANSMISSION, { 0.1f, 1.0f } } })).empty());
    // Opaque alone and glass alone, never both.
    const std::vector<frame::FrameDesc> glass =
        frames_ahead(scene_with_material(m, { { TRANSMISSION, { 0.0f, 1.0f } } }));
    ASSERT_EQ(glass.size(), size_t{ 2 });
    for (const frame::FrameDesc &frame : glass)
    {
        ASSERT_EQ(frame.draws.size(), size_t{ 1 });
    }
    ASSERT_TRUE(glass[0].draws[0].draw_class != glass[1].draws[0].draw_class);
}

TEST(frame_animation, frames_ahead_cover_what_the_look_draws)
{
    scene::Material m;
    m.alpha_mode = scene::AlphaMode::Opaque;
    m.diffuse_transmission.emplace();
    prep::PreparedScene s = scene_with_material(
        m, { { "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionFactor", { 0.0f, 1.0f } } }
    );
    s.meshes[0].primitives[0].closure = prep::Closure::Closed;
    s.meshes[0].primitives[0].material = 0;
    s.meshes[0].primitives[0].variant_materials = { 1 };
    scene::Node mirrored;
    mirrored.mesh = 0;
    mirrored.local.trs.scale = { -1.0, 1.0, 1.0 };
    add_root(s, mirrored);
    s.environments.emplace_back().light_color = { 1.0f, 1.0f, 1.0f };

    frame::Runtime runtime(s);
    frame::FrameDesc now;
    frame::FrameInput input = input_at_time(0, 0.0);
    input.look.shadows = true;
    input.variant = 0;
    runtime.update(input, now);
    std::vector<frame::FrameDesc> out;
    runtime.ahead(now, out);
    ASSERT_EQ(out.size(), size_t{ 1 });
    ASSERT_FALSE(out[0].shadow_maps.empty());
    for (const frame::CasterFaces casters : { frame::CasterFaces::Both, frame::CasterFaces::Backs })
    {
        for (const bool flip : { false, true })
        {
            ASSERT_TRUE(std::ranges::any_of(
                out[0].draws, [&](const frame::Draw &d) { return d.casters == casters && d.flip_winding == flip; }
            ));
        }
    }
}

#if RASTERMINAL_COUNTS_ALLOCATIONS
// Glass comes and goes, so its blocks and the draw list change their size over and over.
TEST(frame_animation, playing_materials_allocates_nothing)
{
    if (allocations::EMPTY_CONTAINERS_ALLOCATE)
    {
        SKIP("this standard library allocates for empty containers");
    }
    scene::Material m;
    m.alpha_mode = scene::AlphaMode::Opaque;
    m.transmission.emplace();
    m.volume.emplace().thickness = 1.0f;
    m.clearcoat.emplace().factor = 1.0f;
    prep::PreparedScene s = scene_with_material(m, { { TRANSMISSION, { 0.0f, 0.0f, 1.0f, 0.0f } } });
    platform::ThreadPool pool(1);
    frame::Runtime runtime(s, &pool);
    frame::FrameDesc out;
    const auto play = [&]
    {
        for (int step = 0; step < 24; ++step)
        {
            runtime.update(input_at_time(0, step * 0.25), out);
        }
    };
    play();
    const allocations::CountedThreads counted(pool);
    allocations::start();
    play();
    ASSERT_EQ(allocations::stop(), size_t{ 0 });
}
#endif
