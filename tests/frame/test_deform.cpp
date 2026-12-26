#include "tests/test.h"

#include "src/frame/deform.h"
#include "src/frame/frame_desc.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace
{
    constexpr double PI = std::numbers::pi;

    void assert_vec3_near(const vec3 &a, const vec3 &b, float eps)
    {
        ASSERT_NEAR(a.x, b.x, eps);
        ASSERT_NEAR(a.y, b.y, eps);
        ASSERT_NEAR(a.z, b.z, eps);
    }

    dmat4 translate(const dvec3 &t)
    {
        return from_trs(t, {}, { 1.0, 1.0, 1.0 });
    }

    dmat4 rotate_about(const dvec3 &axis, double radians)
    {
        return from_trs({}, from_axis_angle(axis, radians), { 1.0, 1.0, 1.0 });
    }

    frame::Deformed morphed(const prep::PreparedPrimitive &primitive, const std::vector<float> &weights)
    {
        std::vector<frame::detail::MorphTerm> terms;
        for (size_t t = 0; t < weights.size(); ++t)
        {
            frame::detail::add_morph_terms(primitive.targets[t], weights[t], terms);
        }
        frame::detail::DeformSource source;
        source.primitive = &primitive;
        source.terms = terms;
        frame::Deformed out;
        frame::detail::deform(source, out, nullptr);
        return out;
    }

    // Vertex v of `primitive` bound to joints a and b of the skin with weights wa and wb, the
    // two in separate joint sets so the sum runs over sets.
    void bind(prep::PreparedPrimitive &primitive, size_t v, uint16_t a, float wa, uint16_t b, float wb)
    {
        primitive.joints.resize(2);
        for (scene::JointSet &set : primitive.joints)
        {
            set.joints.resize(primitive.positions.size());
            set.weights.resize(primitive.positions.size());
        }
        primitive.joints[0].joints[v] = { a, 0, 0, 0 };
        primitive.joints[0].weights[v] = { wa, 0.0f, 0.0f, 0.0f };
        primitive.joints[1].joints[v] = { b, 0, 0, 0 };
        primitive.joints[1].weights[v] = { wb, 0.0f, 0.0f, 0.0f };
    }

    frame::Deformed skinned(
        const prep::PreparedPrimitive &primitive,
        const scene::Skin &skin,
        const std::vector<dmat4> &world,
        scene::SkinningMethod method,
        const dvec3 &origin = {},
        const std::vector<float> &share = {}
    )
    {
        frame::detail::SkinPose pose;
        ASSERT_TRUE(frame::detail::pose_skin(skin, world, 0, method, pose));
        frame::detail::DeformSource source;
        source.primitive = &primitive;
        source.origin = origin;
        source.skin = &pose;
        source.dual_share = share;
        frame::Deformed out;
        frame::detail::deform(source, out, nullptr);
        return out;
    }

    float length3(const vec3 &v)
    {
        return std::sqrt(dot(v, v));
    }
} // namespace

// Shapes at 0.5 and 1.0 on one target: the delta is piecewise linear through the rest pose at
// 0, so 0.25 is half the first shape, 0.75 halfway between the shapes, and 1.5 continues the
// last segment.
TEST(frame_deform, morph_in_between_shapes_are_piecewise_linear)
{
    prep::PreparedPrimitive p;
    p.positions = { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } };
    scene::MorphTarget target;
    scene::MorphShape half;
    half.weight = 0.5f;
    half.positions.assign(2, { 1.0f, 0.0f, 0.0f });
    scene::MorphShape full;
    full.positions.assign(2, { 0.0f, 1.0f, 0.0f });
    target.shapes = { half, full };
    p.targets = { target };

    assert_vec3_near(morphed(p, { 0.25f }).positions[0], { 0.5f, 0.0f, 0.0f }, 1e-6f);
    assert_vec3_near(morphed(p, { 0.75f }).positions[0], { 0.5f, 0.5f, 0.0f }, 1e-6f);
    assert_vec3_near(morphed(p, { 1.5f }).positions[0], { -1.0f, 2.0f, 0.0f }, 1e-6f);
    assert_vec3_near(morphed(p, { -0.5f }).positions[0], { -1.0f, 0.0f, 0.0f }, 1e-6f);
    assert_vec3_near(morphed(p, { 0.0f }).positions[1], { 0.0f, 0.0f, 0.0f }, 0.0f);
}

// A sparse shape moves only its listed vertices; its normal delta is renormalized and the
// tangent keeps its handedness.
TEST(frame_deform, a_sparse_shape_adds_only_at_its_vertices)
{
    prep::PreparedPrimitive p;
    p.positions.assign(3, { 1.0f, 1.0f, 1.0f });
    p.normals.assign(3, { 0.0f, 0.0f, 1.0f });
    p.tangents.assign(3, { 1.0f, 0.0f, 0.0f, -1.0f });
    scene::MorphShape shape;
    shape.vertices = { 1 };
    shape.positions = { { 0.0f, 0.0f, 2.0f } };
    shape.normals = { { 2.0f, 0.0f, 0.0f } };
    shape.tangents = { { 0.0f, 2.0f, 0.0f } };
    p.targets.resize(1);
    p.targets[0].shapes = { shape };

    const frame::Deformed out = morphed(p, { 0.5f });
    assert_vec3_near(out.positions[0], { 1.0f, 1.0f, 1.0f }, 0.0f);
    assert_vec3_near(out.positions[1], { 1.0f, 1.0f, 2.0f }, 1e-6f);
    assert_vec3_near(out.positions[2], { 1.0f, 1.0f, 1.0f }, 0.0f);
    const float h = std::sqrt(0.5f);
    assert_vec3_near(out.normals[1], { h, 0.0f, h }, 1e-6f);
    assert_vec3_near(out.normals[0], { 0.0f, 0.0f, 1.0f }, 1e-6f);
    assert_vec3_near({ out.tangents[1].x, out.tangents[1].y, out.tangents[1].z }, { h, h, 0.0f }, 1e-6f);
    ASSERT_EQ(out.tangents[1].w, -1.0f);
}

// Joint 1 sits at x = 1 and bends 90 degrees about Z. The skinned node is 5 units along Z and
// turned 90 degrees about Y, which only the vertex without weights follows. Results are
// relative to the anchor, the node's world translation.
TEST(frame_deform, linear_skinning_bends_two_joints)
{
    prep::PreparedPrimitive p;
    p.positions = { { 2.0f, 0.0f, 0.0f }, { 1.5f, 0.0f, 0.0f }, { 3.0f, 0.0f, 0.0f } };
    p.normals.assign(3, { 1.0f, 0.0f, 0.0f });
    bind(p, 0, 0, 0.0f, 1, 1.0f);
    bind(p, 1, 0, 1.0f, 1, 1.0f);
    bind(p, 2, 0, 0.0f, 1, 0.0f);

    scene::Skin skin;
    skin.joints = { 1, 2 };
    skin.inverse_bind_matrices = { dmat4{}, translate({ -1.0, 0.0, 0.0 }) };
    const std::vector<dmat4> world = { translate({ 0.0, 0.0, 5.0 }) * rotate_about({ 0.0, 1.0, 0.0 }, PI / 2.0),
                                       dmat4{},
                                       translate({ 1.0, 0.0, 0.0 }) * rotate_about({ 0.0, 0.0, 1.0 }, PI / 2.0) };

    const frame::Deformed out = skinned(p, skin, world, scene::SkinningMethod::Linear);
    assert_vec3_near(out.positions[0], { 1.0f, 1.0f, -5.0f }, 1e-6f);
    assert_vec3_near(out.normals[0], { 0.0f, 1.0f, 0.0f }, 1e-6f);
    // Weights 1 and 1 in two sets are halves: halfway between (1.5, 0, 0) and (1, 0.5, 0).
    assert_vec3_near(out.positions[1], { 1.25f, 0.25f, -5.0f }, 1e-6f);
    // node_world * p - anchor: Ry(90) takes +X to -Z.
    assert_vec3_near(out.positions[2], { 0.0f, 0.0f, -3.0f }, 1e-6f);
    assert_vec3_near(out.normals[2], { 0.0f, 0.0f, -1.0f }, 1e-6f);
}

// A joint scaled 2 along X: normals take the inverse transpose, (1, 1) becomes (0.5, 1), while
// tangents take the matrix itself and keep their handedness. The mesh origin is part of p.
TEST(frame_deform, skinned_normals_use_the_inverse_transpose)
{
    prep::PreparedPrimitive p;
    const float h = std::sqrt(0.5f);
    p.positions = { { 1.0f, 0.0f, 0.0f } };
    p.normals = { { h, h, 0.0f } };
    p.tangents = { { h, -h, 0.0f, -1.0f } };
    bind(p, 0, 0, 1.0f, 0, 0.0f);
    scene::Skin skin;
    skin.joints = { 1 };
    const std::vector<dmat4> world = { dmat4{}, from_trs({}, {}, { 2.0, 1.0, 1.0 }) };

    const frame::Deformed out = skinned(p, skin, world, scene::SkinningMethod::Linear, { 1.0, 2.0, 0.0 });
    assert_vec3_near(out.positions[0], { 4.0f, 2.0f, 0.0f }, 1e-6f);
    const float n = 1.0f / std::sqrt(1.25f);
    assert_vec3_near(out.normals[0], { 0.5f * n, n, 0.0f }, 1e-6f);
    const float t = 1.0f / std::sqrt(5.0f);
    assert_vec3_near({ out.tangents[0].x, out.tangents[0].y, out.tangents[0].z }, { 2.0f * t, -t, 0.0f }, 1e-6f);
    ASSERT_EQ(out.tangents[0].w, -1.0f);
}

// The candy wrapper: joint 1 twists half a turn about X. Halfway between the joints a vertex
// one unit off the axis collapses onto it under linear blending; dual quaternions turn it a
// quarter and keep it on the unit circle.
TEST(frame_deform, dual_quaternions_keep_volume_where_linear_collapses)
{
    prep::PreparedPrimitive p;
    p.positions = { { 0.0f, 1.0f, 0.0f } };
    p.normals = { { 0.0f, 1.0f, 0.0f } };
    bind(p, 0, 0, 0.5f, 1, 0.5f);
    scene::Skin skin;
    skin.joints = { 1, 2 };
    const std::vector<dmat4> world = { dmat4{}, dmat4{}, rotate_about({ 1.0, 0.0, 0.0 }, PI) };

    const frame::Deformed linear = skinned(p, skin, world, scene::SkinningMethod::Linear);
    ASSERT_TRUE(length3(linear.positions[0]) < 1e-6f);

    const frame::Deformed dual = skinned(p, skin, world, scene::SkinningMethod::DualQuaternion);
    ASSERT_NEAR(length3(dual.positions[0]), 1.0f, 1e-6f);
    ASSERT_NEAR(std::abs(dual.positions[0].z), 1.0f, 1e-6f);
    ASSERT_NEAR(std::abs(dual.normals[0].z), 1.0f, 1e-6f);

    // Blended at share 0 is linear and at share 1 dual quaternion.
    const frame::Deformed at0 = skinned(p, skin, world, scene::SkinningMethod::Blended, {}, { 0.0f });
    assert_vec3_near(at0.positions[0], linear.positions[0], 0.0f);
    const frame::Deformed at1 = skinned(p, skin, world, scene::SkinningMethod::Blended, {}, { 1.0f });
    assert_vec3_near(at1.positions[0], dual.positions[0], 1e-7f);
    assert_vec3_near(at1.normals[0], dual.normals[0], 1e-7f);
}

// Dual quaternions with a scaled joint: the stretch carries the scale, so a single joint
// matches linear skinning.
TEST(frame_deform, dual_quaternions_carry_joint_scale)
{
    prep::PreparedPrimitive p;
    p.positions = { { 1.0f, 2.0f, 3.0f } };
    bind(p, 0, 0, 1.0f, 0, 0.0f);
    scene::Skin skin;
    skin.joints = { 1 };
    const std::vector<dmat4> world = {
        dmat4{}, from_trs({ 1.0, -2.0, 0.5 }, from_axis_angle({ 1.0, 2.0, 3.0 }, 0.8), { 2.0, 0.5, 3.0 })
    };
    const frame::Deformed linear = skinned(p, skin, world, scene::SkinningMethod::Linear);
    const frame::Deformed dual = skinned(p, skin, world, scene::SkinningMethod::DualQuaternion);
    assert_vec3_near(dual.positions[0], linear.positions[0], 1e-5f);
}

// The same bend 10^7 units from the origin: joints, node and mesh origin all far away. Stored
// relative to the anchor, the result matches the bend at the origin to float precision.
TEST(frame_deform, skinning_far_from_the_origin_keeps_precision)
{
    prep::PreparedPrimitive p;
    p.positions = { { 2.0f, 0.0f, 0.0f }, { 1.5f, 0.0f, 0.0f } };
    bind(p, 0, 0, 0.0f, 1, 1.0f);
    bind(p, 1, 0, 1.0f, 1, 1.0f);
    const auto run = [&](const dvec3 &c)
    {
        scene::Skin skin;
        skin.joints = { 1, 2 };
        skin.inverse_bind_matrices = { translate(-c), translate({ -1.0, 0.0, 0.0 }) * translate(-c) };
        const std::vector<dmat4> world = { translate(c), translate(c),
                                           translate(c) * translate({ 1.0, 0.0, 0.0 }) *
                                               rotate_about({ 0.0, 0.0, 1.0 }, PI / 2.0) };
        return skinned(p, skin, world, scene::SkinningMethod::Linear, c);
    };
    const frame::Deformed near = run({});
    const frame::Deformed far = run({ 1e7, 0.0, -1e7 });
    assert_vec3_near(far.positions[0], near.positions[0], 1e-6f);
    assert_vec3_near(far.positions[1], near.positions[1], 1e-6f);
    assert_vec3_near(near.positions[0], { 1.0f, 1.0f, 0.0f }, 1e-6f);
}

TEST(frame_deform, pose_skin_reports_changes_and_mirrors)
{
    scene::Skin skin;
    skin.joints = { 1, 2 };
    std::vector<dmat4> world = { translate({ 3.0, 0.0, 0.0 }), dmat4{}, dmat4{} };
    frame::detail::SkinPose pose;
    ASSERT_TRUE(frame::detail::pose_skin(skin, world, 0, scene::SkinningMethod::Linear, pose));
    ASSERT_FALSE(frame::detail::pose_skin(skin, world, 0, scene::SkinningMethod::Linear, pose));
    ASSERT_EQ(pose.joints[0].m[12], -3.0);
    ASSERT_FALSE(pose.flip);

    world[1] = from_trs({}, {}, { -1.0, 1.0, 1.0 });
    world[2] = world[1];
    ASSERT_TRUE(frame::detail::pose_skin(skin, world, 0, scene::SkinningMethod::Linear, pose));
    ASSERT_TRUE(pose.flip);

    // Vertices without weights follow the node, which turns here without its joints.
    world[0] = translate({ 3.0, 0.0, 0.0 }) * rotate_about({ 0.0, 1.0, 0.0 }, PI / 2.0);
    ASSERT_TRUE(frame::detail::pose_skin(skin, world, 0, scene::SkinningMethod::Linear, pose));
    ASSERT_FALSE(frame::detail::pose_skin(skin, world, 0, scene::SkinningMethod::Linear, pose));
}
