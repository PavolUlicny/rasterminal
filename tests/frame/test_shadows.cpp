#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/runtime.h"
#include "src/frame/shadows.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace
{
    constexpr double PI = std::numbers::pi;
    constexpr double DEGREE = PI / 180.0;

    // A scene of one triangle spanning [-1, 1] in x and y at z = 0 under a root node at
    // `offset`, so its bounds' center is `offset`.
    prep::PreparedScene triangle_scene(const dvec3 &offset = {})
    {
        prep::PreparedScene s;
        s.materials.emplace_back();
        prep::PreparedPrimitive p;
        p.positions = { { -1.0f, -1.0f, 0.0f }, { 1.0f, -1.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } };
        p.indices = { 0, 1, 2 };
        p.vertex_count = p.positions.size();
        p.bounds = { { -1.0, -1.0, 0.0 }, { 1.0, 1.0, 0.0 }, false };
        s.meshes.emplace_back();
        s.meshes[0].primitives.push_back(std::move(p));
        s.metadata.scenes.emplace_back();
        s.metadata.default_scene = 0;
        scene::Node node;
        node.mesh = 0;
        node.local.trs.translation = offset;
        s.metadata.nodes.push_back(node);
        s.metadata.scenes[0].nodes.push_back(0);
        s.environments.emplace_back();
        return s;
    }

    // Adds a root node carrying a new light; returns the light's index.
    uint32_t add_light(prep::PreparedScene &s, scene::Light light, const dvec3 &position, const dquat &rotation = {})
    {
        const auto index = static_cast<uint32_t>(s.metadata.lights.size());
        s.metadata.lights.push_back(std::move(light));
        scene::Node node;
        node.light = index;
        node.local.trs.translation = position;
        node.local.trs.rotation = rotation;
        s.metadata.scenes[0].nodes.push_back(static_cast<uint32_t>(s.metadata.nodes.size()));
        s.metadata.nodes.push_back(node);
        return index;
    }

    scene::Light point(float intensity, bool casts = true)
    {
        scene::Light light;
        light.type = scene::LightType::Point;
        light.intensity = intensity;
        light.casts_shadows = casts;
        return light;
    }

    frame::FrameInput shadowed_input(const dvec3 &eye = { 0.0, 0.0, 10.0 })
    {
        frame::FrameInput input;
        input.camera.position = eye;
        input.camera.yfov = PI / 2.0;
        input.output_width = 100;
        input.output_height = 100;
        input.look.shadows = true;
        return input;
    }

    // The clip space position, divided by w.
    vec4 project(const mat4 &m, const dvec3 &p)
    {
        const vec4 clip = m * vec4{ static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z), 1.0f };
        return { clip.x / clip.w, clip.y / clip.w, clip.z / clip.w, clip.w };
    }

    std::array<dvec3, 8> corners_from_center(const prep::WorldBounds &b)
    {
        std::array<dvec3, 8> out;
        for (size_t i = 0; i < out.size(); ++i)
        {
            const dvec3 corner{ (i & 1u) != 0 ? b.max.x : b.min.x, (i & 2u) != 0 ? b.max.y : b.min.y,
                                (i & 4u) != 0 ? b.max.z : b.min.z };
            out[i] = corner - b.center;
        }
        return out;
    }

    prep::WorldBounds box(const dvec3 &min, const dvec3 &max)
    {
        prep::WorldBounds b;
        b.min = min;
        b.max = max;
        b.center = (min + max) * 0.5;
        b.radius = length(max - min) * 0.5;
        return b;
    }

    void assert_finite(const frame::ShadowMap &map)
    {
        for (const mat4 &m : map.view_projection)
        {
            for (const auto &column : m.m)
            {
                for (const float v : column)
                {
                    ASSERT_TRUE(std::isfinite(v));
                }
            }
        }
    }

    bool same_bits(const std::vector<frame::ShadowMap> &a, const std::vector<frame::ShadowMap> &b)
    {
        if (a.size() != b.size())
        {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i)
        {
            if (a[i].light != b[i].light || a[i].kind != b[i].kind)
            {
                return false;
            }
            for (size_t f = 0; f < a[i].view_projection.size(); ++f)
            {
                for (size_t c = 0; c < 4; ++c)
                {
                    for (size_t r = 0; r < 4; ++r)
                    {
                        if (std::bit_cast<uint32_t>(a[i].view_projection[f].m[c][r]) !=
                            std::bit_cast<uint32_t>(b[i].view_projection[f].m[c][r]))
                        {
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    }
} // namespace

// Contributions at the center, by luminance over squared distance: 1, 4, 1 (the first light
// again, a tie the lower index wins), 8, 2, and 0 for a bright spot aiming away. A brighter light
// that does not cast and an ambient one stay out.
TEST(shadows, the_four_brightest_casters_get_maps_in_order)
{
    prep::PreparedScene s = triangle_scene();
    add_light(s, point(4.0f), { 2.0, 0.0, 0.0 });
    add_light(s, point(1.0f), { 0.0, 0.5, 0.0 });
    add_light(s, point(4.0f), { 0.0, 0.0, 2.0 });
    add_light(s, point(8.0f), { -1.0, 0.0, 0.0 });
    add_light(s, point(2.0f), { 0.0, -1.0, 0.0 });
    scene::Light spot = point(100.0f);
    spot.type = scene::LightType::Spot;
    // The node's -Z is the spot's axis; at z = -1 it aims away from the center.
    add_light(s, spot, { 0.0, 0.0, -1.0 });
    add_light(s, point(1000.0f, false), { 0.0, 0.0, 1.0 });
    scene::Light ambient = point(1000.0f);
    ambient.type = scene::LightType::Ambient;
    add_light(s, ambient, {});

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(shadowed_input(), out);
    ASSERT_FALSE(out.derived_light);
    ASSERT_EQ(out.shadow_maps.size(), size_t{ 4 });
    const std::array<uint32_t, 4> order = { 3, 1, 4, 0 };
    for (size_t i = 0; i < order.size(); ++i)
    {
        ASSERT_EQ(out.shadow_maps[i].light, order[i]);
        ASSERT_EQ(out.lights[order[i]].shadow_map, static_cast<uint32_t>(i));
        ASSERT_TRUE(out.shadow_maps[i].kind == frame::ShadowMapKind::Cube);
        ASSERT_EQ(out.shadow_maps[i].size, frame::CUBE_FACE_SIZE);
        assert_finite(out.shadow_maps[i]);
    }
    for (const uint32_t unmapped : { 2u, 5u, 6u, 7u })
    {
        ASSERT_EQ(out.lights[unmapped].shadow_map, scene::NONE);
    }
    const std::vector<std::string> &notes = runtime.notes();
    ASSERT_TRUE(
        std::ranges::count(notes, std::string("6 lights cast shadows; the 4 brightest at the scene's center do")) == 1
    );

    const frame::Light &spot_light = out.lights[5];
    ASSERT_EQ(
        frame::caster_contribution(spot_light, { frame::LightType::Spot, { 0.0, 0.0, 1.0 }, { 0.0, 0.0, 1.0 }, 0.78 }),
        0.0
    );
    ASSERT_NEAR(
        frame::caster_contribution(out.lights[1], { frame::LightType::Point, { 0.0, 0.5, 0.0 }, {}, 0.0 }), 4.0, 1e-6
    );
}

TEST(shadows, four_casters_or_fewer_add_no_note)
{
    prep::PreparedScene s = triangle_scene();
    for (int i = 0; i < 4; ++i)
    {
        add_light(s, point(1.0f), { static_cast<double>(i), 2.0, 0.0 });
    }
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(shadowed_input(), out);
    ASSERT_EQ(out.shadow_maps.size(), size_t{ 4 });
    ASSERT_TRUE(runtime.notes().empty());
}

// The environment's light comes from +X (light_direction points toward it); the rotation of 90
// degrees about +Y turns +X to -Z, so the derived light travels along +Z.
TEST(shadows, the_derived_light_casts_when_no_file_light_does)
{
    const auto derived_direction_is_plus_z = [](const frame::FrameDesc &out)
    {
        ASSERT_TRUE(out.derived_light);
        ASSERT_EQ(out.shadow_maps.size(), size_t{ 1 });
        const frame::ShadowMap &map = out.shadow_maps[0];
        ASSERT_EQ(map.light, scene::NONE);
        ASSERT_TRUE(map.kind == frame::ShadowMapKind::Orthographic);
        ASSERT_EQ(map.size, frame::ORTHOGRAPHIC_MAP_SIZE);
        // Along the light's travel only the depth changes, and it falls away from the light.
        const vec4 nearer = project(map.view_projection[0], { 0.2, 0.3, -0.5 });
        const vec4 farther = project(map.view_projection[0], { 0.2, 0.3, 0.5 });
        ASSERT_NEAR(nearer.x, farther.x, 1e-6f);
        ASSERT_NEAR(nearer.y, farther.y, 1e-6f);
        ASSERT_TRUE(nearer.z > farther.z);
    };

    for (int variant = 0; variant < 3; ++variant)
    {
        prep::PreparedScene s = triangle_scene();
        s.environments[0].light_color = { 1.0f, 1.0f, 1.0f };
        s.environments[0].light_direction = { 1.0f, 0.0f, 0.0f };
        frame::FrameInput input = shadowed_input();
        input.look.environment_rotation = static_cast<float>(PI / 2.0);
        if (variant == 0)
        {
            add_light(s, point(5.0f, false), { 0.0, 2.0, 0.0 }); // lights, none casting
        }
        else if (variant == 1)
        {
            add_light(s, point(5.0f), { 0.0, 2.0, 0.0 }); // a casting light, but --no-scene-lights
            input.scene_lights = false;
        }
        frame::Runtime runtime(s);
        frame::FrameDesc out;
        runtime.update(input, out);
        derived_direction_is_plus_z(out);
    }
}

TEST(shadows, a_black_environment_has_no_derived_light)
{
    prep::PreparedScene s = triangle_scene();
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(shadowed_input(), out);
    ASSERT_FALSE(out.derived_light);
    ASSERT_TRUE(out.shadow_maps.empty());
}

TEST(shadows, shadows_off_render_no_map)
{
    prep::PreparedScene s = triangle_scene();
    s.environments[0].light_color = { 1.0f, 1.0f, 1.0f };
    add_light(s, point(1.0f), { 0.0, 2.0, 0.0 });
    frame::FrameInput input = shadowed_input();
    input.look.shadows = false;
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input, out);
    ASSERT_FALSE(out.derived_light);
    ASSERT_TRUE(out.shadow_maps.empty());
    ASSERT_EQ(out.lights[0].shadow_map, scene::NONE);
}

// The view up vector switches from +Y to +Z within a degree of vertical; both sides of the
// switch and an exactly vertical light must still hold the box.
TEST(shadows, an_orthographic_map_holds_every_bounds_corner)
{
    const prep::WorldBounds bounds = box({ -3.0, -1.0, 2.0 }, { 5.0, 4.0, 6.0 });
    const std::array<dvec3, 6> directions = {
        dvec3{ 0.0, -1.0, 0.0 },
        normalize(dvec3{ 0.005, -1.0, 0.003 }),
        normalize(dvec3{ 0.02, -1.0, 0.0 }),
        normalize(dvec3{ 1.0, -1.0, 0.5 }),
        dvec3{ 0.0, 0.0, -1.0 },
        dvec3{ 0.0, 1.0, 0.0 },
    };
    for (const dvec3 &direction : directions)
    {
        const frame::ShadowMap map =
            frame::fit_shadow_map({ frame::LightType::Directional, {}, direction, 0.0 }, bounds);
        ASSERT_TRUE(map.kind == frame::ShadowMapKind::Orthographic);
        assert_finite(map);
        float reach = 0.0f;
        for (const dvec3 &corner : corners_from_center(bounds))
        {
            const vec4 p = project(map.view_projection[0], corner);
            ASSERT_TRUE(std::abs(p.x) <= 1.0f && std::abs(p.y) <= 1.0f);
            ASSERT_TRUE(p.z >= 0.0f && p.z <= 1.0f);
            reach = std::max({ reach, std::abs(p.x), std::abs(p.y) });
        }
        // One texel to spare on each side of the widest axis.
        ASSERT_NEAR(reach, 1.0f - (2.0f / static_cast<float>(frame::ORTHOGRAPHIC_MAP_SIZE)), 1e-5f);
    }
}

// 60 degrees as a glTF file stores it in float, which is just above pi / 3 in double.
TEST(shadows, spots_up_to_60_degrees_get_a_perspective_map)
{
    const prep::WorldBounds bounds = box({ -1.0, -1.0, -1.0 }, { 1.0, 1.0, 1.0 });
    const auto sixty = static_cast<double>(static_cast<float>(60.0 * DEGREE));
    const auto sixty_one = static_cast<double>(static_cast<float>(61.0 * DEGREE));
    const frame::ShadowLight spot{ frame::LightType::Spot, { 0.0, 3.0, 0.0 }, { 0.0, -1.0, 0.0 }, sixty };
    const frame::ShadowMap narrow = frame::fit_shadow_map(spot, bounds);
    ASSERT_TRUE(narrow.kind == frame::ShadowMapKind::Perspective);
    ASSERT_EQ(narrow.size, frame::PERSPECTIVE_MAP_SIZE);
    assert_finite(narrow);
    // The cone's edge lands five texels inside the map's edge, to a tenth of a texel; the axis at
    // its center.
    const double edge = 2.0 * std::tan(sixty);
    const vec4 rim = project(narrow.view_projection[0], { edge, 1.0, 0.0 });
    ASSERT_NEAR(std::max(std::abs(rim.x), std::abs(rim.y)), 1014.0f / 1024.0f, 2e-4f);
    const vec4 axis = project(narrow.view_projection[0], { 0.0, 0.0, 0.0 });
    ASSERT_NEAR(axis.x, 0.0f, 1e-6f);
    ASSERT_NEAR(axis.y, 0.0f, 1e-6f);
    for (const dvec3 &corner : corners_from_center(bounds))
    {
        const vec4 p = project(narrow.view_projection[0], corner);
        ASSERT_TRUE(p.z >= 0.0f && p.z <= 1.0f);
    }

    frame::ShadowLight wide = spot;
    wide.outer_cone = sixty_one;
    const frame::ShadowMap cube = frame::fit_shadow_map(wide, bounds);
    ASSERT_TRUE(cube.kind == frame::ShadowMapKind::Cube);
    ASSERT_EQ(cube.size, frame::CUBE_FACE_SIZE);
}

// What ShadowMap::lift does to the matrix has to look like moving the caster seven texels toward the light.
TEST(shadows, the_lift_moves_casters_seven_texels)
{
    const prep::WorldBounds bounds = box({ -3.0, -1.0, -2.0 }, { 3.0, 1.0, 2.0 });
    const dvec3 travel = normalize(dvec3{ 0.3, -1.0, 0.2 });
    const dvec3 at{ 0.5, 6.0, -0.3 };
    for (const frame::ShadowLight &light : { frame::ShadowLight{ frame::LightType::Directional, {}, travel, 0.0 },
                                             frame::ShadowLight{ frame::LightType::Spot, at, travel, 0.9 },
                                             frame::ShadowLight{ frame::LightType::Point, at, {}, 0.0 } })
    {
        const frame::ShadowMap map = frame::fit_shadow_map(light, bounds, true);
        const bool orthographic = map.kind == frame::ShadowMapKind::Orthographic;
        const size_t face = map.kind == frame::ShadowMapKind::Cube ? 3 : 0; // the light is above
        mat4 lifted = map.view_projection.at(face);
        lifted.m[3][2] += map.lift;
        for (const dvec3 &p : corners_from_center(bounds))
        {
            // Texels grow with the distance from a spot or a point.
            const dvec3 moved =
                orthographic ? p - (travel * (7.0 * static_cast<double>(map.texel)))
                             : light.position + ((p - light.position) * (1.0 - (7.0 * static_cast<double>(map.texel))));
            const vec4 want = project(map.view_projection.at(face), moved);
            const vec4 got = project(lifted, p);
            ASSERT_NEAR(got.x, want.x, 1e-5f);
            ASSERT_NEAR(got.y, want.y, 1e-5f);
            ASSERT_TRUE(std::abs(got.z - want.z) <= 2e-3f * want.z);
            ASSERT_TRUE(got.z > project(map.view_projection.at(face), p).z);
            ASSERT_TRUE(got.z <= 1.0f);
        }
    }

    // Without such casters an orthographic map keeps its depth for the rest.
    const frame::ShadowLight sun{ frame::LightType::Directional, {}, travel, 0.0 };
    const frame::ShadowMap plain = frame::fit_shadow_map(sun, bounds);
    ASSERT_EQ(plain.lift, 0.0f);
    ASSERT_EQ(plain.texel, frame::fit_shadow_map(sun, bounds, true).texel);
    float nearest = 0.0f;
    for (const dvec3 &p : corners_from_center(bounds))
    {
        nearest = std::max(nearest, project(plain.view_projection[0], p).z);
    }
    ASSERT_NEAR(nearest, 1.0f, 1.0f / 2048.0f);
}

// A variant whose material lets light through a closed mesh changes the map that a directional light gets.
TEST(shadows, maps_make_room_for_lifted_casters)
{
    prep::PreparedScene s = triangle_scene();
    s.materials.resize(2);
    s.materials[1].layer_mask = 1u << static_cast<uint32_t>(prep::Layer::DiffuseTransmission);
    s.meshes[0].primitives[0].closure = prep::Closure::Closed;
    s.meshes[0].primitives[0].variant_materials = { 1 };
    scene::Light sun;
    sun.type = scene::LightType::Directional;
    add_light(s, sun, {});
    frame::FrameInput input = shadowed_input();
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input, out);
    ASSERT_EQ(out.shadow_maps.at(0).lift, 0.0f);
    input.variant = 0;
    runtime.update(input, out);
    ASSERT_TRUE(out.shadow_maps.at(0).lift > 0.0f);
    ASSERT_TRUE(out.dirty.shadow_casters_changed());

    // The derived light's map too.
    input.scene_lights = false;
    s.environments[0].light_color = { 1.0f, 1.0f, 1.0f };
    s.environments[0].light_direction = { 0.0f, 1.0f, 0.0f };
    runtime.update(input, out);
    ASSERT_TRUE(out.derived_light);
    ASSERT_TRUE(out.shadow_maps.at(0).lift > 0.0f);
}

// Both backends pick a face with Vulkan's selection rule. The face's matrix must send a receiver to
// where that rule's face coordinates lie between the two-texel borders, and every other face may
// hold it only in its border. The light sits inside the bounds. 2e-4 is a twentieth of a texel.
TEST(shadows, cube_faces_agree_with_vulkan_face_selection)
{
    const prep::WorldBounds bounds = box({ -1.0, -2.0, -1.5 }, { 3.0, 2.0, 1.5 });
    const frame::ShadowLight light{ frame::LightType::Point, { 0.3, -0.2, 0.1 }, {}, 0.0 };
    const frame::ShadowMap map = frame::fit_shadow_map(light, bounds);
    ASSERT_TRUE(map.kind == frame::ShadowMapKind::Cube);
    assert_finite(map);
    const double inner = 508.0 / 512.0;

    // splitmix64, so every platform draws the same directions.
    uint64_t state = 7;
    const auto uniform = [&](double lo, double hi)
    {
        uint64_t z = state += 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        return lo + ((hi - lo) * (static_cast<double>(z >> 11) * 0x1.0p-53));
    };
    const auto unit = [&] { return uniform(-1.0, 1.0); };
    const auto reach = [&] { return uniform(0.05, 3.0); };
    int checked = 0;
    while (checked < 2000)
    {
        const dvec3 r{ unit(), unit(), unit() };
        const double ax = std::abs(r.x);
        const double ay = std::abs(r.y);
        const double az = std::abs(r.z);
        if (dot(r, r) < 1e-4 || ax == ay || ay == az || ax == az)
        {
            continue;
        }
        // The Vulkan specification's table, "Cube Map Face Selection".
        size_t face = 0;
        double sc = 0.0;
        double tc = 0.0;
        double ma = 0.0;
        if (ax >= ay && ax >= az)
        {
            face = r.x > 0.0 ? 0 : 1;
            sc = r.x > 0.0 ? -r.z : r.z;
            tc = -r.y;
            ma = ax;
        }
        else if (ay >= az)
        {
            face = r.y > 0.0 ? 2 : 3;
            sc = r.x;
            tc = r.y > 0.0 ? r.z : -r.z;
            ma = ay;
        }
        else
        {
            face = r.z > 0.0 ? 4 : 5;
            sc = r.z > 0.0 ? r.x : -r.x;
            tc = -r.y;
            ma = az;
        }
        const dvec3 receiver = light.position + (normalize(r) * reach());
        const vec4 p = project(map.view_projection[face], receiver);
        ASSERT_TRUE(p.w > 0.0f);
        ASSERT_TRUE(p.z > 0.0f && p.z < 1.0f);
        ASSERT_NEAR(static_cast<double>(p.x), inner * sc / ma, 2e-4);
        ASSERT_NEAR(static_cast<double>(p.y), -inner * tc / ma, 1e-5);
        for (size_t other = 0; other < 6; ++other)
        {
            if (other == face)
            {
                continue;
            }
            const vec4 q = project(map.view_projection[other], receiver);
            ASSERT_FALSE(q.w > 0.0f && std::abs(q.x) < 0.991f && std::abs(q.y) < 0.991f);
        }
        ++checked;
    }

    // Reverse-Z: nearer the light is larger.
    const vec4 near_point = project(map.view_projection[0], light.position + dvec3{ 0.5, 0.0, 0.0 });
    const vec4 far_point = project(map.view_projection[0], light.position + dvec3{ 2.0, 0.0, 0.0 });
    ASSERT_TRUE(near_point.z > far_point.z);
}

TEST(shadows, maps_stay_bitwise_unchanged_while_the_camera_moves)
{
    for (const bool file_lights : { true, false })
    {
        prep::PreparedScene s = triangle_scene({ 1000.25, -3.5, 2.0 });
        s.environments[0].light_color = { 1.0f, 1.0f, 1.0f };
        if (file_lights)
        {
            add_light(s, point(1.0f), { 1001.0, 2.0, 0.0 });
            scene::Light spot = point(1.0f);
            spot.type = scene::LightType::Spot;
            add_light(s, spot, { 1000.0, 3.0, 0.0 }, from_axis_angle({ 1.0, 0.0, 0.0 }, -PI / 2.0));
            scene::Light sun = point(1.0f);
            sun.type = scene::LightType::Directional;
            add_light(s, sun, {}, from_axis_angle({ 1.0, 0.0, 0.0 }, -PI / 3.0));
        }
        frame::Runtime runtime(s);
        frame::FrameDesc out;
        frame::FrameInput input = shadowed_input({ 1000.0, 0.0, 10.0 });
        runtime.update(input, out);
        ASSERT_EQ(out.derived_light, !file_lights);
        ASSERT_EQ(out.shadow_maps.size(), file_lights ? size_t{ 3 } : size_t{ 1 });
        const std::vector<frame::ShadowMap> before = out.shadow_maps;

        input.camera.position = { 990.123, 7.7, -31.0 };
        input.camera.orientation = from_axis_angle(normalize(dvec3{ 0.3, 1.0, 0.2 }), 2.1);
        runtime.update(input, out);
        ASSERT_TRUE(same_bits(before, out.shadow_maps));
        ASSERT_FALSE(out.dirty.shadow_casters_changed());
    }
}

TEST(shadows, maps_change_with_their_inputs)
{
    prep::PreparedScene s = triangle_scene();
    s.environments[0].light_color = { 1.0f, 1.0f, 1.0f };
    s.environments[0].light_direction = normalize(vec3{ 1.0f, 1.0f, 0.0f });
    const uint32_t lamp = add_light(s, point(1.0f), { 0.0, 2.0, 1.0 });
    scene::Animation slide;
    scene::AnimationSampler sampler;
    sampler.times = { 0.0, 1.0 };
    sampler.values = { 0.0f, 2.0f, 1.0f, 1.0f, 2.0f, 1.0f };
    sampler.components = 3;
    slide.samplers.push_back(sampler);
    scene::AnimationChannel channel;
    channel.sampler = 0;
    channel.node = lamp + 1; // the lamp's node follows the mesh node
    channel.path = scene::AnimationPath::Translation;
    slide.channels.push_back(channel);
    s.metadata.animations.push_back(slide);

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = shadowed_input();
    input.animation = 0;
    runtime.update(input, out);
    ASSERT_TRUE(out.dirty.shadow_casters_changed());
    runtime.update(input, out);
    ASSERT_FALSE(out.dirty.shadow_casters_changed());
    std::vector<frame::ShadowMap> last = out.shadow_maps;

    const auto changes_maps = [&](const frame::FrameInput &next)
    {
        runtime.update(next, out);
        ASSERT_FALSE(same_bits(last, out.shadow_maps));
        last = out.shadow_maps;
    };

    input.time = 0.5; // the light's node moves
    changes_maps(input);
    ASSERT_TRUE(out.dirty.transforms && out.dirty.lights);
    input.up = scene::Axis::PosZ;
    changes_maps(input);
    ASSERT_TRUE(out.dirty.up_axis);
    input.scene_lights = false; // the derived light takes over
    changes_maps(input);
    ASSERT_TRUE(out.dirty.lights && out.derived_light);
    input.look.environment_rotation = 1.0f;
    changes_maps(input);
    ASSERT_TRUE(out.dirty.environment);

    // Off drops the maps; back on, the same maps return, and a backend that dropped its own
    // renders them again.
    input.look.shadows = false;
    runtime.update(input, out);
    ASSERT_TRUE(out.shadow_maps.empty());
    input.look.shadows = true;
    runtime.update(input, out);
    ASSERT_TRUE(same_bits(last, out.shadow_maps));
    ASSERT_FALSE(out.dirty.shadow_casters_changed());
}

// Animation carries the triangle 20 units past its rest box. The map grows to hold it where the
// pose puts it, about the same anchor, and at rest it is the rest pose's map.
TEST(shadows, maps_follow_geometry_that_leaves_the_rest_bounds)
{
    prep::PreparedScene s = triangle_scene();
    s.environments[0].light_color = { 1.0f, 1.0f, 1.0f };
    s.environments[0].light_direction = normalize(vec3{ 0.3f, 1.0f, 0.2f });
    frame::Runtime still(s);
    frame::FrameDesc rest;
    still.update(shadowed_input(), rest);

    scene::Animation slide;
    scene::AnimationSampler sampler;
    // Two seconds long, as the clock wraps at the end: halfway is 20 units along.
    sampler.times = { 0.0, 2.0 };
    sampler.values = { 0.0f, 0.0f, 0.0f, 40.0f, 0.0f, 0.0f };
    sampler.components = 3;
    slide.samplers.push_back(sampler);
    scene::AnimationChannel channel;
    channel.sampler = 0;
    channel.node = 0;
    channel.path = scene::AnimationPath::Translation;
    slide.channels.push_back(channel);
    s.metadata.animations.push_back(slide);
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = shadowed_input();
    input.animation = 0;
    runtime.update(input, out);
    ASSERT_TRUE(same_bits(rest.shadow_maps, out.shadow_maps));

    input.time = 1.0;
    runtime.update(input, out);
    ASSERT_EQ(out.shadow_maps.size(), size_t{ 1 });
    ASSERT_NEAR(out.shadow_anchor.x, 0.0, 0.0);
    for (const dvec3 &corner : { dvec3{ 19.0, -1.0, 0.0 }, dvec3{ 21.0, -1.0, 0.0 }, dvec3{ 20.0, 1.0, 0.0 } })
    {
        const vec4 p = project(out.shadow_maps[0].view_projection[0], corner - out.shadow_anchor);
        ASSERT_TRUE(std::abs(p.x) <= 1.0f && std::abs(p.y) <= 1.0f);
        ASSERT_TRUE(p.z >= 0.0f && p.z <= 1.0f);
    }
}

// A primitive that draws nothing has no box, so wherever its node is, the map keeps its size.
TEST(shadows, primitives_that_draw_nothing_leave_the_maps)
{
    prep::PreparedScene s = triangle_scene();
    s.environments[0].light_color = { 1.0f, 1.0f, 1.0f };
    s.environments[0].light_direction = normalize(vec3{ 0.3f, 1.0f, 0.2f });
    frame::Runtime alone(s);
    frame::FrameDesc expected;
    alone.update(shadowed_input(), expected);

    s.meshes.push_back(s.meshes[0]);
    s.meshes[1].primitives[0].bounds = {};
    scene::Node distant;
    distant.mesh = 1;
    distant.local.trs.translation = { 1e6, 0.0, 0.0 };
    s.metadata.scenes[0].nodes.push_back(static_cast<uint32_t>(s.metadata.nodes.size()));
    s.metadata.nodes.push_back(distant);
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(shadowed_input(), out);
    ASSERT_EQ(out.shadow_maps.size(), size_t{ 1 });
    ASSERT_TRUE(same_bits(expected.shadow_maps, out.shadow_maps));
}

TEST(shadows, toggles_without_a_map_change_keep_the_maps)
{
    prep::PreparedScene s = triangle_scene();
    s.environments[0].light_color = { 1.0f, 1.0f, 1.0f };
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = shadowed_input();
    input.look.shadows = false;
    runtime.update(input, out);
    runtime.update(input, out);
    ASSERT_TRUE(out.shadow_maps.empty());

    input.look.shadows = true;
    runtime.update(input, out);
    ASSERT_TRUE(out.look.shadows && !out.shadow_maps.empty());
    const std::vector<frame::ShadowMap> maps = out.shadow_maps;
    // The headlight never casts: it changes the lights but no map.
    input.headlight = true;
    runtime.update(input, out);
    ASSERT_TRUE(out.dirty.lights && !out.dirty.shadow_casters_changed());
    ASSERT_TRUE(same_bits(maps, out.shadow_maps));
    ASSERT_EQ(out.lights.back().shadow_map, scene::NONE);
    // The ground receives only: it renders no map, so it invalidates none.
    input.look.ground = true;
    runtime.update(input, out);
    ASSERT_TRUE(out.ground.on && out.look.ground);
    ASSERT_FALSE(out.dirty.shadow_casters_changed());
    ASSERT_TRUE(same_bits(maps, out.shadow_maps));
}

// The triangle sits at z = 5 before --up; after it the lowest point along the new up is under
// the center, wherever up came from.
TEST(shadows, the_ground_lies_under_the_bounds_for_every_up_axis)
{
    const prep::PreparedScene s = triangle_scene({ 0.5, 0.0, 5.0 });
    for (const scene::Axis up : { scene::Axis::PosX, scene::Axis::NegX, scene::Axis::PosY, scene::Axis::NegY,
                                  scene::Axis::PosZ, scene::Axis::NegZ })
    {
        frame::Runtime runtime(s);
        frame::FrameDesc out;
        frame::FrameInput input = shadowed_input({ 3.0, 4.0, 20.0 });
        input.up = up;
        input.look.ground = true;
        runtime.update(input, out);
        const prep::WorldBounds &b = runtime.bounds();
        ASSERT_TRUE(out.ground.on);
        const vec3 &g = out.ground.center;
        const dvec3 center = dvec3{ static_cast<double>(g.x), static_cast<double>(g.y), static_cast<double>(g.z) } +
                             input.camera.position;
        ASSERT_NEAR(center.x, b.center.x, 1e-5);
        ASSERT_NEAR(center.y, b.min.y - (5e-4 * b.radius), 1e-5);
        ASSERT_TRUE(center.y < b.min.y);
        ASSERT_NEAR(center.z, b.center.z, 1e-5);
        ASSERT_NEAR(out.ground.half_extent, static_cast<float>(4.0 * b.radius), 1e-6f);
        // 2% of the bounds' diameter, whether AO is on or not.
        ASSERT_NEAR(out.ao_radius, static_cast<float>(0.04 * b.radius), 1e-7f);
    }
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(shadowed_input(), out);
    ASSERT_FALSE(out.ground.on);
}

TEST(shadows, direct_light_in_use_ignores_ambient_and_hidden_lights)
{
    prep::PreparedScene s = triangle_scene();
    ASSERT_FALSE(frame::has_direct_light(s.metadata));
    scene::Light ambient = point(1.0f);
    ambient.type = scene::LightType::Ambient;
    add_light(s, ambient, {});
    ASSERT_FALSE(frame::has_direct_light(s.metadata));
    add_light(s, point(1.0f), {});
    s.metadata.nodes.back().visible = false;
    ASSERT_FALSE(frame::has_direct_light(s.metadata));
    s.metadata.nodes.back().visible = true;
    ASSERT_TRUE(frame::has_direct_light(s.metadata));
}

// Backends key their cached maps on this: the light index and a cube's unused faces of a flat map
// do not change the depth a map holds.
TEST(shadows, same_shadow_map_compares_what_the_depth_depends_on)
{
    frame::ShadowMap a;
    a.size = 2048;
    a.view_projection[0] = mat4::identity();
    frame::ShadowMap b = a;
    b.light = 3;
    b.view_projection[5].m[0][0] = 7.0f;
    ASSERT_TRUE(frame::same_shadow_map(a, b));
    b.view_projection[0].m[3][1] = std::nextafter(0.0f, 1.0f);
    ASSERT_FALSE(frame::same_shadow_map(a, b));
    b = a;
    b.size = 1024;
    ASSERT_FALSE(frame::same_shadow_map(a, b));

    frame::ShadowMap cube = a;
    cube.kind = frame::ShadowMapKind::Cube;
    cube.size = 512;
    frame::ShadowMap other = cube;
    ASSERT_TRUE(frame::same_shadow_map(cube, other));
    other.view_projection[5].m[0][0] = 7.0f;
    ASSERT_FALSE(frame::same_shadow_map(cube, other));
    ASSERT_FALSE(frame::same_shadow_map(a, cube));
}
