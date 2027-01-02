#include "tests/math_helpers.h"
#include "tests/test.h"

#include "tests/loader_util.h"

#include "src/frame/animation.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/import/import.h"
#include "src/math/bounds.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/geometry.h"
#include "src/prep/material.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace
{
    constexpr double PI = std::numbers::pi;

    dbox bounds_of(const std::vector<vec3> &positions)
    {
        dbox b;
        for (const vec3 &p : positions)
        {
            b.extend(to_dvec3(p));
        }
        return b;
    }

    // A triangle in the z = 0 plane spanning [-1, 1] in x and y: its bounding sphere is the
    // box's, radius sqrt(2) around the origin.
    prep::PreparedPrimitive triangle(uint32_t material = 0, scene::Topology topology = scene::Topology::Triangles)
    {
        prep::PreparedPrimitive p;
        p.topology = topology;
        p.positions = { { -1.0f, -1.0f, 0.0f }, { 1.0f, -1.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } };
        if (topology != scene::Topology::Points)
        {
            p.indices = { 0, 1, 2 };
        }
        p.vertex_count = p.positions.size();
        p.bounds = bounds_of(p.positions);
        p.material = material;
        return p;
    }

    prep::Material material(prep::AlphaClass alpha_class, bool double_sided)
    {
        prep::Material m;
        m.alpha_class = alpha_class;
        m.double_sided = double_sided;
        return m;
    }

    // A scene with the default material, `meshes` one-triangle meshes and no nodes.
    prep::PreparedScene scene_with_meshes(size_t meshes)
    {
        prep::PreparedScene s;
        s.materials.push_back(prep::Material{});
        for (size_t i = 0; i < meshes; ++i)
        {
            prep::PreparedMesh mesh;
            mesh.primitives.push_back(triangle());
            s.meshes.push_back(std::move(mesh));
        }
        s.metadata.scenes.emplace_back();
        s.metadata.default_scene = 0;
        return s;
    }

    uint32_t add_node(prep::PreparedScene &s, scene::Node node, uint32_t parent = scene::NONE)
    {
        const auto index = static_cast<uint32_t>(s.metadata.nodes.size());
        node.parent = parent;
        if (parent == scene::NONE)
        {
            s.metadata.scenes[0].nodes.push_back(index);
        }
        else
        {
            s.metadata.nodes[parent].children.push_back(index);
        }
        s.metadata.nodes.push_back(std::move(node));
        return index;
    }

    scene::Node mesh_node(uint32_t mesh, const dvec3 &translation = {})
    {
        scene::Node node;
        node.mesh = mesh;
        node.local.trs.translation = translation;
        return node;
    }

    // A free perspective camera at `position` looking down -Z, 90 degrees vertically, on a
    // square 100 by 100 viewport.
    frame::FrameInput input_at(const dvec3 &position)
    {
        frame::FrameInput input;
        input.camera.position = position;
        input.camera.yfov = PI / 2.0;
        input.camera.znear = 0.01;
        input.output_width = 100;
        input.output_height = 100;
        return input;
    }

    frame::FrameDesc frame_of(const prep::PreparedScene &s, const frame::FrameInput &input)
    {
        frame::Runtime runtime(s);
        frame::FrameDesc out;
        runtime.update(input, out);
        return out;
    }

    vec3 instance_translation(const frame::FrameDesc &desc, size_t i)
    {
        const frame::InstanceTransform &t = desc.instances[i];
        return { t.rows[0].w, t.rows[1].w, t.rows[2].w };
    }

    void assert_vec3_near(const vec3 &a, const vec3 &b, float eps)
    {
        ASSERT_NEAR(a.x, b.x, eps);
        ASSERT_NEAR(a.y, b.y, eps);
        ASSERT_NEAR(a.z, b.z, eps);
    }

    dquat axis_angle(const dvec3 &axis, double radians)
    {
        return from_axis_angle(axis, radians);
    }

    // The meshes drawn, one entry per instance in draw order.
    std::vector<uint32_t> drawn_meshes(const frame::FrameDesc &desc)
    {
        std::vector<uint32_t> meshes;
        for (const frame::Draw &draw : desc.draws)
        {
            meshes.insert(meshes.end(), draw.instance_count, draw.mesh);
        }
        return meshes;
    }

    // Each draw's instances, in order, are the instances array without gaps.
    void assert_draws_cover_instances(const frame::FrameDesc &desc)
    {
        uint32_t next = 0;
        for (const frame::Draw &draw : desc.draws)
        {
            ASSERT_EQ(draw.first_instance, next);
            ASSERT_TRUE(draw.instance_count > 0);
            next += draw.instance_count;
        }
        ASSERT_EQ(size_t{ next }, desc.instances.size());
        ASSERT_EQ(desc.instance_nodes.size(), desc.instances.size());
    }

    void assert_identity(const mat4 &m, float eps)
    {
        for (size_t c = 0; c < 4; ++c)
        {
            for (size_t r = 0; r < 4; ++r)
            {
                ASSERT_NEAR(m.m[c][r], c == r ? 1.0f : 0.0f, eps);
            }
        }
    }

    // The prepared scene a loaded file gives, with only what the frame module reads: the
    // materials as preparation resolves them and each primitive's positions and bounds.
    prep::PreparedScene prepare(scene::Scene s)
    {
        prep::PreparedScene out;
        out.materials = prep::prepare_materials(s, nullptr).materials;
        for (const scene::Mesh &mesh : s.meshes)
        {
            prep::PreparedMesh prepared;
            for (const scene::Primitive &primitive : mesh.primitives)
            {
                prep::PreparedPrimitive p;
                p.topology = primitive.topology;
                p.positions = primitive.vertices.positions;
                p.vertex_count = p.positions.size();
                p.indices = primitive.indices;
                p.bounds = bounds_of(p.positions);
                p.material = primitive.material == scene::NONE ? 0 : primitive.material + 1;
                p.variant_materials.assign(s.variants.size(), scene::NONE);
                for (const scene::VariantMapping &mapping : primitive.variants)
                {
                    for (const uint32_t variant : mapping.variants)
                    {
                        p.variant_materials[variant] = mapping.material + 1;
                    }
                }
                prepared.primitives.push_back(std::move(p));
            }
            out.meshes.push_back(std::move(prepared));
        }
        out.metadata = std::move(s);
        return out;
    }

    prep::PreparedScene load(const std::string &path)
    {
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import_scene(\"" + path + "\") failed: " + result.error);
        }
        return prepare(std::move(result.scene));
    }

    scene::AnimationSampler linear_sampler(std::vector<double> times, std::vector<float> values, uint32_t components)
    {
        scene::AnimationSampler sampler;
        sampler.times = std::move(times);
        sampler.values = std::move(values);
        sampler.components = components;
        return sampler;
    }

    // Adds a channel driving `path` of `node`, with a sampler of its own, to `animation`.
    void
    add_channel(scene::Animation &animation, uint32_t node, scene::AnimationPath path, scene::AnimationSampler sampler)
    {
        scene::AnimationChannel channel;
        channel.sampler = static_cast<uint32_t>(animation.samplers.size());
        channel.node = node;
        channel.path = path;
        animation.samplers.push_back(std::move(sampler));
        animation.channels.push_back(channel);
    }

    // `count` vertices zigzagging along +X from 0 to 2, skinned by joint 0 at the origin and
    // joint 1 at x = 1 with weights by x. Animation 0 turns joint 1 from 0 to 90 degrees about Z
    // over a second and drives a dense morph target, which lifts every vertex along Z, from 0
    // to 1. The skinned node sits 2 units down -Z with three instances, which do not apply.
    prep::PreparedScene skinned_strip(size_t count)
    {
        prep::PreparedScene s = scene_with_meshes(1);
        prep::PreparedPrimitive &p = s.meshes[0].primitives[0];
        p.positions.clear();
        p.indices.clear();
        scene::JointSet set;
        for (size_t i = 0; i < count; ++i)
        {
            const float x = 2.0f * static_cast<float>(i) / static_cast<float>(count - 1);
            p.positions.emplace_back(x, i % 2 == 0 ? 0.0f : 0.1f, 0.0f);
            p.normals.emplace_back(0.0f, 0.0f, 1.0f);
            p.tangents.emplace_back(1.0f, 0.0f, 0.0f, 1.0f);
            set.joints.push_back({ 0, 1, 0, 0 });
            set.weights.emplace_back(1.0f - (x * 0.5f), x * 0.5f, 0.0f, 0.0f);
            if (i + 2 < count)
            {
                p.indices.insert(
                    p.indices.end(),
                    { static_cast<uint32_t>(i), static_cast<uint32_t>(i + 1), static_cast<uint32_t>(i + 2) }
                );
            }
        }
        p.joints = { set };
        p.vertex_count = p.positions.size();
        p.bounds = bounds_of(p.positions);
        scene::MorphShape lift;
        lift.positions.assign(count, { 0.0f, 0.0f, 0.5f });
        lift.normals.assign(count, { 0.1f, 0.0f, 0.0f });
        p.targets.resize(1);
        p.targets[0].shapes = { lift };

        scene::Node skinned = mesh_node(0, { 0.0, 0.0, -2.0 });
        skinned.skin = 0;
        skinned.instances.resize(3);
        add_node(s, skinned);
        const uint32_t root = add_node(s, scene::Node{});
        scene::Node bend;
        bend.local.trs.translation = { 1.0, 0.0, 0.0 };
        const uint32_t joint = add_node(s, bend, root);
        scene::Skin skin;
        skin.joints = { root, joint };
        skin.inverse_bind_matrices = { dmat4{}, from_trs({ -1.0, 0.0, 0.0 }, {}, { 1.0, 1.0, 1.0 }) };
        s.metadata.skins.push_back(skin);

        const auto h = static_cast<float>(std::sqrt(0.5));
        scene::Animation animation;
        add_channel(
            animation, joint, scene::AnimationPath::Rotation,
            linear_sampler({ 0.0, 1.0 }, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, h, h }, 4)
        );
        add_channel(animation, 0, scene::AnimationPath::Weights, linear_sampler({ 0.0, 1.0 }, { 0.0f, 1.0f }, 1));
        s.metadata.animations.push_back(animation);
        return s;
    }

    frame::FrameInput playing(const dvec3 &eye, uint32_t animation, double time)
    {
        frame::FrameInput input = input_at(eye);
        input.animation = animation;
        input.time = time;
        return input;
    }

    bool same_vec3s(const std::vector<vec3> &a, const std::vector<vec3> &b)
    {
        return std::ranges::equal(
            a, b, [](const vec3 &x, const vec3 &y) { return x.x == y.x && x.y == y.y && x.z == y.z; }
        );
    }

    bool same_vec4s(const std::vector<vec4> &a, const std::vector<vec4> &b)
    {
        return std::ranges::equal(
            a, b, [](const vec4 &x, const vec4 &y) { return x.x == y.x && x.y == y.y && x.z == y.z && x.w == y.w; }
        );
    }

    // A glTF sample model from the cache tools/fetch_scenes.py fills, or from
    // $RASTERMINAL_SAMPLE_ASSETS; empty when it is not there.
    std::string sample_model(const std::string &relative)
    {
        std::vector<std::string> roots;
        // NOLINTBEGIN(concurrency-mt-unsafe): tests run on one thread.
        if (const char *assets = std::getenv("RASTERMINAL_SAMPLE_ASSETS"))
        {
            roots.emplace_back(assets);
        }
        if (const char *cache = std::getenv("XDG_CACHE_HOME"))
        {
            roots.push_back(std::string(cache) + "/rasterminal/glTF-Sample-Assets");
        }
        if (const char *home = std::getenv("HOME"))
        {
            roots.push_back(std::string(home) + "/.cache/rasterminal/glTF-Sample-Assets");
        }
        // NOLINTEND(concurrency-mt-unsafe)
        for (const std::string &root : roots)
        {
            const std::filesystem::path path = std::filesystem::path(root) / "Models" / relative;
            std::error_code error;
            if (std::filesystem::is_regular_file(path, error))
            {
                return path.string();
            }
        }
        return {};
    }

    // Through the importer and preparation's materials and geometry, which keep the morph
    // targets and joint sets the frame module deforms.
    prep::PreparedScene load_prepared(const std::string &path)
    {
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import_scene(\"" + path + "\") failed: " + result.error);
        }
        prep::MaterialResult materials = prep::prepare_materials(result.scene, nullptr);
        prep::GeometryResult geometry = prep::prepare_geometry(result.scene, materials, {}, nullptr, nullptr);
        prep::PreparedScene out;
        out.materials = std::move(materials.materials);
        out.meshes = std::move(geometry.meshes);
        out.metadata = std::move(result.scene);
        out.metadata.meshes.clear();
        return out;
    }

    // Plays every animation, then all at once, over three loops forward and one backward, on
    // the pool. Every deformed vertex stays finite and within ten radii of the rest bounds.
    // Returns how far any deformed vertex moved from where its entry was first drawn.
    double play_through(const prep::PreparedScene &s, platform::ThreadPool *pool)
    {
        frame::Runtime runtime(s, pool);
        frame::FrameDesc out;
        const prep::WorldBounds rest = frame::world_bounds(s, scene::Axis::PosY);
        const double reach = (10.0 * rest.radius) + 1.0;
        std::vector<uint32_t> selections(s.metadata.animations.size() + 1, frame::ALL_ANIMATIONS);
        for (size_t a = 0; a < s.metadata.animations.size(); ++a)
        {
            selections[a] = static_cast<uint32_t>(a);
        }
        std::vector<std::vector<vec3>> first; // per deformed entry, its first streams
        double farthest = 0.0;
        for (const uint32_t selection : selections)
        {
            const frame::PlaybackRange range = frame::playback_range(s.metadata, selection);
            const double duration = range.end - range.start;
            for (int step = -12; step < 36; ++step)
            {
                const dvec3 eye = rest.center + dvec3{ 0.0, 0.0, 3.0 * rest.radius };
                runtime.update(playing(eye, selection, range.start + (duration * step / 12.0)), out);
                for (const frame::Draw &draw : out.draws)
                {
                    if (draw.deformed == scene::NONE)
                    {
                        continue;
                    }
                    const frame::Deformed &streams = out.deformed[draw.deformed];
                    for (const vec3 &n : streams.normals)
                    {
                        ASSERT_TRUE(std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z));
                    }
                    const frame::InstanceTransform &t = out.instances[draw.first_instance];
                    const auto row = [&](size_t r, const vec3 &p)
                    {
                        const vec4 &m = t.rows[r];
                        return static_cast<double>((m.x * p.x) + (m.y * p.y) + (m.z * p.z) + m.w);
                    };
                    for (const vec3 &p : streams.positions)
                    {
                        const dvec3 world = out.view.eye + dvec3{ row(0, p), row(1, p), row(2, p) };
                        ASSERT_TRUE(std::isfinite(world.x) && std::isfinite(world.y) && std::isfinite(world.z));
                        ASSERT_TRUE(length(world - rest.center) < reach);
                    }
                    first.resize(out.deformed.size());
                    std::vector<vec3> &start = first[draw.deformed];
                    if (start.empty())
                    {
                        start = streams.positions;
                    }
                    for (size_t v = 0; v < start.size(); ++v)
                    {
                        const vec3 d = streams.positions[v] - start[v];
                        farthest = std::max(farthest, static_cast<double>(std::sqrt(dot(d, d))));
                    }
                }
            }
        }
        return farthest;
    }

    // A triangle skinned by two joints that are roots of their own: joint 0 at (64, 32, -16),
    // turned 90 degrees about +Z and scaled by 2, and joint 1 at (-8, 4, 0). Vertex 0 follows
    // joint 0, vertex 1 joint 1, and vertex 2 half of each. The inverse binds are identity, so
    // the joints carry the triangle far from its stored place. Every skinned coordinate is a
    // multiple of 1/8, which float streams hold exactly around anchors up to 2^20 away.
    prep::PreparedScene skinned_triangle(const scene::Trs &node_local)
    {
        prep::PreparedScene s = scene_with_meshes(1);
        s.meshes[0].origin = { 0.5, 0.25, 0.0 };
        scene::JointSet set;
        set.joints = { { 0, 0, 0, 0 }, { 1, 0, 0, 0 }, { 0, 1, 0, 0 } };
        set.weights = { { 1.0f, 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f, 0.0f }, { 0.5f, 0.5f, 0.0f, 0.0f } };
        s.meshes[0].primitives[0].joints = { set };

        scene::Node skinned = mesh_node(0);
        skinned.local.trs = node_local;
        skinned.skin = 0;
        add_node(s, skinned);
        scene::Node turned;
        turned.local.trs = { { 64.0, 32.0, -16.0 }, axis_angle({ 0.0, 0.0, 1.0 }, PI / 2.0), { 2.0, 2.0, 2.0 } };
        const uint32_t a = add_node(s, turned);
        const uint32_t b = add_node(s, mesh_node(scene::NONE, { -8.0, 4.0, 0.0 }));
        scene::Skin skin;
        skin.joints = { a, b };
        s.metadata.skins.push_back(skin);
        return s;
    }

    // Where scene.h's skinning formula puts skinned_triangle's vertices.
    std::vector<dvec3> skinned_triangle_vertices(const prep::PreparedScene &s)
    {
        const auto joint = [&](size_t j)
        {
            const scene::Trs &trs = s.metadata.nodes[s.metadata.skins[0].joints[j]].local.trs;
            return from_trs(trs.translation, trs.rotation, trs.scale);
        };
        const std::vector<vec3> &stored = s.meshes[0].primitives[0].positions;
        const auto at = [&](size_t v)
        {
            const vec3 &p = stored[v];
            return dvec3{ static_cast<double>(p.x), static_cast<double>(p.y), static_cast<double>(p.z) } +
                   s.meshes[0].origin;
        };
        return { transform_point(joint(0), at(0)), transform_point(joint(1), at(1)),
                 (transform_point(joint(0), at(2)) + transform_point(joint(1), at(2))) * 0.5 };
    }

    // `bounds` contain every vertex and are their box to within `eps`.
    void assert_box_of(const prep::WorldBounds &bounds, const std::vector<dvec3> &vertices, double eps)
    {
        dbox box;
        for (const dvec3 &v : vertices)
        {
            ASSERT_TRUE(v.x >= bounds.min.x - 1e-12 && v.y >= bounds.min.y - 1e-12 && v.z >= bounds.min.z - 1e-12);
            ASSERT_TRUE(v.x <= bounds.max.x + 1e-12 && v.y <= bounds.max.y + 1e-12 && v.z <= bounds.max.z + 1e-12);
            box.extend(v);
        }
        ASSERT_NEAR(bounds.min.x, box.min.x, eps);
        ASSERT_NEAR(bounds.min.y, box.min.y, eps);
        ASSERT_NEAR(bounds.min.z, box.min.z, eps);
        ASSERT_NEAR(bounds.max.x, box.max.x, eps);
        ASSERT_NEAR(bounds.max.y, box.max.y, eps);
        ASSERT_NEAR(bounds.max.z, box.max.z, eps);
    }

    void assert_same_bounds(const prep::WorldBounds &a, const prep::WorldBounds &b)
    {
        ASSERT_TRUE(a.min.x == b.min.x && a.min.y == b.min.y && a.min.z == b.min.z);
        ASSERT_TRUE(a.max.x == b.max.x && a.max.y == b.max.y && a.max.z == b.max.z);
        ASSERT_TRUE(a.center.x == b.center.x && a.center.y == b.center.y && a.center.z == b.center.z);
        ASSERT_EQ(a.radius, b.radius);
    }
} // namespace

// Which primitives keep their position, normal and tangent streams after an upload: those
// any node may draw morphed or skinned.
TEST(frame, deformable_primitives_have_targets_or_joint_sets)
{
    prep::PreparedPrimitive p;
    ASSERT_FALSE(frame::deformable(p));
    p.targets.emplace_back();
    ASSERT_TRUE(frame::deformable(p));
    p.targets.clear();
    p.joints.emplace_back();
    ASSERT_TRUE(frame::deformable(p));
}

// Three levels: TRS, a matrix with scale, TRS. The leaf's origin lands at
// Ry(90) * (2 * (0, 0, 3) + (0, 1, 0)) + (1, 0, 0) = (7, 1, 0).
TEST(frame, world_transforms_compose_trs_and_matrix_nodes)
{
    prep::PreparedScene s = scene_with_meshes(1);
    scene::Node top;
    top.local.trs.translation = { 1.0, 0.0, 0.0 };
    top.local.trs.rotation = axis_angle({ 0.0, 1.0, 0.0 }, PI / 2.0);
    const uint32_t a = add_node(s, top);
    scene::Node middle;
    dmat4 m;
    m.m[0] = 2.0;
    m.m[5] = 2.0;
    m.m[10] = 2.0;
    m.m[13] = 1.0;
    middle.local.matrix = m;
    const uint32_t b = add_node(s, middle, a);
    add_node(s, mesh_node(0, { 0.0, 0.0, 3.0 }), b);

    const frame::FrameDesc desc = frame_of(s, input_at({ 0.0, 0.0, 0.0 }));
    ASSERT_EQ(desc.instances.size(), size_t{ 1 });
    assert_vec3_near(instance_translation(desc, 0), { 7.0f, 1.0f, 0.0f }, 1e-5f);
    const frame::InstanceTransform &t = desc.instances[0];
    // Ry(90) * 2: +X goes to -Z and +Z to +X.
    assert_vec3_near(t.rows[0].xyz(), { 0.0f, 0.0f, 2.0f }, 1e-6f);
    assert_vec3_near(t.rows[1].xyz(), { 0.0f, 2.0f, 0.0f }, 1e-6f);
    assert_vec3_near(t.rows[2].xyz(), { -2.0f, 0.0f, 0.0f }, 1e-6f);
    ASSERT_EQ(desc.instance_nodes[0], uint32_t{ 2 });
}

TEST(frame, up_axis_rotates_the_file_up_to_y)
{
    prep::PreparedScene s = scene_with_meshes(2);
    add_node(s, mesh_node(0, { 0.0, 0.0, 5.0 }));
    add_node(s, mesh_node(1, { -5.0, 0.0, 0.0 }));

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = input_at({ 0.0, 0.0, 0.0 });
    input.up = scene::Axis::PosZ;
    runtime.update(input, out);
    ASSERT_EQ(out.instances.size(), size_t{ 2 });
    assert_vec3_near(instance_translation(out, 0), { 0.0f, 5.0f, 0.0f }, 0.0f);
    ASSERT_TRUE(out.dirty.up_axis && out.dirty.transforms);

    runtime.update(input, out);
    ASSERT_FALSE(out.dirty.up_axis || out.dirty.transforms);

    input.up = scene::Axis::NegX;
    runtime.update(input, out);
    ASSERT_TRUE(out.dirty.up_axis && out.dirty.transforms);
    assert_vec3_near(instance_translation(out, 1), { 0.0f, 5.0f, 0.0f }, 0.0f);
    // +Z is still a horizontal axis after the -X rotation, so the first node stays level.
    ASSERT_NEAR(instance_translation(out, 0).y, 0.0f, 0.0f);
}

// 1e7 + 0.125 has no float representation; in float the node and the eye would coincide.
TEST(frame, instances_are_camera_relative_at_large_coordinates)
{
    prep::PreparedScene s = scene_with_meshes(1);
    add_node(s, mesh_node(0, { 1e7 + 0.125, -2e7, 1e7 }));
    const frame::FrameDesc desc = frame_of(s, input_at({ 1e7, -2e7, 1e7 + 1.0 }));
    ASSERT_EQ(desc.instances.size(), size_t{ 1 });
    const vec3 t = instance_translation(desc, 0);
    ASSERT_EQ(t.x, 0.125f);
    ASSERT_EQ(t.y, 0.0f);
    ASSERT_EQ(t.z, -1.0f);
    ASSERT_EQ(desc.view.eye.z, 1e7 + 1.0);
}

TEST(frame, a_mirrored_instance_gets_its_own_draw)
{
    prep::PreparedScene s = scene_with_meshes(1);
    scene::Node node = mesh_node(0);
    node.instances.resize(3);
    node.instances[1].scale = { -1.0, 1.0, 1.0 };
    node.instances[2].translation = { 2.0, 0.0, 0.0 };
    add_node(s, node);

    const frame::FrameDesc desc = frame_of(s, input_at({ 0.0, 0.0, 10.0 }));
    assert_draws_cover_instances(desc);
    ASSERT_EQ(desc.draws.size(), size_t{ 2 });
    ASSERT_FALSE(desc.draws[0].flip_winding);
    ASSERT_EQ(desc.draws[0].instance_count, uint32_t{ 2 });
    ASSERT_TRUE(desc.draws[1].flip_winding);
    ASSERT_EQ(desc.draws[1].instance_count, uint32_t{ 1 });
    ASSERT_NEAR(desc.instances[1].rows[0].w, 2.0f, 0.0f);
    ASSERT_NEAR(desc.instances[2].rows[0].x, -1.0f, 0.0f);
    for (const uint32_t n : desc.instance_nodes)
    {
        ASSERT_EQ(n, uint32_t{ 0 });
    }
}

TEST(frame, nodes_sharing_a_mesh_merge_into_one_draw)
{
    prep::PreparedScene s = scene_with_meshes(2);
    add_node(s, mesh_node(0, { 1.0, 0.0, 0.0 }));
    add_node(s, mesh_node(1));
    add_node(s, mesh_node(0, { 2.0, 0.0, 0.0 }));
    scene::Node mirrored = mesh_node(0, { 3.0, 0.0, 0.0 });
    mirrored.local.trs.scale = { 1.0, 1.0, -1.0 };
    add_node(s, mirrored);

    const frame::FrameDesc desc = frame_of(s, input_at({ 0.0, 0.0, 10.0 }));
    assert_draws_cover_instances(desc);
    ASSERT_EQ(desc.draws.size(), size_t{ 3 });
    ASSERT_EQ(desc.draws[0].mesh, uint32_t{ 0 });
    ASSERT_EQ(desc.draws[0].instance_count, uint32_t{ 2 });
    ASSERT_EQ(desc.instance_nodes[0], uint32_t{ 0 });
    ASSERT_EQ(desc.instance_nodes[1], uint32_t{ 2 });
    ASSERT_TRUE(desc.draws[1].mesh == 0 && desc.draws[1].flip_winding);
    ASSERT_EQ(desc.instance_nodes[2], uint32_t{ 3 });
    ASSERT_EQ(desc.draws[2].mesh, uint32_t{ 1 });
    ASSERT_EQ(desc.instance_nodes[3], uint32_t{ 1 });
}

TEST(frame, a_hidden_node_hides_its_subtree)
{
    prep::PreparedScene s = scene_with_meshes(1);
    scene::Node hidden = mesh_node(0);
    hidden.visible = false;
    const uint32_t root = add_node(s, hidden);
    add_node(s, mesh_node(0), root);
    const uint32_t shown = add_node(s, mesh_node(0));
    scene::Node hidden_leaf = mesh_node(0);
    hidden_leaf.visible = false;
    add_node(s, hidden_leaf, shown);

    const frame::FrameDesc desc = frame_of(s, input_at({ 0.0, 0.0, 10.0 }));
    ASSERT_EQ(desc.instance_nodes.size(), size_t{ 1 });
    ASSERT_EQ(desc.instance_nodes[0], shown);
}

// The owner is level 0; its child belongs to it and goes when another level is chosen. The
// level without a parent takes the owner's place under the owner's parent, so the owner's own
// translation does not move it.
TEST(frame, lod_by_distance_with_the_owner_as_level_zero)
{
    prep::PreparedScene s = scene_with_meshes(4);
    const uint32_t parent = add_node(s, mesh_node(scene::NONE, { 3.0, 0.0, 0.0 }));
    const uint32_t owner = add_node(s, mesh_node(0, { 0.0, 5.0, 0.0 }), parent);
    add_node(s, mesh_node(3), owner);
    const auto level1 = static_cast<uint32_t>(s.metadata.nodes.size());
    s.metadata.nodes.push_back(mesh_node(1, { 0.0, 0.0, 1.0 }));
    const auto level2 = static_cast<uint32_t>(s.metadata.nodes.size());
    s.metadata.nodes.push_back(mesh_node(2));
    scene::LodGroup lod;
    lod.levels = { owner, level1, level2 };
    lod.thresholds = { 10.0, 20.0 };
    lod.cull = 30.0;
    lod.metric = scene::LodMetric::Distance;
    s.metadata.nodes[owner].lod = lod;

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    // Distances are measured to the owner's world origin, (3, 5, 0).
    const auto at = [&](double distance)
    {
        runtime.update(input_at({ 3.0, 5.0, distance }), out);
        return drawn_meshes(out);
    };
    ASSERT_TRUE(at(5.0) == std::vector<uint32_t>({ 0, 3 }));
    ASSERT_TRUE(at(15.0) == std::vector<uint32_t>{ 1 });
    ASSERT_TRUE(out.dirty.geometry);
    assert_vec3_near(instance_translation(out, 0), { 0.0f, -5.0f, -14.0f }, 1e-6f);
    ASSERT_EQ(out.instance_nodes[0], level1);
    ASSERT_TRUE(at(16.0) == std::vector<uint32_t>{ 1 });
    ASSERT_FALSE(out.dirty.geometry);
    ASSERT_TRUE(at(25.0) == std::vector<uint32_t>{ 2 });
    ASSERT_TRUE(at(35.0).empty());
}

// With a 90 degree field of view on a square viewport, the triangle's sphere (radius sqrt(2))
// covers pi * 2 / (d^2 - 2) / 4 of it: 0.1 at d = 4.21.
TEST(frame, lod_by_screen_coverage)
{
    prep::PreparedScene s = scene_with_meshes(2);
    const uint32_t owner = add_node(s, mesh_node(0));
    const auto level1 = static_cast<uint32_t>(s.metadata.nodes.size());
    s.metadata.nodes.push_back(mesh_node(1));
    scene::LodGroup lod;
    lod.levels = { owner, level1 };
    lod.thresholds = { 0.1 };
    s.metadata.nodes[owner].lod = lod;

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = input_at({ 0.0, 0.0, 4.0 });
    runtime.update(input, out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 0 });
    input.camera.position.z = 4.5;
    runtime.update(input, out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 1 });
    // Looking away leaves the coverage as it was.
    input.camera.orientation = axis_angle({ 0.0, 1.0, 0.0 }, PI);
    runtime.update(input, out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 1 });

    // Orthographic: pi * 2 / (4 * ymag^2), 0.1 at ymag = 3.96.
    input.camera.projection = scene::Projection::Orthographic;
    input.camera.ymag = 3.5;
    runtime.update(input, out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 0 });
    input.camera.ymag = 4.5;
    runtime.update(input, out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 1 });

    // Past the cull coverage nothing of the group draws.
    lod.cull = 0.05;
    s.metadata.nodes[owner].lod = lod;
    frame::Runtime culled(s);
    input.camera.ymag = 6.0;
    culled.update(input, out);
    ASSERT_TRUE(out.draws.empty());
}

// A part of level 0 that draws nothing has no box, so wherever it is, the group's sphere stays
// the triangle's.
TEST(frame, lod_coverage_ignores_what_draws_nothing)
{
    prep::PreparedScene s = scene_with_meshes(3);
    s.meshes[2].primitives[0].bounds = {};
    const uint32_t owner = add_node(s, mesh_node(0));
    add_node(s, mesh_node(2, { 1e6, 0.0, 0.0 }), owner);
    const auto level1 = static_cast<uint32_t>(s.metadata.nodes.size());
    s.metadata.nodes.push_back(mesh_node(1));
    scene::LodGroup lod;
    lod.levels = { owner, level1 };
    lod.thresholds = { 0.1 };
    s.metadata.nodes[owner].lod = lod;

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input_at({ 0.0, 0.0, 4.5 }), out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 1 });
}

TEST(frame, a_variant_remaps_a_primitives_material)
{
    prep::PreparedScene s = scene_with_meshes(1);
    s.materials.resize(3);
    s.meshes[0].primitives[0].material = 1;
    s.meshes[0].primitives[0].variant_materials = { scene::NONE, 2 };
    add_node(s, mesh_node(0));

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    runtime.update(input, out);
    ASSERT_EQ(out.draws[0].material, uint32_t{ 1 });
    ASSERT_TRUE(out.dirty.caster_materials);

    input.variant = 0;
    runtime.update(input, out);
    ASSERT_EQ(out.draws[0].material, uint32_t{ 1 });
    ASSERT_TRUE(out.dirty.caster_materials);

    input.variant = 1;
    runtime.update(input, out);
    ASSERT_EQ(out.draws[0].material, uint32_t{ 2 });
    ASSERT_TRUE(out.dirty.caster_materials);

    runtime.update(input, out);
    ASSERT_FALSE(out.dirty.caster_materials);
}

TEST(frame, draws_are_ordered_by_class_then_mesh_and_primitive)
{
    prep::PreparedScene s = scene_with_meshes(0);
    s.materials.push_back(material(prep::AlphaClass::Mask, false));   // 1
    s.materials.push_back(material(prep::AlphaClass::Blend, false));  // 2
    s.materials.push_back(material(prep::AlphaClass::Opaque, false)); // 3
    prep::PreparedMesh mixed;
    mixed.primitives = { triangle(2), triangle(0, scene::Topology::Lines), triangle(3),
                         triangle(0, scene::Topology::Points), triangle(1) };
    s.meshes.push_back(mixed);
    prep::PreparedMesh plain;
    plain.primitives = { triangle(0) };
    s.meshes.push_back(plain);
    add_node(s, mesh_node(1));
    add_node(s, mesh_node(0));

    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    input.look.point_size = 4.0f;
    input.look.line_width = 2.0f;
    frame::FrameDesc desc = frame_of(s, input);
    ASSERT_EQ(desc.draws.size(), size_t{ 6 });
    using frame::DrawClass;
    const std::vector<std::pair<DrawClass, uint32_t>> expected = {
        { DrawClass::Opaque, 2 }, { DrawClass::Opaque, 0 }, { DrawClass::Mask, 4 },
        { DrawClass::Blend, 0 },  { DrawClass::Points, 3 }, { DrawClass::Lines, 1 },
    };
    const std::vector<uint32_t> meshes = { 0, 1, 0, 0, 0, 0 };
    for (size_t i = 0; i < expected.size(); ++i)
    {
        ASSERT_TRUE(desc.draws[i].draw_class == expected[i].first);
        ASSERT_EQ(desc.draws[i].primitive, expected[i].second);
        ASSERT_EQ(desc.draws[i].mesh, meshes[i]);
    }
    // Single-sided triangles cull; the default material is double-sided, points and lines never.
    const std::vector<bool> culled = { true, false, true, true, false, false };
    for (size_t i = 0; i < culled.size(); ++i)
    {
        ASSERT_EQ(desc.draws[i].cull_back, culled[i]);
    }
    ASSERT_EQ(desc.draws[4].size, 4.0f);
    ASSERT_EQ(desc.draws[5].size, 2.0f);

    for (const frame::BackFaces mode : { frame::BackFaces::Shown, frame::BackFaces::Highlighted })
    {
        input.look.back_faces = mode;
        desc = frame_of(s, input);
        ASSERT_TRUE(std::ranges::none_of(desc.draws, [](const frame::Draw &d) { return d.cull_back; }));
    }
}

// A volume's back faces are the far side of its medium, so every look and view culls them.
TEST(frame, volume_back_faces_cull_in_every_look)
{
    prep::PreparedScene s = scene_with_meshes(0);
    prep::Material glass = material(prep::AlphaClass::Blend, false);
    glass.blend_mode = prep::BlendMode::Transmission;
    glass.layer_mask =
        (1u << static_cast<uint32_t>(prep::Layer::Transmission)) | (1u << static_cast<uint32_t>(prep::Layer::Volume));
    s.materials.push_back(glass);
    prep::PreparedMesh mesh;
    mesh.primitives = { triangle(1) };
    s.meshes.push_back(mesh);
    add_node(s, mesh_node(0));

    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    for (const frame::BackFaces mode :
         { frame::BackFaces::Culled, frame::BackFaces::Shown, frame::BackFaces::Highlighted })
    {
        input.look.back_faces = mode;
        for (const frame::Inspect inspect : { frame::Inspect::None, frame::Inspect::Normals })
        {
            input.look.inspect = inspect;
            const frame::FrameDesc desc = frame_of(s, input);
            ASSERT_EQ(desc.draws.size(), size_t{ 1 });
            ASSERT_TRUE(desc.draws[0].cull_back);
        }
    }
}

// Whatever double_sided says: exporters set it on closed meshes too.
TEST(frame, closed_meshes_that_light_passes_cast_from_their_far_faces)
{
    using frame::CasterFaces;
    using prep::Closure;
    prep::PreparedScene s = scene_with_meshes(0);
    for (const auto &[alpha, double_sided] :
         { std::pair{ prep::AlphaClass::Opaque, false }, std::pair{ prep::AlphaClass::Opaque, true },
           std::pair{ prep::AlphaClass::Mask, false }, std::pair{ prep::AlphaClass::Blend, false } })
    {
        prep::Material m = material(alpha, double_sided);
        m.layer_mask = 1u << static_cast<uint32_t>(prep::Layer::DiffuseTransmission);
        s.materials.push_back(m);
    }
    s.materials.push_back(material(prep::AlphaClass::Opaque, false)); // 5
    prep::PreparedMesh mesh;
    mesh.primitives = { triangle(1) };
    s.meshes.push_back(mesh);
    add_node(s, mesh_node(0));

    struct Case
    {
        uint32_t material;
        Closure closure;
        CasterFaces want;
    };
    for (const Case &c :
         { Case{ 1, Closure::Closed, CasterFaces::Backs }, Case{ 1, Closure::InsideOut, CasterFaces::Fronts },
           Case{ 1, Closure::Open, CasterFaces::Both }, Case{ 2, Closure::Closed, CasterFaces::Backs },
           Case{ 3, Closure::Closed, CasterFaces::Backs }, Case{ 4, Closure::Closed, CasterFaces::Both },
           Case{ 5, Closure::Closed, CasterFaces::Both } })
    {
        prep::PreparedPrimitive &p = s.meshes[0].primitives[0];
        p.closure = c.closure;
        p.material = c.material;
        for (const frame::BackFaces mode : { frame::BackFaces::Culled, frame::BackFaces::Shown })
        {
            frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
            input.look.back_faces = mode;
            ASSERT_TRUE(frame_of(s, input).draws.at(0).casters == c.want);
        }
    }

    // The material in use decides.
    prep::PreparedPrimitive &p = s.meshes[0].primitives[0];
    p.closure = Closure::Closed;
    p.material = 5;
    p.variant_materials = { 1 };
    frame::Runtime runtime(s);
    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    frame::FrameDesc out;
    runtime.update(input, out);
    ASSERT_TRUE(out.draws.at(0).casters == CasterFaces::Both);
    input.variant = 0;
    runtime.update(input, out);
    ASSERT_TRUE(out.draws.at(0).casters == CasterFaces::Backs);
}

// An inspection view draws blend materials in the visibility raster, and turning views on or off
// changes the shadow casters; moving between two views does not.
TEST(frame, inspection_views_draw_blend_materials_as_opaque)
{
    prep::PreparedScene s = scene_with_meshes(0);
    s.materials.push_back(material(prep::AlphaClass::Blend, false));
    prep::PreparedMesh mesh;
    mesh.primitives = { triangle(1) };
    s.meshes.push_back(mesh);
    add_node(s, mesh_node(0));

    frame::Runtime runtime(s);
    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    frame::FrameDesc out;
    runtime.update(input, out);
    ASSERT_TRUE(out.draws.at(0).draw_class == frame::DrawClass::Blend);
    runtime.update(input, out);
    ASSERT_FALSE(out.dirty.caster_materials);

    input.look.inspect = frame::Inspect::Normals;
    runtime.update(input, out);
    ASSERT_TRUE(out.draws.at(0).draw_class == frame::DrawClass::Opaque);
    ASSERT_TRUE(out.dirty.caster_materials);
    input.look.inspect = frame::Inspect::UvChecker;
    runtime.update(input, out);
    ASSERT_TRUE(out.draws.at(0).draw_class == frame::DrawClass::Opaque);
    ASSERT_FALSE(out.dirty.caster_materials);

    input.look.inspect = frame::Inspect::None;
    runtime.update(input, out);
    ASSERT_TRUE(out.draws.at(0).draw_class == frame::DrawClass::Blend);
    ASSERT_TRUE(out.dirty.caster_materials);
}

// Prep makes masked glass blend class, but in an inspection view it is the cutout it was.
TEST(frame, inspection_views_keep_masked_glass_cut_out)
{
    prep::PreparedScene s = scene_with_meshes(0);
    prep::Material glass = material(prep::AlphaClass::Blend, false);
    glass.blend_mode = prep::BlendMode::Transmission;
    glass.coverage = prep::AlphaClass::Mask;
    glass.layer_mask = 1u << static_cast<uint32_t>(prep::Layer::Transmission);
    s.materials.push_back(glass);
    glass.coverage = prep::AlphaClass::Blend;
    s.materials.push_back(glass);
    prep::PreparedMesh mesh;
    mesh.primitives = { triangle(1), triangle(2) };
    s.meshes.push_back(mesh);
    add_node(s, mesh_node(0));

    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    input.look.inspect = frame::Inspect::Normals;
    const frame::FrameDesc desc = frame_of(s, input);
    ASSERT_EQ(desc.draws.size(), size_t{ 2 });
    for (const frame::Draw &draw : desc.draws)
    {
        const frame::DrawClass expected = draw.material == 1 ? frame::DrawClass::Mask : frame::DrawClass::Opaque;
        ASSERT_TRUE(draw.draw_class == expected);
    }
}

// The camera node sits at (5, 0, 0) turned to look down -X, with a scale that must not change
// the view. The viewport is 3:1 against the camera's 2:1.
TEST(frame, a_scene_camera_follows_its_node)
{
    prep::PreparedScene s = scene_with_meshes(0);
    scene::Camera camera;
    camera.yfov = 0.5;
    camera.aspect_ratio = 2.0;
    camera.znear = 0.1;
    camera.zfar = 100.0;
    s.metadata.cameras.push_back(camera);
    scene::Node node;
    node.camera = 0;
    node.local.trs.translation = { 5.0, 0.0, 0.0 };
    node.local.trs.rotation = axis_angle({ 0.0, 1.0, 0.0 }, PI / 2.0);
    node.local.trs.scale = { 3.0, 3.0, 3.0 };
    add_node(s, node);

    frame::FrameInput input = input_at({ 0.0, 0.0, 0.0 });
    input.scene_camera = 0;
    input.output_width = 300;
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input, out);
    ASSERT_NEAR(out.view.eye.x, 5.0, 1e-12);
    const vec4 ahead = (out.view.view * vec4{ -1.0f, 0.0f, 0.0f, 0.0f });
    assert_vec3_near(ahead.xyz(), { 0.0f, 0.0f, -1.0f }, 1e-6f);
    const float f = 1.0f / std::tan(0.25f);
    ASSERT_NEAR(out.view.projection.m[1][1], f, 1e-5f);
    ASSERT_NEAR(out.view.projection.m[0][0], f / 3.0f, 1e-5f);
    ASSERT_NEAR(out.view.projection.m[2][2], 0.1f / 99.9f, 1e-7f);
    ASSERT_NEAR(out.view.znear, 0.1f, 0.0f);

    s.metadata.cameras[0].zfar = std::numeric_limits<double>::infinity();
    input.up = scene::Axis::NegX;
    runtime.update(input, out);
    ASSERT_EQ(out.view.projection.m[2][2], 0.0f);
    // Under -X up the node's position (5, 0, 0) points down.
    ASSERT_NEAR(out.view.eye.y, -5.0, 1e-12);
}

TEST(frame, free_camera_view_and_projection_put_up_at_positive_y)
{
    prep::PreparedScene s = scene_with_meshes(0);
    frame::FrameInput input = input_at({ 0.0, 0.0, 5.0 });
    input.supersample = 2;
    frame::FrameDesc desc = frame_of(s, input);
    ASSERT_EQ(desc.view.render_width, uint32_t{ 200 });
    ASSERT_EQ(desc.view.output_height, uint32_t{ 100 });
    ASSERT_EQ(desc.view.supersample, uint32_t{ 2 });
    ASSERT_TRUE(desc.view.projection_kind == scene::Projection::Perspective);
    assert_identity(desc.view.view * desc.view.inverse_view, 1e-6f);
    assert_identity(desc.view.projection * desc.view.inverse_projection, 1e-5f);

    // A point above the origin, camera-relative as instances are.
    const vec4 clip = desc.view.projection * (desc.view.view * vec4{ 0.0f, 1.0f, -5.0f, 1.0f });
    const vec3 ndc = perspective_divide(clip);
    ASSERT_TRUE(ndc.y > 0.0f);
    ASSERT_NEAR(ndc.y, 0.2f, 1e-6f);
    ASSERT_TRUE(ndc.z > 0.0f && ndc.z < 1.0f);

    // Turned 90 degrees left (yaw about +Y), the camera looks down -X.
    input.camera.orientation = axis_angle({ 0.0, 1.0, 0.0 }, PI / 2.0);
    desc = frame_of(s, input);
    assert_vec3_near((desc.view.view * vec4{ -1.0f, 0.0f, 0.0f, 0.0f }).xyz(), { 0.0f, 0.0f, -1.0f }, 1e-6f);
    assert_identity(desc.view.view * desc.view.inverse_view, 1e-6f);
}

TEST(frame, lights_come_from_nodes_then_the_headlight)
{
    prep::PreparedScene s = scene_with_meshes(0);
    s.metadata.source.format = "glTF";
    scene::Light sun;
    sun.type = scene::LightType::Directional;
    sun.color = { 1.0f, 0.5f, 0.25f };
    sun.intensity = 4.0f;
    sun.unit = scene::LightUnit::Photometric;
    scene::Light lamp;
    lamp.type = scene::LightType::Point;
    lamp.range = 7.0f;
    lamp.attenuation = vec3{ 1.0f, 0.5f, 0.25f };
    scene::Light spot;
    spot.type = scene::LightType::Spot;
    spot.inner_cone = 0.25f;
    spot.outer_cone = 0.5f;
    scene::Light panel;
    panel.type = scene::LightType::Area;
    s.metadata.lights = { sun, lamp, spot, panel };

    scene::Node sun_node;
    sun_node.light = 0;
    sun_node.local.trs.rotation = axis_angle({ 1.0, 0.0, 0.0 }, -PI / 2.0);
    add_node(s, sun_node);
    scene::Node lamp_node;
    lamp_node.light = 1;
    lamp_node.local.trs.translation = { 2.0, 3.0, 4.0 };
    add_node(s, lamp_node);
    scene::Node spot_node;
    spot_node.light = 2;
    add_node(s, spot_node);
    scene::Node panel_node;
    panel_node.light = 3;
    add_node(s, panel_node);

    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    input.headlight = true;
    input.camera.orientation = axis_angle({ 0.0, 1.0, 0.0 }, PI / 2.0);
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input, out);
    ASSERT_EQ(out.lights.size(), size_t{ 5 });

    const frame::Light &l0 = out.lights[0];
    ASSERT_TRUE(l0.type == frame::LightType::Directional);
    assert_vec3_near(l0.direction, { 0.0f, -1.0f, 0.0f }, 1e-6f);
    assert_vec3_near(l0.radiance, { 4.0f, 2.0f, 1.0f }, 0.0f);

    const frame::Light &l1 = out.lights[1];
    ASSERT_TRUE(l1.type == frame::LightType::Point);
    assert_vec3_near(l1.position, { 2.0f, 3.0f, -6.0f }, 0.0f);
    ASSERT_EQ(l1.range, 7.0f);
    ASSERT_TRUE(l1.has_attenuation);
    assert_vec3_near(l1.attenuation, { 1.0f, 0.5f, 0.25f }, 0.0f);

    const frame::Light &l2 = out.lights[2];
    ASSERT_TRUE(l2.type == frame::LightType::Spot);
    ASSERT_EQ(l2.inner_cone, 0.25f);
    ASSERT_EQ(l2.outer_cone, 0.5f);
    ASSERT_TRUE(std::isinf(l2.range));

    const frame::Light &l3 = out.lights[3];
    ASSERT_TRUE(l3.type == frame::LightType::Spot);
    ASSERT_EQ(l3.inner_cone, 0.0f);
    ASSERT_NEAR(l3.outer_cone, std::numbers::pi_v<float> / 2.0f, 0.0f);
    ASSERT_EQ(runtime.notes().size(), size_t{ 1 });

    const frame::Light &head = out.lights[4];
    ASSERT_TRUE(head.type == frame::LightType::Directional);
    assert_vec3_near(head.direction, { -1.0f, 0.0f, 0.0f }, 1e-6f);
    assert_vec3_near(head.radiance, { 1.0f, 1.0f, 1.0f }, 0.0f);
    ASSERT_EQ(head.shadow_map, scene::NONE);

    input.scene_lights = false;
    runtime.update(input, out);
    ASSERT_EQ(out.lights.size(), size_t{ 1 });
    ASSERT_TRUE(out.dirty.lights);
}

// Blender exports a 1 W point light as 683 / 4 pi cd to glTF and as 1 W to FBX, here in a file in
// centimetres, so watts take that factor and quadratic falloff 100^2. Relative intensities and
// stated attenuation terms keep the file's scale.
TEST(frame, light_units_convert_to_photometric_metres)
{
    prep::PreparedScene s = scene_with_meshes(0);
    s.metadata.source.meters_per_unit = 0.01;
    const auto light_of = [](scene::LightType type, scene::LightUnit unit, scene::LightDecay decay)
    {
        scene::Light light;
        light.type = type;
        light.unit = unit;
        light.decay = decay;
        light.intensity = 2.0f;
        return light;
    };
    using enum scene::LightType;
    using enum scene::LightDecay;
    scene::Light attenuated = light_of(Point, scene::LightUnit::Watts, Quadratic);
    attenuated.attenuation = vec3{ 1.0f, 0.0f, 1.0f };
    s.metadata.lights = {
        light_of(Point, scene::LightUnit::Watts, Quadratic),
        light_of(Spot, scene::LightUnit::Watts, Quadratic),
        light_of(Area, scene::LightUnit::Watts, Quadratic),
        light_of(Directional, scene::LightUnit::Watts, Quadratic),
        light_of(Ambient, scene::LightUnit::Watts, Quadratic),
        light_of(Point, scene::LightUnit::Watts, Cubic),
        light_of(Point, scene::LightUnit::Watts, Linear),
        light_of(Point, scene::LightUnit::Watts, None),
        attenuated,
        light_of(Point, scene::LightUnit::Photometric, Quadratic),
        light_of(Point, scene::LightUnit::Relative, Quadratic),
        light_of(Directional, scene::LightUnit::Relative, Quadratic),
    };
    for (uint32_t i = 0; i < s.metadata.lights.size(); ++i)
    {
        scene::Node node;
        node.light = i;
        add_node(s, node);
    }

    const double point = 683.0 / (4.0 * PI);
    const std::array<double, 12> expected = {
        2.0 * point * 1e4,
        2.0 * point * 1e4,
        2.0 * (683.0 / PI) * 1e4,
        2.0 * 683.0,
        2.0 * 683.0,
        2.0 * point * 1e6,
        2.0 * point * 1e2,
        2.0 * point,
        2.0 * point,
        2.0 * 1e4,
        2.0,
        2.0,
    };
    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input, out);
    ASSERT_EQ(out.lights.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
    {
        ASSERT_NEAR(out.lights[i].radiance.x, expected[i], expected[i] * 1e-6);
    }

    // A file without a stated unit keeps its distances.
    s.metadata.source.meters_per_unit = 0.0;
    frame::Runtime unitless(s);
    unitless.update(input, out);
    ASSERT_NEAR(out.lights[0].radiance.x, 2.0 * point, 2.0 * point * 1e-6);

    // Cubic falloff in a file of 1e-30 m units scales by 1e90, past float.
    s.metadata.source.meters_per_unit = 1e-30;
    s.metadata.lights[5].color = vec3{ 1.0f, 0.0f, 1.0f };
    frame::Runtime tiny(s);
    tiny.update(input, out);
    ASSERT_EQ(out.lights[5].radiance.x, std::numeric_limits<float>::max());
    ASSERT_EQ(out.lights[5].radiance.y, 0.0f);
}

TEST(frame, dirty_flags_follow_the_inputs)
{
    prep::PreparedScene s = scene_with_meshes(1);
    add_node(s, mesh_node(0));
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    runtime.update(input, out);
    const frame::Dirty &d = out.dirty;
    ASSERT_TRUE(d.geometry && d.transforms && d.caster_materials && d.lights && d.environment && d.up_axis);

    input.camera.position = { 1.0, 2.0, 3.0 };
    input.camera.orientation = axis_angle({ 1.0, 0.0, 0.0 }, 0.3);
    runtime.update(input, out);
    ASSERT_FALSE(d.geometry || d.transforms || d.caster_materials || d.lights || d.environment || d.up_axis);
    ASSERT_FALSE(d.shadow_casters_changed());

    input.up = scene::Axis::PosZ;
    runtime.update(input, out);
    ASSERT_TRUE(d.transforms && d.up_axis && d.shadow_casters_changed());
    ASSERT_FALSE(d.geometry || d.caster_materials || d.environment);

    input.headlight = true;
    runtime.update(input, out);
    ASSERT_TRUE(d.lights);
    ASSERT_FALSE(d.transforms);

    input.look.environment_rotation = 1.0f;
    runtime.update(input, out);
    ASSERT_TRUE(d.environment);
    ASSERT_FALSE(d.lights);
    // About +Y: +X turns to -Z by sin(1).
    ASSERT_NEAR(out.environment_rotation.m[0][2], -std::sin(1.0f), 1e-6f);
}

// A file's environment is part of the scene, so --up turns it with the geometry; the viewer's
// environment 0 stays put.
TEST(frame, a_file_environment_turns_with_the_up_axis)
{
    prep::PreparedScene s = scene_with_meshes(1);
    add_node(s, mesh_node(0));
    s.environments.resize(2);
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    input.up = scene::Axis::PosZ;
    runtime.update(input, out);
    assert_identity(out.environment_rotation, 1e-6f);

    input.look.environment = 1;
    runtime.update(input, out);
    ASSERT_TRUE(out.dirty.environment);
    // +Z up turns to +Y: the environment's +Z column lands on +Y.
    assert_vec3_near(
        { out.environment_rotation.m[2][0], out.environment_rotation.m[2][1], out.environment_rotation.m[2][2] },
        { 0.0f, 1.0f, 0.0f }, 1e-6f
    );

    input.up = scene::Axis::PosY;
    runtime.update(input, out);
    ASSERT_TRUE(out.dirty.environment);
    assert_identity(out.environment_rotation, 1e-6f);
}

TEST(frame, world_bounds_follow_the_up_axis)
{
    prep::PreparedScene s = scene_with_meshes(1);
    add_node(s, mesh_node(0, { 0.0, 0.0, 5.0 }));
    const prep::WorldBounds y_up = frame::world_bounds(s, scene::Axis::PosY);
    ASSERT_NEAR(y_up.min.z, 5.0, 0.0);
    ASSERT_NEAR(y_up.max.y, 1.0, 0.0);

    // +Z up maps (x, y, z) to (x, z, -y).
    const prep::WorldBounds z_up = frame::world_bounds(s, scene::Axis::PosZ);
    ASSERT_NEAR(z_up.min.x, -1.0, 1e-12);
    ASSERT_NEAR(z_up.min.y, 5.0, 1e-12);
    ASSERT_NEAR(z_up.max.y, 5.0, 1e-12);
    ASSERT_NEAR(z_up.min.z, -1.0, 1e-12);
    ASSERT_NEAR(z_up.max.z, 1.0, 1e-12);
    ASSERT_NEAR(z_up.center.y, 5.0, 1e-12);
    ASSERT_NEAR(z_up.radius, std::sqrt(2.0), 1e-12);

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    input.up = scene::Axis::PosZ;
    runtime.update(input, out);
    ASSERT_NEAR(out.shadow_anchor.y, 5.0, 1e-12);
    ASSERT_NEAR(out.eye_from_anchor.z, 10.0f, 1e-6f);
}

// After a GPU upload the app drops the positions of primitives frame does not deform; the
// vertex count still makes them drawn and bounded, and a count of 0 still means no vertices.
TEST(frame, the_vertex_count_marks_a_primitive_with_vertices)
{
    prep::PreparedScene s = scene_with_meshes(2);
    s.meshes[0].primitives[0].positions = {};
    s.meshes[1].primitives[0].vertex_count = 0;
    add_node(s, mesh_node(0, { 0.0, 0.0, 5.0 }));
    add_node(s, mesh_node(1, { 0.0, 0.0, -5.0 }));

    const frame::FrameDesc desc = frame_of(s, input_at({ 0.0, 0.0, 10.0 }));
    ASSERT_EQ(desc.draws.size(), size_t{ 1 });
    ASSERT_EQ(desc.draws[0].mesh, uint32_t{ 0 });
    const prep::WorldBounds bounds = frame::world_bounds(s, scene::Axis::PosY);
    ASSERT_NEAR(bounds.min.z, 5.0, 0.0);
    ASSERT_NEAR(bounds.max.z, 5.0, 0.0);
}

// A primitive that draws nothing has no box, so wherever its node is, the camera ignores it.
TEST(frame, primitives_that_draw_nothing_leave_the_bounds)
{
    prep::PreparedScene s = scene_with_meshes(2);
    s.meshes[1].primitives[0].bounds = {};
    add_node(s, mesh_node(0, { 0.0, 0.0, 5.0 }));
    add_node(s, mesh_node(1, { 1e9, 0.0, 0.0 }));
    const prep::WorldBounds bounds = frame::world_bounds(s, scene::Axis::PosY);
    ASSERT_NEAR(bounds.max.x, 1.0, 0.0);
    ASSERT_NEAR(bounds.center.z, 5.0, 0.0);
}

// Positions are stored relative to the mesh origin, so the origin moves every instance.
TEST(frame, the_mesh_origin_offsets_its_instances)
{
    prep::PreparedScene s = scene_with_meshes(1);
    s.meshes[0].origin = { 0.5, 0.0, 0.0 };
    add_node(s, mesh_node(0, { 1.0, 0.0, 0.0 }));
    const frame::FrameDesc desc = frame_of(s, input_at({ 0.0, 0.0, 0.0 }));
    assert_vec3_near(instance_translation(desc, 0), { 1.5f, 0.0f, 0.0f }, 0.0f);
    const prep::WorldBounds bounds = frame::world_bounds(s, scene::Axis::PosY);
    ASSERT_NEAR(bounds.min.x, 0.5, 0.0);
}

// glTF ignores a skinned node's own transform. The node's translation is also the anchor the
// skinned streams are relative to.
TEST(frame, skinned_bounds_ignore_the_node_transform)
{
    const scene::Trs far{ { 1000.0, -2000.0, 500.0 }, axis_angle({ 0.0, 1.0, 0.0 }, 0.5), { 3.0, 3.0, 3.0 } };
    const prep::PreparedScene s = skinned_triangle(far);
    assert_box_of(frame::world_bounds(s, scene::Axis::PosY), skinned_triangle_vertices(s), 1e-6);
}

// The runtime's bounds stay at the rest pose while an animation bends the joints and drives
// the morph weight, and when the up axis changes mid-animation.
TEST(frame, runtime_bounds_match_world_bounds_for_skins)
{
    prep::PreparedScene s = skinned_strip(64);
    add_node(s, mesh_node(0, { 0.0, 3.0, 0.0 }));
    platform::ThreadPool pool(2);
    frame::Runtime runtime(s, &pool);
    frame::FrameDesc out;
    frame::FrameInput input = playing({ 0.0, 0.0, 10.0 }, 0, 0.5);
    runtime.update(input, out);
    const prep::WorldBounds y_up = frame::world_bounds(s, scene::Axis::PosY);
    assert_same_bounds(runtime.bounds(), y_up);
    // The strip's node sits at z = -2, but the joints at rest leave the strip at z = 0.
    ASSERT_NEAR(y_up.min.z, 0.0, 0.0);
    ASSERT_NEAR(y_up.max.z, 0.0, 0.0);

    input.up = scene::Axis::PosZ;
    input.time = 0.7;
    runtime.update(input, out);
    assert_same_bounds(runtime.bounds(), frame::world_bounds(s, scene::Axis::PosZ));
}

// The mesh's default weight lifts both instances of the first node; the second node's own
// zero weight keeps it flat.
TEST(frame, default_morph_weights_move_the_bounds)
{
    prep::PreparedScene s = scene_with_meshes(1);
    scene::MorphShape lift;
    lift.positions.assign(3, { 0.0f, 0.0f, 0.5f });
    s.meshes[0].primitives[0].targets.resize(1);
    s.meshes[0].primitives[0].targets[0].shapes = { lift };
    s.meshes[0].morph_weights = { 2.0f };
    scene::Node lifted = mesh_node(0, { 0.0, 0.0, 5.0 });
    lifted.instances.resize(2);
    lifted.instances[1].translation = { 10.0, 0.0, 0.0 };
    add_node(s, lifted);
    scene::Node flat = mesh_node(0, { 0.0, 0.0, -5.0 });
    flat.morph_weights = { 0.0f };
    add_node(s, flat);

    const prep::WorldBounds bounds = frame::world_bounds(s, scene::Axis::PosY);
    ASSERT_NEAR(bounds.min.x, -1.0, 0.0);
    ASSERT_NEAR(bounds.max.x, 11.0, 0.0);
    ASSERT_NEAR(bounds.min.z, -5.0, 0.0);
    ASSERT_NEAR(bounds.max.z, 6.0, 0.0);
}

TEST(frame, a_moving_camera_reuses_every_array)
{
    prep::PreparedScene s = scene_with_meshes(2);
    for (int i = 0; i < 20; ++i)
    {
        scene::Node node = mesh_node(static_cast<uint32_t>(i % 2), { static_cast<double>(i), 0.0, 0.0 });
        node.instances.resize(3);
        add_node(s, node);
    }
    scene::Light light;
    s.metadata.lights.push_back(light);
    scene::Node lamp;
    lamp.light = 0;
    add_node(s, lamp);

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    frame::FrameInput input = input_at({ 0.0, 0.0, 10.0 });
    input.headlight = true;
    runtime.update(input, out);
    const auto capacities = [&]
    {
        return std::vector<size_t>{ out.draws.capacity(),  out.instances.capacity(),   out.instance_nodes.capacity(),
                                    out.lights.capacity(), out.shadow_maps.capacity(), out.deformed.capacity() };
    };
    const std::vector<size_t> before = capacities();
    const void *instances = out.instances.data();
    input.camera.position = { 3.0, 1.0, 7.0 };
    runtime.update(input, out);
    ASSERT_TRUE(capacities() == before);
    ASSERT_TRUE(out.instances.data() == instances);
    ASSERT_EQ(out.instances.size(), size_t{ 60 });
}

// std::sort is unstable, and it keeps short ranges in order by itself, so this takes many instances.
TEST(frame, instances_of_one_draw_keep_the_node_order)
{
    prep::PreparedScene s = scene_with_meshes(1);
    for (int i = 0; i < 64; ++i)
    {
        add_node(s, mesh_node(0, { static_cast<double>(i), 0.0, 0.0 }));
    }
    const frame::FrameDesc desc = frame_of(s, input_at({ 0.0, 0.0, 10.0 }));
    ASSERT_EQ(desc.draws.size(), size_t{ 1 });
    ASSERT_EQ(desc.instance_nodes.size(), size_t{ 64 });
    ASSERT_TRUE(std::ranges::is_sorted(desc.instance_nodes));
}

// The committed fixture: a floor, a box and a spot turned -90 degrees about X, 2 units up.
TEST(frame, spot_wide_fixture_draws_its_meshes_and_its_spot)
{
    const prep::PreparedScene s = load("tests/fixtures/spot_wide.gltf");
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(input_at({ 0.0, 2.0, 10.0 }), out);
    assert_draws_cover_instances(out);
    ASSERT_EQ(out.draws.size(), size_t{ 2 });
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>({ 0, 1 }));
    ASSERT_EQ(out.draws[0].material, uint32_t{ 1 });
    ASSERT_EQ(out.lights.size(), size_t{ 1 });
    ASSERT_TRUE(out.lights[0].type == frame::LightType::Spot);
    assert_vec3_near(out.lights[0].direction, { 0.0f, -1.0f, 0.0f }, 1e-5f);
    assert_vec3_near(out.lights[0].position, { 0.0f, 0.0f, -10.0f }, 1e-6f);
    ASSERT_NEAR(out.lights[0].outer_cone, 1.308997f, 1e-5f);
    ASSERT_NEAR(runtime.bounds().max.x, 5.0, 1e-6);
}

// A glTF file through the importer with a scene camera, an MSFT_lod group whose levels are not
// scene roots, a KHR_materials_variants mapping and a punctual light.
TEST(frame, gltf_with_camera_lod_variants_and_light)
{
    std::string bin;
    for (const float v : { -1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 0.0f })
    {
        emit_f32_le(bin, v);
    }
    const std::vector<uint8_t> bytes(bin.begin(), bin.end());
    const std::string data = b64encode(bytes.data(), bytes.size());
    const std::string json =
        R"({"asset":{"version":"2.0"},"scene":0,)"
        R"("extensionsUsed":["MSFT_lod","KHR_materials_variants","KHR_lights_punctual"],)"
        R"("extensions":{"KHR_materials_variants":{"variants":[{"name":"red"},{"name":"blue"}]},)"
        R"("KHR_lights_punctual":{"lights":[{"type":"point","color":[1,0.5,0.25],"intensity":4}]}},)"
        R"("scenes":[{"nodes":[0,3,4]}],)"
        R"("nodes":[)"
        R"({"name":"lod0","mesh":0,"extensions":{"MSFT_lod":{"ids":[1,2]}},)"
        R"("extras":{"MSFT_screencoverage":[0.5,0.2,0.01]}},)"
        R"({"name":"lod1","mesh":1},)"
        R"({"name":"lod2","mesh":1,"translation":[0,0,1]},)"
        R"({"name":"camera","camera":0,"translation":[0,0,10]},)"
        R"({"name":"lamp","translation":[0,4,0],"extensions":{"KHR_lights_punctual":{"light":0}}}],)"
        R"("cameras":[{"type":"perspective","perspective":{"yfov":0.8,"znear":0.05,"zfar":500,"aspectRatio":1.5}}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0,)"
        R"("extensions":{"KHR_materials_variants":{"mappings":[{"material":1,"variants":[1]}]}}}]},)"
        R"({"primitives":[{"attributes":{"POSITION":0},"material":1}]}],)"
        R"("materials":[{"name":"base"},{"name":"blue"}],)"
        R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",)"
        R"("min":[-1,-1,0],"max":[1,1,0]}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":36}],)"
        R"("buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,)" +
        data + R"("}]})";
    const TmpFile file(tmp_path("rasterminal_frame_runtime.gltf"), json);
    const prep::PreparedScene s = load(file.path);

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    // Close to the free camera the owner covers the viewport.
    frame::FrameInput input = input_at({ 0.0, 0.0, 2.0 });
    runtime.update(input, out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 0 });
    ASSERT_EQ(out.draws[0].material, uint32_t{ 1 });
    ASSERT_EQ(out.lights.size(), size_t{ 1 });
    assert_vec3_near(out.lights[0].radiance, { 4.0f, 2.0f, 1.0f }, 0.0f);
    assert_vec3_near(out.lights[0].position, { 0.0f, 4.0f, -2.0f }, 0.0f);

    // From the scene camera 10 units away the sphere covers about 0.09 of the viewport: level 2.
    input.scene_camera = 0;
    input.variant = 1;
    runtime.update(input, out);
    ASSERT_EQ(out.view.eye.z, 10.0);
    ASSERT_NEAR(out.view.projection.m[2][2], 0.05f / 499.95f, 1e-8f);
    ASSERT_NEAR(out.view.projection.m[0][0], out.view.projection.m[1][1], 1e-6f);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 1 });
    ASSERT_EQ(out.instance_nodes[0], uint32_t{ 2 });
    assert_vec3_near(instance_translation(out, 0), { 0.0f, 0.0f, -9.0f }, 0.0f);
    ASSERT_TRUE(out.dirty.caster_materials && out.dirty.geometry);

    // The variant applies to the owner's primitive.
    input.scene_camera = scene::NONE;
    runtime.update(input, out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 0 });
    ASSERT_EQ(out.draws[0].material, uint32_t{ 2 });
}

// A skinned node draws once: its instances and its own transform do not apply. The streams are
// relative to the anchor, the node's world translation, and the instance moves them there.
TEST(frame, a_skinned_node_draws_once_at_its_anchor)
{
    const prep::PreparedScene s = skinned_strip(5);
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(playing({ 0.0, 0.0, 10.0 }, 0, 0.0), out);
    ASSERT_EQ(out.draws.size(), size_t{ 1 });
    ASSERT_EQ(out.draws[0].instance_count, uint32_t{ 1 });
    ASSERT_EQ(out.draws[0].deformed, uint32_t{ 0 });
    ASSERT_FALSE(out.draws[0].flip_winding);
    const frame::InstanceTransform &t = out.instances[0];
    assert_vec3_near({ t.rows[0].x, t.rows[1].y, t.rows[2].z }, { 1.0f, 1.0f, 1.0f }, 0.0f);
    assert_vec3_near({ t.rows[0].y, t.rows[0].z, t.rows[1].x }, { 0.0f, 0.0f, 0.0f }, 0.0f);
    assert_vec3_near(instance_translation(out, 0), { 0.0f, 0.0f, -12.0f }, 0.0f);
    // At time 0 the joints are at their bind pose, so the strip lies where its vertices say,
    // 2 units in front of the anchor, whatever the skinned node's transform.
    assert_vec3_near(out.deformed[0].positions[4], { 2.0f, 0.0f, 2.0f }, 1e-6f);

    // A quarter second later joint 1 has turned 22.5 degrees and the morph lifts by 0.125; the
    // tip, wholly on joint 1, swings about (1, 0, 0).
    runtime.update(playing({ 0.0, 0.0, 10.0 }, 0, 0.25), out);
    const double a = std::numbers::pi / 8.0;
    assert_vec3_near(
        out.deformed[0].positions[4],
        { static_cast<float>(1.0 + std::cos(a)), static_cast<float>(std::sin(a)), 2.125f }, 1e-6f
    );
}

TEST(frame, deformed_streams_change_with_time_not_with_the_camera)
{
    const prep::PreparedScene s = skinned_strip(5);
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(playing({ 0.0, 0.0, 10.0 }, 0, 0.5), out);
    ASSERT_TRUE(out.deformed[0].changed);
    ASSERT_TRUE(out.dirty.geometry);

    // A sentinel left in the stream shows nothing rewrote it.
    out.deformed[0].positions[0] = { 99.0f, 99.0f, 99.0f };
    frame::FrameInput moved = playing({ 3.0, 1.0, 7.0 }, 0, 0.5);
    moved.camera.orientation = from_axis_angle({ 0.0, 1.0, 0.0 }, 0.3);
    runtime.update(moved, out);
    ASSERT_FALSE(out.deformed[0].changed);
    ASSERT_FALSE(out.dirty.geometry || out.dirty.transforms);
    assert_vec3_near(out.deformed[0].positions[0], { 99.0f, 99.0f, 99.0f }, 0.0f);

    // A time a whole loop later wraps to the same pose.
    runtime.update(playing({ 3.0, 1.0, 7.0 }, 0, 1.5), out);
    ASSERT_FALSE(out.deformed[0].changed);

    runtime.update(playing({ 3.0, 1.0, 7.0 }, 0, 0.6), out);
    ASSERT_TRUE(out.deformed[0].changed);
    ASSERT_TRUE(out.dirty.geometry && out.dirty.transforms);
    assert_vec3_near(out.deformed[0].positions[0], { 0.0f, 0.0f, 2.3f }, 1e-6f);
}

// A backend renders only the last of these fills, and must still learn of the pose and the
// material that changed on the way.
TEST(frame, refill_keeps_the_changes_of_an_unrendered_fill)
{
    prep::PreparedScene s = skinned_strip(5);
    s.materials.resize(2);
    s.meshes[0].primitives[0].variant_materials = { 1 };
    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(playing({ 0.0, 0.0, 10.0 }, 0, 0.5), out);
    runtime.update(playing({ 0.0, 0.0, 10.0 }, 0, 0.5), out);
    ASSERT_FALSE(out.dirty.geometry || out.dirty.transforms || out.dirty.caster_materials || out.deformed[0].changed);

    frame::FrameInput asked = playing({ 0.0, 0.0, 10.0 }, 0, 0.6);
    asked.variant = 0;
    asked.look.shadows = true;
    runtime.update(asked, out);
    ASSERT_TRUE(out.dirty.geometry && out.dirty.transforms && out.dirty.caster_materials && out.deformed[0].changed);

    const frame::FrameInput held = playing({ 0.0, 0.0, 10.0 }, 0, 0.6);
    runtime.refill(held, out);
    ASSERT_TRUE(out.dirty.geometry && out.dirty.transforms && out.dirty.caster_materials && out.deformed[0].changed);
    ASSERT_TRUE(out.shadow_maps.empty());
    ASSERT_EQ(out.draws[0].material, uint32_t{ 0 });
    runtime.refill(held, out);
    ASSERT_TRUE(out.dirty.geometry && out.dirty.transforms && out.dirty.caster_materials && out.deformed[0].changed);

    runtime.update(held, out);
    ASSERT_FALSE(out.dirty.geometry || out.dirty.transforms || out.dirty.caster_materials || out.deformed[0].changed);
}

// Animation 0 moves a lamp's parent; animation 1 holds the parent still elsewhere and drives a
// morph.
TEST(frame, dirty_flags_follow_the_animation)
{
    prep::PreparedScene s = scene_with_meshes(1);
    scene::MorphShape lift;
    lift.positions.assign(3, { 0.0f, 0.0f, 1.0f });
    s.meshes[0].primitives[0].targets.resize(1);
    s.meshes[0].primitives[0].targets[0].shapes = { lift };
    const uint32_t mover = add_node(s, scene::Node{});
    scene::Node lamp;
    lamp.light = 0;
    add_node(s, lamp, mover);
    s.metadata.lights.emplace_back();
    const uint32_t morphing = add_node(s, mesh_node(0));

    scene::Animation slide;
    add_channel(slide, mover, scene::AnimationPath::Translation, linear_sampler({ 0.0, 1.0 }, { 0, 0, 0, 1, 0, 0 }, 3));
    s.metadata.animations.push_back(slide);
    scene::Animation hold;
    add_channel(hold, mover, scene::AnimationPath::Translation, linear_sampler({ 0.0, 1.0 }, { 2, 0, 0, 2, 0, 0 }, 3));
    add_channel(hold, morphing, scene::AnimationPath::Weights, linear_sampler({ 0.0, 1.0 }, { 0, 1 }, 1));
    s.metadata.animations.push_back(hold);

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    const frame::Dirty &d = out.dirty;
    runtime.update(playing({ 0.0, 0.0, 10.0 }, 0, 0.25), out);
    runtime.update(playing({ 0.0, 0.0, 10.0 }, 0, 0.5), out);
    ASSERT_TRUE(d.transforms && d.lights && d.shadow_casters_changed());
    ASSERT_FALSE(d.geometry || d.caster_materials || d.environment || d.up_axis);
    assert_vec3_near(out.lights[0].position, { 0.5f, 0.0f, -10.0f }, 1e-6f);

    runtime.update(playing({ 1.0, 0.0, 10.0 }, 0, 0.5), out);
    ASSERT_FALSE(d.transforms || d.lights || d.geometry || d.shadow_casters_changed());

    runtime.update(playing({ 1.0, 0.0, 10.0 }, 1, 0.25), out);
    ASSERT_TRUE(d.transforms && d.lights && d.geometry);
    runtime.update(playing({ 1.0, 0.0, 10.0 }, 1, 0.5), out);
    ASSERT_TRUE(d.geometry);
    ASSERT_FALSE(d.transforms || d.lights);

    // The rest pose puts the parent back and the weights to zero.
    runtime.update(playing({ 1.0, 0.0, 10.0 }, scene::NONE, 0.5), out);
    ASSERT_TRUE(d.transforms && d.lights && d.geometry);
    assert_vec3_near(out.lights[0].position, { -1.0f, 0.0f, -10.0f }, 1e-6f);
}

// The owner slides from z = 0 to z = -20 over a second; past 15 units from the camera the
// group switches to level 1.
TEST(frame, lod_switches_as_an_animated_owner_moves)
{
    prep::PreparedScene s = scene_with_meshes(2);
    const uint32_t owner = add_node(s, mesh_node(0));
    const auto level1 = static_cast<uint32_t>(s.metadata.nodes.size());
    s.metadata.nodes.push_back(mesh_node(1));
    scene::LodGroup lod;
    lod.levels = { owner, level1 };
    lod.thresholds = { 15.0 };
    lod.metric = scene::LodMetric::Distance;
    s.metadata.nodes[owner].lod = lod;
    scene::Animation slide;
    add_channel(
        slide, owner, scene::AnimationPath::Translation, linear_sampler({ 0.0, 1.0 }, { 0, 0, 0, 0, 0, -20 }, 3)
    );
    s.metadata.animations.push_back(slide);

    frame::Runtime runtime(s);
    frame::FrameDesc out;
    runtime.update(playing({ 0.0, 0.0, 10.0 }, 0, 0.1), out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 0 });
    assert_vec3_near(instance_translation(out, 0), { 0.0f, 0.0f, -12.0f }, 1e-6f);
    runtime.update(playing({ 0.0, 0.0, 10.0 }, 0, 0.5), out);
    ASSERT_TRUE(drawn_meshes(out) == std::vector<uint32_t>{ 1 });
    ASSERT_TRUE(out.dirty.geometry);
}

TEST(frame, deformation_is_independent_of_the_pool_and_reuses_its_arrays)
{
    const prep::PreparedScene s = skinned_strip(20000);
    platform::ThreadPool one(1);
    platform::ThreadPool eight(8);
    frame::Runtime a(s, &one);
    frame::Runtime b(s, &eight);
    frame::FrameDesc out_a;
    frame::FrameDesc out_b;
    for (const double time : { 0.3, 0.7 })
    {
        a.update(playing({ 0.0, 0.0, 10.0 }, 0, time), out_a);
        b.update(playing({ 0.0, 0.0, 10.0 }, 0, time), out_b);
        ASSERT_TRUE(same_vec3s(out_a.deformed[0].positions, out_b.deformed[0].positions));
        ASSERT_TRUE(same_vec3s(out_a.deformed[0].normals, out_b.deformed[0].normals));
        ASSERT_TRUE(same_vec4s(out_a.deformed[0].tangents, out_b.deformed[0].tangents));
    }

    const auto arrays = [&]
    {
        const frame::Deformed &d = out_b.deformed[0];
        return std::vector<const void *>{ out_b.draws.data(), out_b.instances.data(), out_b.deformed.data(),
                                          d.positions.data(), d.normals.data(),       d.tangents.data(),
                                          out_b.lights.data() };
    };
    const std::vector<const void *> before = arrays();
    for (const double time : { 0.8, 0.9, 0.95 })
    {
        b.update(playing({ 1.0, 0.0, 10.0 + time }, 0, time), out_b);
        ASSERT_TRUE(out_b.deformed[0].changed);
        ASSERT_TRUE(arrays() == before);
    }
}

TEST(frame, fox_fixture_plays_every_animation)
{
    const std::string path = sample_model("Fox/glTF-Binary/Fox.glb");
    if (path.empty())
    {
        SKIP("Fox.glb is not fetched (tools/fetch_scenes.py --set tests)");
    }
    const prep::PreparedScene s = load_prepared(path);
    ASSERT_EQ(s.metadata.animations.size(), size_t{ 3 });
    platform::ThreadPool pool(4);
    const double moved = play_through(s, &pool);
    ASSERT_TRUE(moved > 0.01 * frame::world_bounds(s, scene::Axis::PosY).radius);
}

TEST(frame, morph_stress_test_fixture_plays_every_animation)
{
    const std::string path = sample_model("MorphStressTest/glTF-Binary/MorphStressTest.glb");
    if (path.empty())
    {
        SKIP("MorphStressTest.glb is not fetched (tools/fetch_scenes.py --set tests)");
    }
    const prep::PreparedScene s = load_prepared(path);
    platform::ThreadPool pool(4);
    const double moved = play_through(s, &pool);
    ASSERT_TRUE(moved > 0.01 * frame::world_bounds(s, scene::Axis::PosY).radius);
}
