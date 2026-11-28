#include "tests/test.h"
#include "src/render/mesh_bake.h"
#include "src/render/mesh_prep.h"
#include "src/scene/validate.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace
{
    constexpr double HALF_SQRT2 = 0.70710678118654752440;

    scene::Primitive triangle(std::vector<vec3> positions, std::vector<vec3> normals = {}, std::vector<vec2> uvs = {})
    {
        scene::Primitive primitive;
        primitive.vertices.positions = std::move(positions);
        primitive.vertices.normals = std::move(normals);
        if (!uvs.empty())
        {
            primitive.vertices.uvs.emplace_back();
            primitive.vertices.uvs[0].values = std::move(uvs);
        }
        return primitive;
    }

    std::vector<vec3> up_normals(size_t count)
    {
        return std::vector<vec3>(count, vec3{ 0.0f, 0.0f, 1.0f });
    }

    scene::Mesh one_primitive_mesh(scene::Primitive primitive)
    {
        scene::Mesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // Two triangles sharing an edge along X, the second turned 90 degrees into the XZ plane.
    scene::Primitive folded_primitive()
    {
        scene::Primitive primitive;
        primitive.vertices.positions = {
            { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f },
            { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f },
        };
        primitive.indices = { 0, 1, 2, 3, 4, 5 };
        return primitive;
    }

    vec3 folded_average()
    {
        return normalize(vec3{ 0.0f, 0.0f, 1.0f } + vec3{ 0.0f, -1.0f, 0.0f });
    }

    uint32_t add_mesh(scene::Scene &scene, std::vector<scene::Primitive> primitives)
    {
        scene::Mesh mesh;
        mesh.primitives = std::move(primitives);
        scene.meshes.push_back(std::move(mesh));
        return static_cast<uint32_t>(scene.meshes.size() - 1);
    }

    uint32_t add_node(scene::Scene &scene, uint32_t mesh = scene::NONE)
    {
        scene::Node node;
        node.mesh = mesh;
        scene.nodes.push_back(node);
        return static_cast<uint32_t>(scene.nodes.size() - 1);
    }

    uint32_t add_child(scene::Scene &scene, uint32_t parent, uint32_t mesh = scene::NONE)
    {
        const uint32_t child = add_node(scene, mesh);
        scene.nodes[child].parent = parent;
        scene.nodes[parent].children.push_back(child);
        return child;
    }

    void add_root(scene::Scene &scene, uint32_t node)
    {
        if (scene.scenes.empty())
        {
            scene.scenes.emplace_back();
            scene.default_scene = 0;
        }
        scene.scenes[0].nodes.push_back(node);
    }

    void check_valid(const scene::Scene &scene)
    {
        const std::string problem = scene::validate(scene);
        if (!problem.empty())
        {
            ASSERT_FAIL("scene does not validate: " + problem);
        }
    }

    void expect_vec(const vec3 &actual, float x, float y, float z, float eps = 1e-5f)
    {
        ASSERT_NEAR(actual.x, x, eps);
        ASSERT_NEAR(actual.y, y, eps);
        ASSERT_NEAR(actual.z, z, eps);
    }

    Mesh bake_mesh(const scene::Mesh &source, float crease_angle_deg)
    {
        scene::Scene scene;
        scene.meshes.push_back(source);
        add_root(scene, add_node(scene, 0));
        check_valid(scene);

        BakeOptions options;
        options.crease_angle_deg = crease_angle_deg;
        Mesh mesh;
        std::vector<vec3> authored_tangents;
        if (!bake_legacy_mesh(scene, options, mesh, authored_tangents))
        {
            ASSERT_FAIL("bake returned false");
        }
        return mesh;
    }
} // namespace

TEST(bake, single_triangle)
{
    scene::Scene scene;
    const uint32_t mesh_index = add_mesh(
        scene, { triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3)) }
    );
    add_root(scene, add_node(scene, mesh_index));
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));

    ASSERT_EQ(mesh.vertices.size(), 3u);
    ASSERT_EQ(mesh.triangles.size(), 1u);
    ASSERT_EQ(mesh.triangles[0].v[0], 0u);
    ASSERT_EQ(mesh.triangles[0].v[1], 1u);
    ASSERT_EQ(mesh.triangles[0].v[2], 2u);
    ASSERT_EQ(mesh.triangles[0].material_idx, 0u);
    expect_vec(mesh.vertices[0].pos, 0.0f, 0.0f, 0.0f);
    expect_vec(mesh.vertices[1].pos, 1.0f, 0.0f, 0.0f);
    expect_vec(mesh.vertices[2].pos, 0.0f, 1.0f, 0.0f);
    expect_vec(mesh.vertices[0].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(mesh.vertices[1].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(mesh.vertices[2].normal, 0.0f, 0.0f, 1.0f);
    ASSERT_EQ(mesh.materials.size(), 1u);
    ASSERT_EQ(authored_tangents.size(), 3u);
    for (const vec3 &tangent : authored_tangents)
    {
        expect_vec(tangent, 0.0f, 0.0f, 0.0f);
    }
}

TEST(bake, hierarchy_composes_transforms)
{
    scene::Scene scene;
    const uint32_t root = add_node(scene);
    const uint32_t child = add_child(
        scene, root,
        add_mesh(
            scene, { triangle({ { 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3)) }
        )
    );
    add_root(scene, root);
    scene.nodes[root].local.trs.translation = { 10.0, 0.0, 0.0 };
    scene.nodes[child].local.trs.rotation = { 0.0, 0.0, HALF_SQRT2, HALF_SQRT2 };
    scene.nodes[child].local.trs.scale = { 2.0, 2.0, 2.0 };
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    expect_vec(mesh.vertices[0].pos, 10.0f, 2.0f, 0.0f);
}

TEST(bake, matrix_overrides_trs)
{
    scene::Scene scene;
    const uint32_t node = add_node(
        scene,
        add_mesh(
            scene, { triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3)) }
        )
    );
    add_root(scene, node);
    scene.nodes[node].local.trs.translation = { 100.0, 0.0, 0.0 };
    scene::dmat4 matrix;
    matrix.m[13] = 5.0;
    scene.nodes[node].local.matrix = matrix;
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    expect_vec(mesh.vertices[0].pos, 0.0f, 5.0f, 0.0f);
}

TEST(bake, hidden_nodes_are_skipped)
{
    scene::Scene scene;
    const uint32_t parent = add_node(scene);
    add_child(
        scene, parent,
        add_mesh(
            scene, { triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3)) }
        )
    );
    add_root(scene, parent);
    scene.nodes[parent].visible = false;
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_FALSE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_TRUE(mesh.vertices.empty());
    ASSERT_TRUE(mesh.triangles.empty());
    ASSERT_TRUE(authored_tangents.empty());
}

TEST(bake, lod_draws_the_first_level_only)
{
    scene::Scene scene;
    const uint32_t first = add_node(
        scene,
        add_mesh(
            scene, { triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3)) }
        )
    );
    const uint32_t second = add_node(
        scene,
        add_mesh(
            scene, { triangle({ { 0.0f, 0.0f, 5.0f }, { 1.0f, 0.0f, 5.0f }, { 0.0f, 1.0f, 5.0f } }, up_normals(3)) }
        )
    );
    scene::LodGroup lod;
    lod.levels = { first, second };
    scene.nodes[first].lod = lod;
    add_root(scene, first);
    add_root(scene, second);
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_EQ(mesh.vertices.size(), 3u);
    ASSERT_EQ(mesh.triangles.size(), 1u);
    for (const Vertex &vertex : mesh.vertices)
    {
        ASSERT_NEAR(vertex.pos.z, 0.0f, 1e-5f);
    }
}

TEST(bake, instances_replace_the_node_draw)
{
    scene::Scene scene;
    const uint32_t node = add_node(
        scene,
        add_mesh(
            scene, { triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3)) }
        )
    );
    add_root(scene, node);

    scene::Trs second;
    second.translation = { 1.0, 0.0, 0.0 };
    scene::Trs third;
    third.translation = { 2.0, 0.0, 0.0 };
    scene.nodes[node].instances = { scene::Trs{}, second, third };
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_EQ(mesh.vertices.size(), 9u);
    ASSERT_EQ(mesh.triangles.size(), 3u);
    ASSERT_NEAR(mesh.vertices[0].pos.x, 0.0f, 1e-5f);
    ASSERT_NEAR(mesh.vertices[4].pos.x, 2.0f, 1e-5f);
    ASSERT_NEAR(mesh.vertices[7].pos.x, 3.0f, 1e-5f);

    scene.nodes[node].instances.clear();
    check_valid(scene);
    Mesh plain;
    std::vector<vec3> plain_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, plain, plain_tangents));
    ASSERT_EQ(plain.triangles.size(), 1u);
}

TEST(bake, negative_determinant_flips_winding)
{
    scene::Scene scene;
    const uint32_t node = add_node(
        scene, add_mesh(scene, { triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }) })
    );
    add_root(scene, node);
    scene.nodes[node].local.trs.scale = { -1.0, 1.0, 1.0 };
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_EQ(mesh.triangles[0].v[0], 0u);
    ASSERT_EQ(mesh.triangles[0].v[1], 2u);
    ASSERT_EQ(mesh.triangles[0].v[2], 1u);
    for (const Vertex &vertex : mesh.vertices)
    {
        expect_vec(vertex.normal, 0.0f, 0.0f, 1.0f);
    }
}

TEST(bake, normals_use_the_inverse_transpose)
{
    const float diagonal = 0.70710678f;
    scene::Scene scene;
    const uint32_t node = add_node(
        scene,
        add_mesh(
            scene, { triangle(
                       { { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } },
                       { { diagonal, diagonal, 0.0f }, { diagonal, diagonal, 0.0f }, { diagonal, diagonal, 0.0f } }
                   ) }
        )
    );
    add_root(scene, node);
    scene.nodes[node].local.trs.scale = { 2.0, 1.0, 1.0 };
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    const vec3 expected = normalize(vec3{ 0.5f, 1.0f, 0.0f });
    for (const Vertex &vertex : mesh.vertices)
    {
        expect_vec(vertex.normal, expected.x, expected.y, expected.z);
    }
}

TEST(bake, points_and_lines_are_skipped)
{
    scene::Primitive points;
    points.topology = scene::Topology::Points;
    points.vertices.positions = { { 0.0f, 0.0f, 0.0f } };
    scene::Primitive lines;
    lines.topology = scene::Topology::Lines;
    lines.vertices.positions = { { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f } };

    scene::Scene scene;
    const uint32_t mesh_index = add_mesh(scene, { points, lines });
    add_root(scene, add_node(scene, mesh_index));
    check_valid(scene);

    Mesh empty;
    std::vector<vec3> empty_tangents;
    ASSERT_FALSE(bake_legacy_mesh(scene, BakeOptions{}, empty, empty_tangents));
    ASSERT_TRUE(empty.vertices.empty());
    ASSERT_TRUE(empty_tangents.empty());

    scene.meshes[mesh_index].primitives.push_back(
        triangle({ { 0.0f, 0.0f, 0.0f }, { 2.0f, 0.0f, 0.0f }, { 0.0f, 2.0f, 0.0f } }, up_normals(3))
    );
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_EQ(mesh.vertices.size(), 3u);
    ASSERT_EQ(mesh.triangles.size(), 1u);
    expect_vec(mesh.vertices[1].pos, 2.0f, 0.0f, 0.0f);
}

TEST(bake, origin_keeps_precision)
{
    // Summing the 1e7 origin into the position and then applying the 1e7 translation in
    // float would round away the sub-unit offsets.
    scene::Primitive primitive =
        triangle({ { 0.25f, 0.5f, 0.75f }, { 1.25f, 0.5f, 0.75f }, { 0.25f, 1.5f, 0.75f } }, up_normals(3));
    primitive.origin = { 1.0e7, 0.0, 0.0 };

    scene::Scene scene;
    const uint32_t node = add_node(scene, add_mesh(scene, { primitive }));
    add_root(scene, node);
    scene.nodes[node].local.trs.translation = { -1.0e7, 0.0, 0.0 };
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    expect_vec(mesh.vertices[0].pos, 0.25f, 0.5f, 0.75f, 1e-4f);
    expect_vec(mesh.vertices[1].pos, 1.25f, 0.5f, 0.75f, 1e-4f);
    expect_vec(mesh.vertices[2].pos, 0.25f, 1.5f, 0.75f, 1e-4f);
}

TEST(bake, generated_normals_weld_by_position)
{
    scene::Primitive flat;
    flat.vertices.positions = {
        { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 1.0f, 1.0f, 0.0f },
        { 0.0f, 0.0f, 0.0f }, { 1.0f, 1.0f, 0.0f }, { 0.0f, 1.0f, 0.0f },
    };
    flat.indices = { 0, 1, 2, 3, 4, 5 };
    const Mesh flat_mesh = bake_mesh(one_primitive_mesh(flat), 60.0f);
    ASSERT_EQ(flat_mesh.vertices.size(), 6u);
    ASSERT_EQ(flat_mesh.triangles.size(), 2u);
    for (const Vertex &vertex : flat_mesh.vertices)
    {
        expect_vec(vertex.normal, 0.0f, 0.0f, 1.0f);
    }

    // The folded pair shares its edge at 90 degrees, so the crease angle alone decides
    // whether the two faces smooth across it.
    const Mesh hard = bake_mesh(one_primitive_mesh(folded_primitive()), 60.0f);
    expect_vec(hard.vertices[0].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(hard.vertices[1].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(hard.vertices[2].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(hard.vertices[3].normal, 0.0f, -1.0f, 0.0f);
    expect_vec(hard.vertices[4].normal, 0.0f, -1.0f, 0.0f);
    expect_vec(hard.vertices[5].normal, 0.0f, -1.0f, 0.0f);

    const vec3 average = folded_average();
    const Mesh smooth = bake_mesh(one_primitive_mesh(folded_primitive()), 180.0f);
    expect_vec(smooth.vertices[0].normal, average.x, average.y, average.z);
    expect_vec(smooth.vertices[1].normal, average.x, average.y, average.z);
    expect_vec(smooth.vertices[2].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(smooth.vertices[3].normal, average.x, average.y, average.z);
    expect_vec(smooth.vertices[4].normal, average.x, average.y, average.z);
    expect_vec(smooth.vertices[5].normal, 0.0f, -1.0f, 0.0f);
}

TEST(bake, source_position_welds_across_primitives)
{
    scene::Primitive first;
    first.vertices.positions = { { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } };
    first.vertices.source_position = { 0, 1, 2 };
    scene::Primitive second;
    second.vertices.positions = { { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f } };
    second.vertices.source_position = { 0, 1, 3 };

    scene::Scene scene;
    scene.meshes.push_back(one_primitive_mesh(first));
    scene.meshes[0].primitives.push_back(second);
    add_root(scene, add_node(scene, 0));
    check_valid(scene);

    BakeOptions options;
    options.crease_angle_deg = 180.0f;
    Mesh split;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, options, split, authored_tangents));
    ASSERT_EQ(split.vertices.size(), 6u);

    const vec3 average = folded_average();
    expect_vec(split.vertices[0].normal, average.x, average.y, average.z);
    expect_vec(split.vertices[1].normal, average.x, average.y, average.z);
    expect_vec(split.vertices[2].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(split.vertices[3].normal, average.x, average.y, average.z);
    expect_vec(split.vertices[4].normal, average.x, average.y, average.z);
    expect_vec(split.vertices[5].normal, 0.0f, -1.0f, 0.0f);
}

TEST(bake, smoothing_group_ids_and_masks)
{
    const vec3 average = folded_average();

    scene::Primitive ids = folded_primitive();
    ids.faces.smoothing_groups = { 1, 1 };
    ids.faces.smoothing_kind = scene::SmoothingKind::Ids;
    const Mesh ids_smooth = bake_mesh(one_primitive_mesh(ids), 0.0f);
    expect_vec(ids_smooth.vertices[0].normal, average.x, average.y, average.z);
    expect_vec(ids_smooth.vertices[1].normal, average.x, average.y, average.z);
    expect_vec(ids_smooth.vertices[3].normal, average.x, average.y, average.z);

    scene::Primitive hard_ids = folded_primitive();
    hard_ids.faces.smoothing_groups = { 1, 2 };
    hard_ids.faces.smoothing_kind = scene::SmoothingKind::Ids;
    const Mesh ids_hard = bake_mesh(one_primitive_mesh(hard_ids), 0.0f);
    expect_vec(ids_hard.vertices[0].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(ids_hard.vertices[1].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(ids_hard.vertices[3].normal, 0.0f, -1.0f, 0.0f);
    expect_vec(ids_hard.vertices[4].normal, 0.0f, -1.0f, 0.0f);

    scene::Primitive masks = folded_primitive();
    masks.faces.smoothing_groups = { 1, 3 };
    masks.faces.smoothing_kind = scene::SmoothingKind::Masks;
    const Mesh masks_smooth = bake_mesh(one_primitive_mesh(masks), 0.0f);
    expect_vec(masks_smooth.vertices[0].normal, average.x, average.y, average.z);
    expect_vec(masks_smooth.vertices[1].normal, average.x, average.y, average.z);
    expect_vec(masks_smooth.vertices[3].normal, average.x, average.y, average.z);

    scene::Primitive hard_masks = folded_primitive();
    hard_masks.faces.smoothing_groups = { 1, 2 };
    hard_masks.faces.smoothing_kind = scene::SmoothingKind::Masks;
    const Mesh masks_hard = bake_mesh(one_primitive_mesh(hard_masks), 0.0f);
    expect_vec(masks_hard.vertices[0].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(masks_hard.vertices[1].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(masks_hard.vertices[3].normal, 0.0f, -1.0f, 0.0f);
    expect_vec(masks_hard.vertices[4].normal, 0.0f, -1.0f, 0.0f);
}

TEST(bake, polygon_groups_cover_their_triangles)
{
    scene::Primitive primitive;
    primitive.vertices.positions = {
        { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 1.0f, 1.0f, 0.0f }, { 0.0f, 1.0f, 1.0f },
        { 1.0f, 1.0f, 0.0f }, { 0.0f, 1.0f, 1.0f }, { 0.0f, 0.0f, 1.0f },
    };
    primitive.indices = { 0, 1, 2, 0, 2, 3, 4, 5, 6 };
    primitive.polygon_sizes = { 4, 3 };
    primitive.faces.smoothing_groups = { 1, 2 };
    primitive.faces.smoothing_kind = scene::SmoothingKind::Ids;

    const Mesh mesh = bake_mesh(one_primitive_mesh(primitive), 0.0f);
    ASSERT_EQ(mesh.triangles.size(), 3u);
    ASSERT_EQ(mesh.triangles[0].v[0], mesh.triangles[1].v[0]);
    ASSERT_EQ(mesh.triangles[0].v[2], mesh.triangles[1].v[1]);
    ASSERT_TRUE(mesh.triangles[1].v[1] != mesh.triangles[2].v[0]);
}

TEST(bake, vertex_colors_fill_and_alpha_rules)
{
    scene::Primitive first = triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } });
    scene::Primitive second = triangle({ { 2.0f, 0.0f, 0.0f }, { 3.0f, 0.0f, 0.0f }, { 2.0f, 1.0f, 0.0f } });
    scene::ColorSet colors;
    colors.has_alpha = true;
    colors.values = { { 1.0f, 0.0f, 0.0f, 0.25f }, { 0.0f, 1.0f, 0.0f, 0.5f }, { 0.0f, 0.0f, 1.0f, 0.75f } };
    second.vertices.colors.push_back(colors);

    scene::Scene scene;
    const uint32_t mesh_index = add_mesh(scene, { first, second });
    add_root(scene, add_node(scene, mesh_index));
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_TRUE(mesh.has_vertex_colors);
    ASSERT_TRUE(mesh.has_vertex_alpha);
    ASSERT_EQ(mesh.vertex_colors.size(), 6u);
    ASSERT_EQ(mesh.vertex_alpha.size(), 6u);
    for (size_t i = 0; i < 3; i++)
    {
        expect_vec(mesh.vertex_colors[i], 1.0f, 1.0f, 1.0f);
        ASSERT_NEAR(mesh.vertex_alpha[i], 1.0f, 1e-5f);
    }
    for (size_t i = 0; i < 3; i++)
    {
        const vec4 &color = colors.values[i];
        expect_vec(mesh.vertex_colors[3 + i], color.x, color.y, color.z);
        ASSERT_NEAR(mesh.vertex_alpha[3 + i], color.w, 1e-5f);
    }

    scene.materials.emplace_back();
    scene.materials[0].alpha_mode = scene::AlphaMode::Opaque;
    scene.meshes[mesh_index].primitives[1].material = 0;
    check_valid(scene);

    Mesh opaque;
    std::vector<vec3> opaque_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, opaque, opaque_tangents));
    ASSERT_TRUE(opaque.has_vertex_colors);
    ASSERT_FALSE(opaque.has_vertex_alpha);
    ASSERT_TRUE(opaque.vertex_alpha.empty());
    ASSERT_EQ(opaque.vertex_colors.size(), 6u);
}

TEST(bake, authored_tangents_follow_the_transform)
{
    // A 90 degree rotation about Z maps +X to +Y.
    scene::Primitive primitive =
        triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3));
    primitive.vertices.tangents = { { 1.0f, 0.0f, 0.0f, 1.0f },
                                    { 1.0f, 0.0f, 0.0f, 1.0f },
                                    { 1.0f, 0.0f, 0.0f, 1.0f } };

    scene::Scene scene;
    const uint32_t node = add_node(scene, add_mesh(scene, { primitive }));
    add_root(scene, node);
    scene.nodes[node].local.trs.rotation = { 0.0, 0.0, HALF_SQRT2, HALF_SQRT2 };
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_EQ(authored_tangents.size(), 3u);
    for (const vec3 &tangent : authored_tangents)
    {
        expect_vec(tangent, 0.0f, 1.0f, 0.0f);
    }

    ASSERT_TRUE(prepare_mesh(mesh, false, 1, &authored_tangents));
    ASSERT_EQ(mesh.tangents.size(), 3u);
    for (const vec3 &tangent : mesh.tangents)
    {
        expect_vec(tangent, 0.0f, 1.0f, 0.0f);
    }

    // Without normals a file's tangents are ignored, as glTF requires.
    scene::Primitive without_normals = triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } });
    without_normals.vertices.tangents = { { 1.0f, 0.0f, 0.0f, 1.0f },
                                          { 1.0f, 0.0f, 0.0f, 1.0f },
                                          { 1.0f, 0.0f, 0.0f, 1.0f } };
    scene::Scene generated_scene;
    add_root(generated_scene, add_node(generated_scene, add_mesh(generated_scene, { without_normals })));
    check_valid(generated_scene);
    Mesh generated;
    std::vector<vec3> generated_tangents;
    ASSERT_TRUE(bake_legacy_mesh(generated_scene, BakeOptions{}, generated, generated_tangents));
    ASSERT_EQ(generated_tangents.size(), 3u);
    for (const vec3 &tangent : generated_tangents)
    {
        expect_vec(tangent, 0.0f, 0.0f, 0.0f);
    }
}

TEST(bake, scene_without_scenes_draws_root_nodes)
{
    scene::Scene scene;
    add_node(
        scene,
        add_mesh(
            scene, { triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3)) }
        )
    );
    add_node(
        scene,
        add_mesh(
            scene, { triangle({ { 2.0f, 0.0f, 0.0f }, { 3.0f, 0.0f, 0.0f }, { 2.0f, 1.0f, 0.0f } }, up_normals(3)) }
        )
    );
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_EQ(mesh.vertices.size(), 6u);
    ASSERT_EQ(mesh.triangles.size(), 2u);
}

TEST(bake, uvs_copy_set_zero)
{
    scene::Primitive with_uvs = triangle(
        { { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3),
        { { 0.25f, 0.5f }, { 0.75f, 0.25f }, { 0.5f, 1.0f } }
    );
    scene::Primitive without_uvs =
        triangle({ { 2.0f, 0.0f, 0.0f }, { 3.0f, 0.0f, 0.0f }, { 2.0f, 1.0f, 0.0f } }, up_normals(3));

    scene::Scene scene;
    add_root(scene, add_node(scene, add_mesh(scene, { with_uvs, without_uvs })));
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_EQ(mesh.vertices.size(), 6u);
    ASSERT_NEAR(mesh.vertices[0].uv.x, 0.25f, 1e-5f);
    ASSERT_NEAR(mesh.vertices[0].uv.y, 0.5f, 1e-5f);
    ASSERT_NEAR(mesh.vertices[1].uv.x, 0.75f, 1e-5f);
    ASSERT_NEAR(mesh.vertices[1].uv.y, 0.25f, 1e-5f);
    ASSERT_NEAR(mesh.vertices[2].uv.x, 0.5f, 1e-5f);
    ASSERT_NEAR(mesh.vertices[2].uv.y, 1.0f, 1e-5f);
    for (size_t i = 3; i < 6; i++)
    {
        ASSERT_NEAR(mesh.vertices[i].uv.x, 0.0f, 1e-5f);
        ASSERT_NEAR(mesh.vertices[i].uv.y, 0.0f, 1e-5f);
    }
}
