#include "tests/test.h"
#include "src/render/mesh_bake.h"
#include "src/render/mesh_prep.h"
#include "src/scene/validate.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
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

    scene::Image decoded_image(scene::PixelFormat format, uint32_t width, uint32_t height, std::vector<uint8_t> pixels)
    {
        scene::Image image;
        image.format = format;
        image.source_channels = scene::SourceChannels::RGBA;
        image.levels.emplace_back();
        image.levels[0].width = width;
        image.levels[0].height = height;
        image.levels[0].pixels = std::move(pixels);
        return image;
    }

    scene::Image rgba8_image(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255)
    {
        return decoded_image(scene::PixelFormat::RGBA8, 1, 1, { r, g, b, a });
    }

    std::vector<uint8_t> uint16_bytes(std::initializer_list<uint16_t> values)
    {
        std::vector<uint8_t> bytes;
        bytes.reserve(values.size() * sizeof(uint16_t));
        for (const uint16_t value : values)
        {
            uint8_t encoded[sizeof(uint16_t)];
            std::memcpy(encoded, &value, sizeof value);
            bytes.insert(bytes.end(), encoded, encoded + sizeof value);
        }
        return bytes;
    }

    std::vector<uint8_t> float_bytes(std::initializer_list<float> values)
    {
        std::vector<uint8_t> bytes;
        bytes.reserve(values.size() * sizeof(float));
        for (const float value : values)
        {
            uint8_t encoded[sizeof(float)];
            std::memcpy(encoded, &value, sizeof value);
            bytes.insert(bytes.end(), encoded, encoded + sizeof value);
        }
        return bytes;
    }

    uint32_t add_image(scene::Scene &scene, scene::Image image)
    {
        scene.images.push_back(std::move(image));
        return static_cast<uint32_t>(scene.images.size() - 1);
    }

    uint32_t add_sampler(scene::Scene &scene, scene::Wrap wrap_s, scene::Wrap wrap_t)
    {
        scene::Sampler sampler;
        sampler.wrap_s = wrap_s;
        sampler.wrap_t = wrap_t;
        scene.samplers.push_back(std::move(sampler));
        return static_cast<uint32_t>(scene.samplers.size() - 1);
    }

    uint32_t
    add_texture(scene::Scene &scene, uint32_t image, uint32_t sampler = scene::NONE, uint32_t fallback = scene::NONE)
    {
        scene::Texture texture;
        texture.image = image;
        texture.fallback = fallback;
        texture.sampler = sampler;
        scene.textures.push_back(std::move(texture));
        return static_cast<uint32_t>(scene.textures.size() - 1);
    }

    scene::TextureRef texture_ref(uint32_t texture, uint32_t uv_set = 0)
    {
        scene::TextureRef ref;
        ref.texture = texture;
        ref.uv_set = uv_set;
        return ref;
    }

    uint32_t add_material(scene::Scene &scene, scene::Material material)
    {
        scene.materials.push_back(std::move(material));
        return static_cast<uint32_t>(scene.materials.size() - 1);
    }

    void add_uv_set(scene::Primitive &primitive, std::vector<vec2> values, std::string name = {})
    {
        scene::UvSet set;
        set.name = std::move(name);
        set.values = std::move(values);
        primitive.vertices.uvs.push_back(std::move(set));
    }

    scene::Primitive material_triangle(uint32_t material)
    {
        scene::Primitive primitive =
            triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3));
        primitive.material = material;
        return primitive;
    }

    Mesh bake_scene(scene::Scene &scene)
    {
        check_valid(scene);
        Mesh mesh;
        std::vector<vec3> authored_tangents;
        if (!bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents))
        {
            ASSERT_FAIL("bake returned false");
        }
        return mesh;
    }

    const Texture &texture_at(const Mesh &mesh, const TexSlot &slot)
    {
        return mesh.textures[static_cast<size_t>(slot.tex)];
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

// Every scene position is finite and validates; only the node scale carries it past float.
// Authored and generated normals place vertices on separate paths, so both are covered.
TEST(bake, world_coordinates_past_float_range_fail_naming_the_mesh)
{
    for (const bool authored_normals : { true, false })
    {
        scene::Scene scene;
        const uint32_t mesh_index = add_mesh(
            scene, { triangle(
                       { { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } },
                       authored_normals ? up_normals(3) : std::vector<vec3>{}
                   ) }
        );
        scene.meshes[mesh_index].name = "Shape";
        const uint32_t node = add_node(scene, mesh_index);
        scene.nodes[node].name = "Big";
        scene.nodes[node].local.trs.scale = { 1e40, 1.0, 1.0 };
        add_root(scene, node);
        check_valid(scene);

        Mesh mesh;
        std::vector<vec3> authored_tangents;
        std::string error;
        ASSERT_FALSE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents, &error));
        ASSERT_TRUE(error == "mesh 'Shape' on node 'Big' has world coordinates past float range");
        ASSERT_TRUE(mesh.vertices.empty());
    }
}

// A one-axis scale past 1e19 either way makes a world normal or tangent too long for float
// before it is normalized, which turned it into NaN.
TEST(bake, extreme_axis_scales_keep_unit_normals_and_tangents)
{
    scene::Scene scene;
    scene::Primitive flat =
        triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3));
    scene::Primitive side =
        triangle({ { 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f } }, up_normals(3));
    side.vertices.tangents.assign(3, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
    // The inverse transpose of a 1e-40 z scale stretches the normal by 1e40.
    const uint32_t thin = add_node(scene, add_mesh(scene, { flat }));
    scene.nodes[thin].local.trs.scale = { 1.0, 1.0, 1e-40 };
    const uint32_t wide = add_node(scene, add_mesh(scene, { side }));
    scene.nodes[wide].local.trs.scale = { 1e40, 1.0, 1.0 };
    add_root(scene, thin);
    add_root(scene, wide);
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_EQ(mesh.vertices.size(), 6u);
    expect_vec(mesh.vertices[0].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(authored_tangents[3], 1.0f, 0.0f, 0.0f);
}

// Edges of 1e20 have cross products past float range, so compute_normals cannot weight them.
TEST(bake, generated_normals_past_float_range_fail_naming_the_mesh)
{
    scene::Scene scene;
    const uint32_t mesh_index =
        add_mesh(scene, { triangle({ { 0.0f, 0.0f, 0.0f }, { 1e20f, 0.0f, 0.0f }, { 0.0f, 1e20f, 0.0f } }) });
    scene.meshes[mesh_index].name = "Shape";
    const uint32_t node = add_node(scene, mesh_index);
    scene.nodes[node].name = "Big";
    add_root(scene, node);
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    std::string error;
    ASSERT_FALSE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents, &error));
    ASSERT_TRUE(error == "mesh 'Shape' on node 'Big' has triangles too large to generate normals for");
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

    scene::Scene scene;
    const uint32_t node = add_node(scene, add_mesh(scene, { primitive }));
    scene.meshes.back().origin = { 1.0e7, 0.0, 0.0 };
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

TEST(bake, texture_formats_convert_to_rgba8)
{
    scene::Scene scene;
    const uint32_t half = add_image(
        scene, decoded_image(scene::PixelFormat::RGBA16, 1, 1, uint16_bytes({ 0x1234, 0x5678, 0x9abc, 0xdef0 }))
    );
    const uint32_t floats =
        add_image(scene, decoded_image(scene::PixelFormat::RGBA32F, 1, 1, float_bytes({ 1.0f, 0.5f, 0.0f, 0.25f })));
    const uint32_t bytes = add_image(scene, rgba8_image(1, 2, 3, 4));

    scene::Material source;
    source.base_color_texture = texture_ref(add_texture(scene, half));
    source.metallic_roughness_texture = texture_ref(add_texture(scene, floats));
    source.normal_texture = texture_ref(add_texture(scene, bytes));
    add_root(scene, add_node(scene, add_mesh(scene, { material_triangle(add_material(scene, source)) })));

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 2u);
    const Material &baked = mesh.materials[1];

    const std::vector<uint8_t> expected_half = { uint8_t{ 0x12 }, uint8_t{ 0x56 }, uint8_t{ 0x9a }, uint8_t{ 0xde } };
    ASSERT_TRUE(texture_at(mesh, baked.diffuse_map).pixels == expected_half);

    const float encoded = (std::pow(0.5f, 1.0f / 2.2f) * 255.0f) + 0.5f;
    const std::vector<uint8_t> expected_floats = { 255, static_cast<uint8_t>(encoded), 0, 64 };
    ASSERT_TRUE(texture_at(mesh, baked.mr_map).pixels == expected_floats);

    const std::vector<uint8_t> expected_bytes = { 1, 2, 3, 4 };
    ASSERT_TRUE(texture_at(mesh, baked.normal_map).pixels == expected_bytes);
}

TEST(bake, samplers_set_wrap_modes)
{
    scene::Scene scene;
    const uint32_t image = add_image(scene, rgba8_image(10, 20, 30));
    const uint32_t clamp = add_sampler(scene, scene::Wrap::ClampToEdge, scene::Wrap::ClampToEdge);
    const uint32_t mirror = add_sampler(scene, scene::Wrap::MirroredRepeat, scene::Wrap::MirroredRepeat);

    scene::Material clamped;
    clamped.base_color_texture = texture_ref(add_texture(scene, image, clamp));
    scene::Material mirrored;
    mirrored.base_color_texture = texture_ref(add_texture(scene, image, mirror));
    scene::Material unsampled;
    unsampled.base_color_texture = texture_ref(add_texture(scene, image));

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, clamped)),
                                       material_triangle(add_material(scene, mirrored)),
                                       material_triangle(add_material(scene, unsampled)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 4u);
    const Texture &clamped_texture = texture_at(mesh, mesh.materials[1].diffuse_map);
    ASSERT_TRUE(clamped_texture.wrap_s == WrapMode::Clamp);
    ASSERT_TRUE(clamped_texture.wrap_t == WrapMode::Clamp);
    const Texture &mirrored_texture = texture_at(mesh, mesh.materials[2].diffuse_map);
    ASSERT_TRUE(mirrored_texture.wrap_s == WrapMode::Mirror);
    ASSERT_TRUE(mirrored_texture.wrap_t == WrapMode::Mirror);
    const Texture &unsampled_texture = texture_at(mesh, mesh.materials[3].diffuse_map);
    ASSERT_TRUE(unsampled_texture.wrap_s == WrapMode::Repeat);
    ASSERT_TRUE(unsampled_texture.wrap_t == WrapMode::Repeat);
}

TEST(bake, fallback_image_is_used_when_the_preferred_one_did_not_decode)
{
    scene::Scene scene;
    scene::Image undecoded;
    undecoded.format = scene::PixelFormat::RGBA8;
    const uint32_t missing = add_image(scene, std::move(undecoded));
    const uint32_t decoded = add_image(scene, rgba8_image(7, 8, 9, 10));

    scene::Material with_fallback;
    with_fallback.base_color_texture = texture_ref(add_texture(scene, missing, scene::NONE, decoded));
    scene::Material without_source;
    without_source.base_color_texture = texture_ref(add_texture(scene, missing));

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, with_fallback)),
                                       material_triangle(add_material(scene, without_source)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 3u);
    ASSERT_TRUE(mesh.materials[1].diffuse_map.tex >= 0);
    const std::vector<uint8_t> expected = { 7, 8, 9, 10 };
    ASSERT_TRUE(texture_at(mesh, mesh.materials[1].diffuse_map).pixels == expected);
    ASSERT_EQ(mesh.materials[2].diffuse_map.tex, -1);
    ASSERT_EQ(mesh.textures.size(), 1u);
}

TEST(bake, textures_and_transforms)
{
    scene::Scene scene;
    const uint32_t image = add_image(scene, rgba8_image(4, 5, 6));
    const uint32_t sampler = add_sampler(scene, scene::Wrap::Repeat, scene::Wrap::Repeat);
    const uint32_t texture = add_texture(scene, image, sampler);

    scene::Material plain;
    plain.base_color_texture = texture_ref(texture);
    scene::Material transformed;
    transformed.base_color_texture = texture_ref(texture);
    scene::UvTransform transform;
    transform.offset = { 0.5f, 0.0f };
    transform.rotation = 0.0f;
    transform.scale = { 2.0f, 2.0f };
    transformed.base_color_texture.transform = transform;

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, plain)),
                                       material_triangle(add_material(scene, transformed)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 3u);
    ASSERT_EQ(mesh.textures.size(), 1u);
    ASSERT_EQ(mesh.materials[1].diffuse_map.tex, 0);
    ASSERT_EQ(mesh.materials[2].diffuse_map.tex, 0);
    ASSERT_FALSE(mesh.materials[1].diffuse_map.has_transform);
    ASSERT_TRUE(mesh.materials[2].diffuse_map.has_transform);

    // The same arithmetic as the glTF loader's bake_transform.
    const float c = std::cos(transform.rotation);
    const float s = -std::sin(transform.rotation);
    const float sx = transform.scale.x;
    const float sy = transform.scale.y;
    const float ox = transform.offset.x;
    const float oy = transform.offset.y;
    const float expected[6] = { c * sx, s * sy, ox - (s * sy), -s * sx, c * sy, 1.0f - oy - (c * sy) };
    for (size_t i = 0; i < 6; i++)
    {
        ASSERT_NEAR(mesh.materials[2].diffuse_map.t[i], expected[i], 1e-6f);
    }
}

TEST(bake, metallic_roughness_mapping)
{
    scene::Scene scene;
    const uint32_t base = add_image(scene, rgba8_image(10, 0, 0));
    const uint32_t mr = add_image(scene, rgba8_image(20, 0, 0));
    const uint32_t normal = add_image(scene, rgba8_image(30, 0, 0));
    const uint32_t occlusion = add_image(scene, rgba8_image(40, 0, 0));
    const uint32_t emissive = add_image(scene, rgba8_image(50, 0, 0));

    scene::Material source;
    source.base_color = { 0.2f, 0.4f, 0.6f, 0.5f };
    source.metallic = 0.7f;
    source.roughness = 0.3f;
    source.base_color_texture = texture_ref(add_texture(scene, base));
    source.metallic_roughness_texture = texture_ref(add_texture(scene, mr));
    source.normal_texture = texture_ref(add_texture(scene, normal));
    source.normal_texture.scale = 0.8f;
    source.occlusion_texture = texture_ref(add_texture(scene, occlusion));
    source.occlusion_texture.scale = 1.5f;
    source.emissive = { 0.1f, 0.2f, 0.3f };
    source.emissive_strength = 2.0f;
    source.emissive_texture = texture_ref(add_texture(scene, emissive));
    source.alpha_mode = scene::AlphaMode::Blend;
    source.double_sided = true;
    add_root(scene, add_node(scene, add_mesh(scene, { material_triangle(add_material(scene, source)) })));

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 2u);
    const Material &baked = mesh.materials[1];
    expect_vec(baked.diffuse, 0.2f, 0.4f, 0.6f);
    expect_vec(baked.ambient, 0.2f, 0.4f, 0.6f);
    expect_vec(baked.specular, 0.7f, 0.7f, 0.7f);
    ASSERT_NEAR(baked.shininess, roughness_to_shininess(0.3f), 1e-5f);
    ASSERT_NEAR(baked.metallic, 0.7f, 1e-6f);
    ASSERT_NEAR(baked.roughness, 0.3f, 1e-6f);
    ASSERT_EQ(texture_at(mesh, baked.diffuse_map).pixels[0], uint8_t{ 10 });
    ASSERT_EQ(texture_at(mesh, baked.mr_map).pixels[0], uint8_t{ 20 });
    ASSERT_EQ(texture_at(mesh, baked.normal_map).pixels[0], uint8_t{ 30 });
    ASSERT_NEAR(baked.normal_scale, 0.8f, 1e-6f);
    ASSERT_EQ(texture_at(mesh, baked.occlusion_map).pixels[0], uint8_t{ 40 });
    ASSERT_NEAR(baked.occlusion_strength, 1.0f, 1e-6f);
    expect_vec(baked.emissive, 0.2f, 0.4f, 0.6f);
    ASSERT_EQ(texture_at(mesh, baked.emissive_map).pixels[0], uint8_t{ 50 });
    ASSERT_TRUE(baked.double_sided);
    ASSERT_FALSE(baked.unlit);
    ASSERT_TRUE(baked.blend);
    ASSERT_NEAR(baked.alpha, 0.5f, 1e-6f);
    ASSERT_NEAR(baked.alpha_cutoff, 0.0f, 1e-6f);
}

TEST(bake, emissive_strength_and_inactive_emissive_texture)
{
    scene::Scene scene;
    scene::Material strong;
    strong.emissive = { 0.1f, 0.2f, 0.3f };
    strong.emissive_strength = 4.0f;
    strong.emissive_texture = texture_ref(add_texture(scene, add_image(scene, rgba8_image(1, 0, 0))));
    scene::Material inactive;
    inactive.emissive_texture = texture_ref(add_texture(scene, add_image(scene, rgba8_image(2, 0, 0))));

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, strong)),
                                       material_triangle(add_material(scene, inactive)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 3u);
    const Material &bright = mesh.materials[1];
    expect_vec(bright.emissive, 0.4f, 0.8f, 1.2f);
    ASSERT_TRUE(bright.emissive_map.tex >= 0);
    ASSERT_EQ(mesh.textures.size(), 1u);
    const Material &dark = mesh.materials[2];
    expect_vec(dark.emissive, 0.0f, 0.0f, 0.0f);
    ASSERT_EQ(dark.emissive_map.tex, -1);
}

TEST(bake, alpha_modes)
{
    scene::Scene scene;
    scene::Material mask;
    mask.base_color = { 1.0f, 1.0f, 1.0f, 0.4f };
    mask.alpha_mode = scene::AlphaMode::Mask;
    mask.alpha_cutoff = 0.3f;
    scene::Material blend;
    blend.base_color = { 1.0f, 1.0f, 1.0f, 0.4f };
    blend.alpha_mode = scene::AlphaMode::Blend;
    scene::Material opaque;
    opaque.base_color = { 1.0f, 1.0f, 1.0f, 0.4f };
    opaque.alpha_mode = scene::AlphaMode::Opaque;
    scene::Material unspecified;
    unspecified.base_color = { 1.0f, 1.0f, 1.0f, 0.4f };
    unspecified.alpha_mode = scene::AlphaMode::Unspecified;

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, mask)),
                                       material_triangle(add_material(scene, blend)),
                                       material_triangle(add_material(scene, opaque)),
                                       material_triangle(add_material(scene, unspecified)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 5u);
    ASSERT_NEAR(mesh.materials[1].alpha_cutoff, 0.3f, 1e-6f);
    ASSERT_FALSE(mesh.materials[1].blend);
    ASSERT_TRUE(mesh.materials[2].blend);
    ASSERT_NEAR(mesh.materials[2].alpha, 0.4f, 1e-6f);
    ASSERT_FALSE(mesh.materials[2].alpha_cutoff > 0.0f);
    ASSERT_FALSE(mesh.materials[3].blend);
    ASSERT_NEAR(mesh.materials[3].alpha, 1.0f, 1e-6f);
    ASSERT_FALSE(mesh.materials[3].alpha_cutoff > 0.0f);
    ASSERT_FALSE(mesh.materials[4].blend);
    ASSERT_NEAR(mesh.materials[4].alpha, 1.0f, 1e-6f);
    ASSERT_FALSE(mesh.materials[4].alpha_cutoff > 0.0f);
}

TEST(bake, transmission_approximation)
{
    scene::Scene scene;
    scene::Material transmissive;
    transmissive.transmission = scene::Transmission{};
    transmissive.transmission->factor = 0.9f;
    transmissive.volume = scene::Volume{};
    transmissive.volume->attenuation_color = { 0.5f, 0.6f, 0.7f };
    scene::Material authored_blend;
    authored_blend.base_color = { 1.0f, 1.0f, 1.0f, 0.4f };
    authored_blend.alpha_mode = scene::AlphaMode::Blend;
    authored_blend.transmission = scene::Transmission{};
    authored_blend.transmission->factor = 0.9f;

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, transmissive)),
                                       material_triangle(add_material(scene, authored_blend)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 3u);
    const Material &glass = mesh.materials[1];
    ASSERT_TRUE(glass.blend);
    ASSERT_NEAR(glass.alpha, 0.18f, 1e-6f);
    ASSERT_TRUE(glass.double_sided);
    expect_vec(glass.diffuse, 0.5f, 0.6f, 0.7f);
    expect_vec(glass.ambient, 0.5f, 0.6f, 0.7f);

    const Material &authored = mesh.materials[2];
    ASSERT_TRUE(authored.blend);
    ASSERT_NEAR(authored.alpha, 0.4f, 1e-6f);
    ASSERT_FALSE(authored.double_sided);
    expect_vec(authored.diffuse, 1.0f, 1.0f, 1.0f);
}

TEST(bake, phong_mapping)
{
    scene::Scene scene;
    const uint32_t diffuse = add_image(scene, rgba8_image(60, 0, 0));
    const uint32_t specular = add_image(scene, rgba8_image(70, 0, 0));
    const uint32_t normal = add_image(scene, rgba8_image(80, 0, 0));
    const uint32_t emissive = add_image(scene, rgba8_image(90, 0, 0));
    const uint32_t occlusion = add_image(scene, rgba8_image(95, 0, 0));

    scene::Material mapped;
    mapped.model = scene::ShadingModel::Phong;
    scene::Phong phong;
    phong.diffuse = { 0.2f, 0.3f, 0.4f };
    phong.specular = { 0.5f, 0.6f, 0.7f };
    phong.shininess = 8.0f;
    phong.opacity = 0.5f;
    phong.diffuse_texture = texture_ref(add_texture(scene, diffuse));
    phong.specular_texture = texture_ref(add_texture(scene, specular));
    mapped.normal_texture = texture_ref(add_texture(scene, normal));
    mapped.phong = phong;
    mapped.emissive = { 0.1f, 0.2f, 0.3f };
    mapped.emissive_texture = texture_ref(add_texture(scene, emissive));
    // Assimp formats carry ambient occlusion maps on classic materials.
    mapped.occlusion_texture = texture_ref(add_texture(scene, occlusion));
    mapped.occlusion_texture.scale = 0.75f;
    mapped.double_sided = true;

    scene::Material cutout;
    cutout.model = scene::ShadingModel::Phong;
    scene::Phong cutout_phong;
    cutout_phong.opacity = 0.8f;
    cutout.opacity_texture = texture_ref(add_texture(scene, diffuse));
    cutout.phong = cutout_phong;

    scene::Material blended;
    blended.model = scene::ShadingModel::Phong;
    scene::Phong blended_phong;
    blended_phong.opacity = 0.3f;
    blended.phong = blended_phong;
    blended.alpha_mode = scene::AlphaMode::Blend;

    scene::Material opaque;
    opaque.model = scene::ShadingModel::Phong;
    scene::Phong opaque_phong;
    opaque_phong.opacity = 0.3f;
    opaque.phong = opaque_phong;
    opaque.alpha_mode = scene::AlphaMode::Opaque;

    scene::Material masked;
    masked.model = scene::ShadingModel::Phong;
    scene::Phong masked_phong;
    masked_phong.opacity = 0.3f;
    masked.phong = masked_phong;
    masked.alpha_mode = scene::AlphaMode::Mask;
    masked.alpha_cutoff = 0.25f;

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, mapped)),
                                       material_triangle(add_material(scene, cutout)),
                                       material_triangle(add_material(scene, blended)),
                                       material_triangle(add_material(scene, opaque)),
                                       material_triangle(add_material(scene, masked)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 6u);
    const Material &baked = mesh.materials[1];
    expect_vec(baked.diffuse, 0.2f, 0.3f, 0.4f);
    expect_vec(baked.ambient, 0.2f, 0.3f, 0.4f);
    expect_vec(baked.specular, 0.5f, 0.6f, 0.7f);
    ASSERT_NEAR(baked.shininess, 8.0f, 1e-6f);
    ASSERT_NEAR(baked.metallic, 0.0f, 1e-6f);
    ASSERT_EQ(texture_at(mesh, baked.diffuse_map).pixels[0], uint8_t{ 60 });
    ASSERT_EQ(texture_at(mesh, baked.specular_map).pixels[0], uint8_t{ 70 });
    ASSERT_EQ(texture_at(mesh, baked.normal_map).pixels[0], uint8_t{ 80 });
    ASSERT_NEAR(baked.normal_scale, 1.0f, 1e-6f);
    expect_vec(baked.emissive, 0.1f, 0.2f, 0.3f);
    ASSERT_EQ(texture_at(mesh, baked.emissive_map).pixels[0], uint8_t{ 90 });
    ASSERT_EQ(texture_at(mesh, baked.occlusion_map).pixels[0], uint8_t{ 95 });
    ASSERT_NEAR(baked.occlusion_strength, 0.75f, 1e-6f);
    ASSERT_TRUE(baked.double_sided);
    ASSERT_TRUE(baked.blend);
    ASSERT_NEAR(baked.alpha, 0.5f, 1e-6f);
    ASSERT_NEAR(baked.alpha_cutoff, 0.0f, 1e-6f);

    ASSERT_NEAR(mesh.materials[2].alpha_cutoff, 0.5f, 1e-6f);
    ASSERT_FALSE(mesh.materials[2].blend);
    ASSERT_TRUE(mesh.materials[3].blend);
    ASSERT_NEAR(mesh.materials[3].alpha, 0.3f, 1e-6f);
    ASSERT_FALSE(mesh.materials[4].blend);
    ASSERT_NEAR(mesh.materials[4].alpha, 1.0f, 1e-6f);
    ASSERT_FALSE(mesh.materials[4].alpha_cutoff > 0.0f);
    ASSERT_NEAR(mesh.materials[5].alpha_cutoff, 0.25f, 1e-6f);
    ASSERT_FALSE(mesh.materials[5].blend);
}

TEST(bake, spec_gloss_mapping)
{
    scene::Scene scene;
    const uint32_t diffuse = add_image(scene, rgba8_image(100, 0, 0));
    const uint32_t specular_glossiness = add_image(scene, rgba8_image(110, 0, 0));
    const uint32_t normal = add_image(scene, rgba8_image(120, 0, 0));
    const uint32_t occlusion = add_image(scene, rgba8_image(130, 0, 0));
    const uint32_t emissive = add_image(scene, rgba8_image(140, 0, 0));

    scene::Material source;
    source.model = scene::ShadingModel::SpecularGlossiness;
    scene::SpecularGlossiness block;
    block.diffuse = { 0.2f, 0.3f, 0.4f, 0.6f };
    block.specular = { 0.7f, 0.8f, 0.9f };
    block.glossiness = 0.75f;
    block.diffuse_texture = texture_ref(add_texture(scene, diffuse));
    block.specular_glossiness_texture = texture_ref(add_texture(scene, specular_glossiness));
    source.specular_glossiness = block;
    source.normal_texture = texture_ref(add_texture(scene, normal));
    source.normal_texture.scale = 0.5f;
    source.occlusion_texture = texture_ref(add_texture(scene, occlusion));
    source.occlusion_texture.scale = 0.5f;
    source.emissive = { 0.1f, 0.2f, 0.3f };
    source.emissive_texture = texture_ref(add_texture(scene, emissive));
    source.alpha_mode = scene::AlphaMode::Blend;
    source.double_sided = true;
    add_root(scene, add_node(scene, add_mesh(scene, { material_triangle(add_material(scene, source)) })));

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 2u);
    const Material &baked = mesh.materials[1];
    expect_vec(baked.diffuse, 0.2f, 0.3f, 0.4f);
    expect_vec(baked.ambient, 0.2f, 0.3f, 0.4f);
    expect_vec(baked.specular, 0.7f, 0.8f, 0.9f);
    ASSERT_NEAR(baked.roughness, 0.25f, 1e-6f);
    ASSERT_NEAR(baked.shininess, roughness_to_shininess(0.25f), 1e-5f);
    ASSERT_NEAR(baked.metallic, 0.0f, 1e-6f);
    ASSERT_EQ(texture_at(mesh, baked.diffuse_map).pixels[0], uint8_t{ 100 });
    ASSERT_EQ(texture_at(mesh, baked.specular_map).pixels[0], uint8_t{ 110 });
    ASSERT_EQ(texture_at(mesh, baked.normal_map).pixels[0], uint8_t{ 120 });
    ASSERT_NEAR(baked.normal_scale, 0.5f, 1e-6f);
    ASSERT_EQ(texture_at(mesh, baked.occlusion_map).pixels[0], uint8_t{ 130 });
    ASSERT_NEAR(baked.occlusion_strength, 0.5f, 1e-6f);
    expect_vec(baked.emissive, 0.1f, 0.2f, 0.3f);
    ASSERT_EQ(texture_at(mesh, baked.emissive_map).pixels[0], uint8_t{ 140 });
    ASSERT_TRUE(baked.blend);
    ASSERT_NEAR(baked.alpha, 0.6f, 1e-6f);
    ASSERT_TRUE(baked.double_sided);
    ASSERT_FALSE(baked.unlit);
}

TEST(bake, unlit_model)
{
    scene::Scene scene;
    scene::Material source;
    source.model = scene::ShadingModel::Unlit;
    source.base_color = { 0.2f, 0.3f, 0.4f, 1.0f };
    add_root(scene, add_node(scene, add_mesh(scene, { material_triangle(add_material(scene, source)) })));

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 2u);
    ASSERT_TRUE(mesh.materials[1].unlit);
    expect_vec(mesh.materials[1].diffuse, 0.2f, 0.3f, 0.4f);
}

TEST(bake, materials_are_deduplicated_per_combination)
{
    scene::Scene scene;
    const uint32_t texture = add_texture(scene, add_image(scene, rgba8_image(11, 22, 33)));

    scene::Material source;
    source.base_color_texture = texture_ref(texture);
    source.base_color_texture.uv_set_name = "second";
    const uint32_t material = add_material(scene, source);

    scene::Primitive named =
        triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3));
    named.material = material;
    add_uv_set(named, { { 0.1f, 0.2f }, { 0.1f, 0.2f }, { 0.1f, 0.2f } });
    add_uv_set(named, { { 0.6f, 0.7f }, { 0.6f, 0.7f }, { 0.6f, 0.7f } }, "second");

    scene::Primitive unnamed =
        triangle({ { 2.0f, 0.0f, 0.0f }, { 3.0f, 0.0f, 0.0f }, { 2.0f, 1.0f, 0.0f } }, up_normals(3));
    unnamed.material = material;
    add_uv_set(unnamed, { { 0.3f, 0.4f }, { 0.3f, 0.4f }, { 0.3f, 0.4f } });

    const uint32_t node = add_node(scene, add_mesh(scene, { named, unnamed }));
    scene::Trs second;
    second.translation = { 1.0, 0.0, 0.0 };
    scene.nodes[node].instances = { scene::Trs{}, second };
    add_root(scene, node);

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 3u);
    ASSERT_EQ(mesh.triangles.size(), 4u);
    ASSERT_EQ(mesh.triangles[0].material_idx, 1u);
    ASSERT_EQ(mesh.triangles[1].material_idx, 2u);
    ASSERT_EQ(mesh.triangles[2].material_idx, 1u);
    ASSERT_EQ(mesh.triangles[3].material_idx, 2u);
    ASSERT_EQ(mesh.materials[1].diffuse_map.uv_set, 1);
    ASSERT_EQ(mesh.materials[2].diffuse_map.uv_set, 0);
    ASSERT_TRUE(mesh.has_uv1);
    ASSERT_EQ(mesh.uv1.size(), mesh.vertices.size());
    for (size_t base = 0; base < mesh.uv1.size(); base += 6)
    {
        for (size_t i = 0; i < 3; i++)
        {
            ASSERT_NEAR(mesh.uv1[base + i].x, 0.6f, 1e-6f);
            ASSERT_NEAR(mesh.uv1[base + i].y, 0.7f, 1e-6f);
            ASSERT_NEAR(mesh.uv1[base + 3 + i].x, 0.3f, 1e-6f);
            ASSERT_NEAR(mesh.uv1[base + 3 + i].y, 0.4f, 1e-6f);
        }
    }
}

TEST(bake, uv_set_one)
{
    scene::Scene scene;
    const uint32_t texture = add_texture(scene, add_image(scene, rgba8_image(21, 22, 23)));

    scene::Material source;
    source.base_color_texture = texture_ref(texture, 1);
    const uint32_t material = add_material(scene, source);

    scene::Primitive two_sets =
        triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3));
    two_sets.material = material;
    add_uv_set(two_sets, { { 0.1f, 0.2f }, { 0.1f, 0.2f }, { 0.1f, 0.2f } });
    add_uv_set(two_sets, { { 0.9f, 0.8f }, { 0.9f, 0.8f }, { 0.9f, 0.8f } });

    scene::Primitive one_set = triangle({ { 2.0f, 0.0f, 0.0f }, { 3.0f, 0.0f, 0.0f }, { 2.0f, 1.0f, 0.0f } });
    one_set.material = material;
    add_uv_set(one_set, { { 0.3f, 0.4f }, { 0.3f, 0.4f }, { 0.3f, 0.4f } });

    add_root(scene, add_node(scene, add_mesh(scene, { two_sets, one_set })));

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 3u);
    ASSERT_EQ(mesh.materials[1].diffuse_map.uv_set, 1);
    ASSERT_EQ(mesh.materials[2].diffuse_map.uv_set, 0);
    ASSERT_EQ(mesh.triangles[0].material_idx, 1u);
    ASSERT_EQ(mesh.triangles[1].material_idx, 2u);
    ASSERT_TRUE(mesh.has_uv1);
    ASSERT_EQ(mesh.uv1.size(), 6u);
    for (size_t i = 0; i < 3; i++)
    {
        ASSERT_NEAR(mesh.uv1[i].x, 0.9f, 1e-6f);
        ASSERT_NEAR(mesh.uv1[i].y, 0.8f, 1e-6f);
        ASSERT_NEAR(mesh.uv1[3 + i].x, 0.3f, 1e-6f);
        ASSERT_NEAR(mesh.uv1[3 + i].y, 0.4f, 1e-6f);
    }
}

TEST(bake, grayscale_bump_becomes_a_normal_map)
{
    scene::Scene scene;
    const std::vector<uint8_t> gray = { 0, 0, 0, 255, 64, 64, 64, 255, 128, 128, 128, 255, 255, 255, 255, 255 };
    const std::vector<uint8_t> colored = { 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255 };
    const uint32_t gray_image = add_image(scene, decoded_image(scene::PixelFormat::RGBA8, 2, 2, gray));
    const uint32_t colored_image = add_image(scene, decoded_image(scene::PixelFormat::RGBA8, 2, 2, colored));

    scene::Material bump;
    bump.model = scene::ShadingModel::Phong;
    scene::Phong bump_phong;
    bump.bump_texture = texture_ref(add_texture(scene, gray_image));
    bump.bump_texture.scale = 2.0f;
    bump.phong = bump_phong;

    scene::Material chromatic;
    chromatic.model = scene::ShadingModel::Phong;
    scene::Phong chromatic_phong;
    chromatic.bump_texture = texture_ref(add_texture(scene, colored_image));
    chromatic.bump_texture.scale = 1.5f;
    chromatic.phong = chromatic_phong;

    // An explicit channel marks a height map even in a colored image, as MTL -imfchan does.
    scene::Material red_channel = chromatic;
    red_channel.bump_texture.channel = scene::Channel::R;

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, bump)),
                                       material_triangle(add_material(scene, chromatic)),
                                       material_triangle(add_material(scene, red_channel)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 4u);
    Texture colored_source;
    colored_source.width = 2;
    colored_source.height = 2;
    colored_source.pixels = colored;
    ASSERT_TRUE(
        texture_at(mesh, mesh.materials[3].normal_map).pixels == height_to_normal_map(colored_source, 'r', 1.5f).pixels
    );
    const Material &baked = mesh.materials[1];
    ASSERT_TRUE(baked.normal_map.tex >= 0);
    Texture source;
    source.width = 2;
    source.height = 2;
    source.pixels = gray;
    const Texture expected = height_to_normal_map(source, 'l', 2.0f);
    const Texture &normal = texture_at(mesh, baked.normal_map);
    ASSERT_EQ(normal.width, 2);
    ASSERT_EQ(normal.height, 2);
    ASSERT_TRUE(normal.pixels == expected.pixels);

    const Material &plain = mesh.materials[2];
    ASSERT_TRUE(plain.normal_map.tex >= 0);
    ASSERT_TRUE(texture_at(mesh, plain.normal_map).pixels == colored);
}

TEST(bake, face_colors_become_corner_colors)
{
    scene::Primitive primitive;
    primitive.vertices.positions = {
        { 0.0f, 0.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f },
        { 1.0f, 1.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f },
    };
    primitive.indices = { 0, 1, 2, 0, 2, 3 };
    primitive.faces.colors = { { 1.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f, 1.0f } };

    const Mesh mesh = bake_mesh(one_primitive_mesh(primitive), 60.0f);
    ASSERT_TRUE(mesh.has_vertex_colors);
    ASSERT_EQ(mesh.vertices.size(), 6u);
    ASSERT_EQ(mesh.triangles.size(), 2u);
    ASSERT_EQ(mesh.vertex_colors.size(), 6u);
    for (size_t i = 0; i < 3; i++)
    {
        expect_vec(mesh.vertex_colors[i], 1.0f, 0.0f, 0.0f);
        expect_vec(mesh.vertex_colors[3 + i], 0.0f, 0.0f, 1.0f);
    }
}

TEST(bake, polygon_face_colors_cover_their_triangles)
{
    scene::Primitive primitive;
    primitive.vertices.positions = {
        { 0.0f, 0.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f },
        { 1.0f, 1.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f },
    };
    primitive.indices = { 0, 1, 2, 0, 2, 3 };
    primitive.polygon_sizes = { 4 };
    primitive.faces.colors = { { 0.25f, 0.5f, 0.75f, 1.0f } };

    const Mesh mesh = bake_mesh(one_primitive_mesh(primitive), 60.0f);
    ASSERT_EQ(mesh.triangles.size(), 2u);
    ASSERT_EQ(mesh.vertex_colors.size(), 6u);
    for (const vec3 &color : mesh.vertex_colors)
    {
        expect_vec(color, 0.25f, 0.5f, 0.75f);
    }
}

TEST(bake, face_alpha_follows_the_vertex_alpha_rule)
{
    scene::Primitive primitive = triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } });
    primitive.faces.colors = { { 1.0f, 0.0f, 0.0f, 0.5f } };

    scene::Scene scene;
    const uint32_t mesh_index = add_mesh(scene, { primitive });
    add_root(scene, add_node(scene, mesh_index));
    check_valid(scene);

    Mesh mesh;
    std::vector<vec3> authored_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, mesh, authored_tangents));
    ASSERT_TRUE(mesh.has_vertex_alpha);
    ASSERT_EQ(mesh.vertex_alpha.size(), 3u);
    for (const float alpha : mesh.vertex_alpha)
    {
        ASSERT_NEAR(alpha, 0.5f, 1e-6f);
    }

    scene.materials.emplace_back();
    scene.materials[0].alpha_mode = scene::AlphaMode::Opaque;
    scene.meshes[mesh_index].primitives[0].material = 0;
    check_valid(scene);

    Mesh opaque;
    std::vector<vec3> opaque_tangents;
    ASSERT_TRUE(bake_legacy_mesh(scene, BakeOptions{}, opaque, opaque_tangents));
    ASSERT_TRUE(!opaque.has_vertex_alpha);
    ASSERT_TRUE(opaque.vertex_alpha.empty());
}

TEST(bake, vertex_colors_win_over_face_colors)
{
    scene::Primitive primitive =
        triangle({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } }, up_normals(3));
    scene::ColorSet colors;
    colors.values = { { 0.0f, 1.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 0.0f, 1.0f } };
    primitive.vertices.colors.push_back(colors);
    primitive.faces.colors = { { 1.0f, 0.0f, 0.0f, 1.0f } };

    const Mesh mesh = bake_mesh(one_primitive_mesh(primitive), 60.0f);
    ASSERT_EQ(mesh.vertices.size(), 3u);
    ASSERT_EQ(mesh.vertex_colors.size(), 3u);
    for (const vec3 &color : mesh.vertex_colors)
    {
        expect_vec(color, 0.0f, 1.0f, 0.0f);
    }
}

TEST(bake, generated_normals_still_smooth_across_split_corners)
{
    scene::Primitive primitive = folded_primitive();
    primitive.faces.colors = { { 1.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f, 1.0f } };

    const vec3 average = folded_average();
    const Mesh smooth = bake_mesh(one_primitive_mesh(primitive), 180.0f);
    ASSERT_EQ(smooth.vertices.size(), 6u);
    expect_vec(smooth.vertices[0].normal, average.x, average.y, average.z);
    expect_vec(smooth.vertices[1].normal, average.x, average.y, average.z);
    expect_vec(smooth.vertices[2].normal, 0.0f, 0.0f, 1.0f);
    expect_vec(smooth.vertices[3].normal, average.x, average.y, average.z);
    expect_vec(smooth.vertices[4].normal, average.x, average.y, average.z);
    expect_vec(smooth.vertices[5].normal, 0.0f, -1.0f, 0.0f);
}

TEST(bake, separate_maps_pack_into_metallic_roughness)
{
    scene::Scene scene;
    const uint32_t roughness = add_image(
        scene,
        decoded_image(scene::PixelFormat::RGBA8, 2, 2, { 10, 0, 0, 255, 20, 0, 0, 255, 30, 0, 0, 255, 40, 0, 0, 255 })
    );
    const uint32_t metallic = add_image(
        scene,
        decoded_image(scene::PixelFormat::RGBA8, 2, 2, { 50, 0, 0, 255, 60, 0, 0, 255, 70, 0, 0, 255, 80, 0, 0, 255 })
    );

    scene::Material source;
    source.roughness_texture = texture_ref(add_texture(scene, roughness));
    source.metallic_texture = texture_ref(add_texture(scene, metallic));
    add_root(scene, add_node(scene, add_mesh(scene, { material_triangle(add_material(scene, source)) })));

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 2u);
    const Texture &packed = texture_at(mesh, mesh.materials[1].mr_map);
    ASSERT_EQ(packed.width, 2);
    ASSERT_EQ(packed.height, 2);
    const std::vector<uint8_t> expected = {
        0, 10, 50, 255, 0, 20, 60, 255, 0, 30, 70, 255, 0, 40, 80, 255,
    };
    ASSERT_TRUE(packed.pixels == expected);
}

TEST(bake, one_separate_map_leaves_the_other_channel_full)
{
    scene::Scene scene;
    scene::Material source;
    source.roughness_texture = texture_ref(add_texture(scene, add_image(scene, rgba8_image(10, 0, 0))));
    add_root(scene, add_node(scene, add_mesh(scene, { material_triangle(add_material(scene, source)) })));

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 2u);
    const Texture &packed = texture_at(mesh, mesh.materials[1].mr_map);
    const std::vector<uint8_t> expected = { 0, 10, 255, 255 };
    ASSERT_TRUE(packed.pixels == expected);
}

TEST(bake, different_sizes_line_up_by_nearest_texel)
{
    scene::Scene scene;
    const uint32_t roughness = add_image(
        scene, decoded_image(scene::PixelFormat::RGBA8, 4, 4, std::vector<uint8_t>(static_cast<size_t>(4) * 4 * 4, 200))
    );
    const uint32_t metallic = add_image(
        scene,
        decoded_image(scene::PixelFormat::RGBA8, 2, 2, { 1, 0, 0, 255, 2, 0, 0, 255, 3, 0, 0, 255, 4, 0, 0, 255 })
    );

    scene::Material source;
    source.roughness_texture = texture_ref(add_texture(scene, roughness));
    source.metallic_texture = texture_ref(add_texture(scene, metallic));
    add_root(scene, add_node(scene, add_mesh(scene, { material_triangle(add_material(scene, source)) })));

    const Mesh mesh = bake_scene(scene);
    const Texture &packed = texture_at(mesh, mesh.materials[1].mr_map);
    ASSERT_EQ(packed.width, 4);
    ASSERT_EQ(packed.height, 4);
    for (size_t y = 0; y < 4; y++)
    {
        for (size_t x = 0; x < 4; x++)
        {
            const size_t texel = ((y * 4) + x) * 4;
            ASSERT_EQ(packed.pixels[texel + 1], uint8_t{ 200 });
            ASSERT_EQ(packed.pixels[texel + 2], static_cast<uint8_t>(((y / 2) * 2) + (x / 2) + 1));
        }
    }
}

TEST(bake, channels_select_the_source)
{
    scene::Scene scene;
    scene::Material blue_channel;
    blue_channel.metallic_texture = texture_ref(add_texture(scene, add_image(scene, rgba8_image(1, 2, 3, 4))));
    blue_channel.metallic_texture.channel = scene::Channel::B;

    scene::Material luminance;
    luminance.metallic_texture = texture_ref(add_texture(scene, add_image(scene, rgba8_image(100, 150, 200, 255))));
    luminance.metallic_texture.channel = scene::Channel::Luminance;

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, blue_channel)),
                                       material_triangle(add_material(scene, luminance)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 3u);
    const Texture &blue_packed = texture_at(mesh, mesh.materials[1].mr_map);
    ASSERT_EQ(blue_packed.pixels[1], uint8_t{ 255 });
    ASSERT_EQ(blue_packed.pixels[2], uint8_t{ 3 });
    const int expected = ((299 * 100) + (587 * 150) + (114 * 200) + 500) / 1000;
    ASSERT_EQ(texture_at(mesh, mesh.materials[2].mr_map).pixels[2], static_cast<uint8_t>(expected));
}

TEST(bake, packed_texture_wins)
{
    scene::Scene scene;
    const uint32_t separate = add_image(scene, rgba8_image(9, 0, 0));
    scene::Material source;
    source.metallic_roughness_texture = texture_ref(add_texture(scene, add_image(scene, rgba8_image(5, 6, 7, 8))));
    source.roughness_texture = texture_ref(add_texture(scene, separate));
    source.metallic_texture = texture_ref(add_texture(scene, separate));
    add_root(scene, add_node(scene, add_mesh(scene, { material_triangle(add_material(scene, source)) })));

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 2u);
    const Texture &packed = texture_at(mesh, mesh.materials[1].mr_map);
    const std::vector<uint8_t> expected = { 5, 6, 7, 8 };
    ASSERT_TRUE(packed.pixels == expected);
    ASSERT_EQ(mesh.textures.size(), 1u);
}

TEST(bake, packed_textures_are_cached)
{
    scene::Scene scene;
    const uint32_t roughness_texture = add_texture(scene, add_image(scene, rgba8_image(10, 0, 0)));
    const uint32_t metallic_texture = add_texture(scene, add_image(scene, rgba8_image(20, 0, 0)));

    scene::Material shared;
    shared.roughness_texture = texture_ref(roughness_texture);
    shared.metallic_texture = texture_ref(metallic_texture);
    scene::Material copy = shared;

    add_root(
        scene, add_node(
                   scene, add_mesh(
                              scene, { material_triangle(add_material(scene, shared)),
                                       material_triangle(add_material(scene, copy)) }
                          )
               )
    );

    const Mesh mesh = bake_scene(scene);
    ASSERT_EQ(mesh.materials.size(), 3u);
    ASSERT_TRUE(mesh.materials[1].mr_map.tex >= 0);
    ASSERT_EQ(mesh.materials[1].mr_map.tex, mesh.materials[2].mr_map.tex);
    ASSERT_EQ(mesh.textures.size(), 1u);
}
