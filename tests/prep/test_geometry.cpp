#include "tests/test.h"

#include "src/import/import.h"
#include "src/import/triangulate.h"
#include "src/math/bounds.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/geometry.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/attributes.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include "meshoptimizer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
    scene::Scene scene_of(std::vector<scene::Primitive> primitives)
    {
        scene::Scene s;
        scene::Mesh mesh;
        mesh.primitives = std::move(primitives);
        s.meshes.push_back(std::move(mesh));
        return s;
    }

    prep::GeometryResult prepare(
        const scene::Scene &s,
        float angle = 60.0f,
        platform::ThreadPool *pool = nullptr,
        uint32_t max_elements = prep::MAX_PRIMITIVE_ELEMENTS
    )
    {
        const prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
        prep::GeometryOptions options;
        options.smooth_angle_degrees = angle;
        return prep::detail::prepare_geometry(s, materials, options, pool, nullptr, max_elements);
    }

    prep::PreparedPrimitive only(const prep::GeometryResult &result)
    {
        ASSERT_EQ(result.meshes.size(), size_t{ 1 });
        ASSERT_EQ(result.meshes[0].primitives.size(), size_t{ 1 });
        return result.meshes[0].primitives[0];
    }

    // The wireframe's edges as vertex pairs in corner order, from the owner bits of the masks.
    std::vector<uint32_t> wire_edges(const prep::PreparedPrimitive &p)
    {
        std::vector<uint32_t> out;
        for (size_t c = 0; c < p.indices.size(); ++c)
        {
            if (((static_cast<unsigned>(p.edge_masks[c / 3]) >> ((c % 3) + 3)) & 1U) != 0)
            {
                out.push_back(p.indices[c]);
                out.push_back(p.indices[c % 3 == 2 ? c - 2 : c + 1]);
            }
        }
        return out;
    }

    void expect_near(const vec3 &a, const vec3 &b, float eps = 1e-5f)
    {
        ASSERT_NEAR(a.x, b.x, eps);
        ASSERT_NEAR(a.y, b.y, eps);
        ASSERT_NEAR(a.z, b.z, eps);
    }

    bool same_point(const vec3 &a, const vec3 &b)
    {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    // The index of `p` in `positions`; the fixtures give every point its own position.
    uint32_t find_point(const std::vector<vec3> &positions, const vec3 &p)
    {
        for (size_t i = 0; i < positions.size(); ++i)
        {
            if (same_point(positions[i], p))
            {
                return static_cast<uint32_t>(i);
            }
        }
        ASSERT_FAIL("point not found");
    }

    void check_invariants(const prep::PreparedPrimitive &p)
    {
        const size_t n = p.positions.size();
        const auto sized = [n](size_t size) { return size == 0 || size == n; };
        ASSERT_TRUE(sized(p.normals.size()));
        ASSERT_TRUE(sized(p.tangents.size()));
        ASSERT_TRUE(sized(p.colors.size()));
        for (const std::vector<vec2> &set : p.uvs)
        {
            ASSERT_TRUE(sized(set.size()));
        }
        for (const scene::JointSet &set : p.joints)
        {
            ASSERT_EQ(set.joints.size(), n);
            ASSERT_EQ(set.weights.size(), n);
        }
        for (const uint32_t i : p.indices)
        {
            ASSERT_TRUE(i < n);
        }
        if (p.topology == scene::Topology::Triangles)
        {
            ASSERT_EQ(p.edge_masks.size(), p.indices.size() / 3);
            // A corner owns only an edge of the source polygon.
            for (const uint8_t mask : p.edge_masks)
            {
                const unsigned bits = mask;
                ASSERT_EQ((bits >> 3U) & ~bits & 7U, 0U);
            }
            const std::vector<uint32_t> edges = wire_edges(p);
            std::set<std::pair<uint32_t, uint32_t>> seen;
            for (size_t e = 0; e < edges.size(); e += 2)
            {
                const auto key = std::minmax(edges[e], edges[e + 1]);
                ASSERT_TRUE(seen.insert(key).second);
            }
        }
        for (const vec3 &normal : p.normals)
        {
            ASSERT_TRUE(std::isfinite(normal.x) && std::isfinite(normal.y) && std::isfinite(normal.z));
        }
        for (const vec4 &t : p.tangents)
        {
            ASSERT_TRUE(std::isfinite(t.x) && std::isfinite(t.y) && std::isfinite(t.z));
            ASSERT_TRUE(t.w == 1.0f || t.w == -1.0f);
        }
    }

    vec3 face_normal(const prep::PreparedPrimitive &p, size_t triangle)
    {
        const vec3 &a = p.positions[p.indices[triangle * 3]];
        const vec3 &b = p.positions[p.indices[(triangle * 3) + 1]];
        const vec3 &c = p.positions[p.indices[(triangle * 3) + 2]];
        return normalize(cross(b - a, c - a));
    }

    // A cube of side 2 around the origin, six quads wound counter-clockwise from outside, each
    // split into two triangles.
    scene::Primitive cube()
    {
        scene::Primitive p;
        p.vertices.positions = { { -1, -1, -1 }, { 1, -1, -1 }, { 1, 1, -1 }, { -1, 1, -1 },
                                 { -1, -1, 1 },  { 1, -1, 1 },  { 1, 1, 1 },  { -1, 1, 1 } };
        const std::array<std::array<uint32_t, 4>, 6> quads = {
            { { 4, 5, 6, 7 }, { 0, 3, 2, 1 }, { 1, 2, 6, 5 }, { 0, 4, 7, 3 }, { 3, 7, 6, 2 }, { 0, 1, 5, 4 } }
        };
        for (const auto &q : quads)
        {
            p.indices.insert(p.indices.end(), { q[0], q[1], q[2], q[0], q[2], q[3] });
            p.polygon_sizes.push_back(4);
        }
        return p;
    }

    // Two triangles sharing the edge from vertex 1 to vertex 2, folded by about 16 degrees.
    scene::Primitive fold()
    {
        scene::Primitive p;
        p.vertices.positions = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 }, { 1, 1, 0.2f } };
        p.indices = { 0, 1, 2, 1, 3, 2 };
        return p;
    }

    // A grid of n by n unit quads in the XY plane, listed in a scrambled order so the cache
    // optimizer has to move them.
    scene::Primitive grid(uint32_t n)
    {
        scene::Primitive p;
        for (uint32_t y = 0; y <= n; ++y)
        {
            for (uint32_t x = 0; x <= n; ++x)
            {
                p.vertices.positions.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.0f);
            }
        }
        const uint32_t quads = n * n;
        for (uint32_t k = 0; k < quads; ++k)
        {
            const uint32_t q = (k * 7919u) % quads;
            const uint32_t x = q % n;
            const uint32_t y = q / n;
            const uint32_t a = (y * (n + 1)) + x;
            const uint32_t b = a + 1;
            const uint32_t c = b + n + 1;
            const uint32_t d = a + n + 1;
            p.indices.insert(p.indices.end(), { a, b, c, a, c, d });
            p.polygon_sizes.push_back(4);
        }
        return p;
    }

    uint32_t add_texture(scene::Scene &s)
    {
        scene::Image image;
        image.source_channels = scene::SourceChannels::RGBA;
        scene::ImageLevel level;
        level.width = 1;
        level.height = 1;
        level.pixels = { 128, 128, 255, 255 };
        image.levels.push_back(std::move(level));
        s.images.push_back(std::move(image));
        scene::Texture texture;
        texture.image = static_cast<uint32_t>(s.images.size() - 1);
        s.textures.push_back(texture);
        return static_cast<uint32_t>(s.textures.size() - 1);
    }

    scene::TextureRef ref(uint32_t texture, uint32_t uv_set = 0, const std::string &name = "")
    {
        scene::TextureRef r;
        r.texture = texture;
        r.uv_set = uv_set;
        r.uv_set_name = name;
        return r;
    }

    // A unit quad at height z with one UV set: u runs along +x, or along -x when mirrored.
    void add_quad(scene::Primitive &p, float z, bool mirrored)
    {
        const auto base = static_cast<uint32_t>(p.vertices.positions.size());
        const std::array<vec3, 4> corners = { vec3{ 0, 0, z }, vec3{ 1, 0, z }, vec3{ 1, 1, z }, vec3{ 0, 1, z } };
        if (p.vertices.uvs.empty())
        {
            p.vertices.uvs.emplace_back();
        }
        for (const vec3 &c : corners)
        {
            p.vertices.positions.push_back(c);
            p.vertices.normals.emplace_back(0.0f, 0.0f, 1.0f);
            p.vertices.uvs[0].values.emplace_back(mirrored ? 1.0f - c.x : c.x, c.y);
        }
        p.indices.insert(p.indices.end(), { base, base + 1, base + 2, base, base + 2, base + 3 });
    }

    template <class T> bool same_bits(const std::vector<T> &a, const std::vector<T> &b)
    {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }

    bool same_primitive(const prep::PreparedPrimitive &a, const prep::PreparedPrimitive &b)
    {
        if (a.uvs.size() != b.uvs.size() || a.targets.size() != b.targets.size() || a.joints.size() != b.joints.size())
        {
            return false;
        }
        for (size_t i = 0; i < a.uvs.size(); ++i)
        {
            if (!same_bits(a.uvs[i], b.uvs[i]))
            {
                return false;
            }
        }
        return a.topology == b.topology && same_bits(a.positions, b.positions) && same_bits(a.normals, b.normals) &&
               same_bits(a.tangents, b.tangents) && same_bits(a.colors, b.colors) && a.indices == b.indices &&
               a.edge_masks == b.edge_masks && a.material == b.material && a.variant_materials == b.variant_materials &&
               a.source_primitive == b.source_primitive && a.closure == b.closure && a.checker_uv == b.checker_uv &&
               a.bounds.min == b.bounds.min && a.bounds.max == b.bounds.max && a.bounds.empty == b.bounds.empty;
    }

    scene::Scene import_ok(const std::string &path)
    {
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + path + " failed: " + result.error);
        }
        return std::move(result.scene);
    }
} // namespace

TEST(prep_geometry, cube_normals_by_angle)
{
    const scene::Scene s = scene_of({ cube() });

    const prep::PreparedPrimitive &flat = only(prepare(s, 60.0f));
    check_invariants(flat);
    ASSERT_EQ(flat.positions.size(), size_t{ 24 });
    ASSERT_EQ(flat.normals.size(), size_t{ 24 });
    for (size_t t = 0; t < flat.indices.size() / 3; ++t)
    {
        for (size_t k = 0; k < 3; ++k)
        {
            expect_near(flat.normals[flat.indices[(t * 3) + k]], face_normal(flat, t));
        }
    }

    const prep::PreparedPrimitive &smooth = only(prepare(s, 180.0f));
    check_invariants(smooth);
    ASSERT_EQ(smooth.positions.size(), size_t{ 8 });
    for (size_t v = 0; v < 8; ++v)
    {
        expect_near(smooth.normals[v], normalize(smooth.positions[v]));
    }

    // 12 cube edges either way: the quad diagonals are not edges, and the 24 split vertices
    // weld back to 8 points.
    ASSERT_EQ(wire_edges(flat).size(), size_t{ 24 });
    ASSERT_EQ(wire_edges(smooth).size(), size_t{ 24 });
}

TEST(prep_geometry, smoothing_groups_separate_faces)
{
    // The fold's faces are 16 degrees apart, so the angle rule alone joins them: four vertices
    // when they smooth together, six when they do not.
    const auto vertices = [](std::vector<uint32_t> groups, scene::SmoothingKind kind)
    {
        scene::Primitive p = fold();
        p.faces.smoothing_groups = std::move(groups);
        p.faces.smoothing_kind = kind;
        return only(prepare(scene_of({ p }))).positions.size();
    };
    using enum scene::SmoothingKind;
    ASSERT_EQ(vertices({}, Ids), size_t{ 4 });
    ASSERT_EQ(vertices({ 1, 1 }, Ids), size_t{ 4 });
    ASSERT_EQ(vertices({ 1, 2 }, Ids), size_t{ 6 });
    ASSERT_EQ(vertices({ 0, 0 }, Ids), size_t{ 6 });
    ASSERT_EQ(vertices({ 1, 3 }, Masks), size_t{ 4 });
    ASSERT_EQ(vertices({ 1, 2 }, Masks), size_t{ 6 });
    ASSERT_EQ(vertices({ 0, 0 }, Masks), size_t{ 6 });
    // Groups never join what the angle separates.
    scene::Primitive steep = fold();
    steep.vertices.positions[3].z = 2.0f;
    steep.faces.smoothing_groups = { 1, 1 };
    ASSERT_EQ(only(prepare(scene_of({ steep }))).positions.size(), size_t{ 6 });
}

TEST(prep_geometry, uv_seam_keeps_smoothing)
{
    // The second triangle uses its own copies of the shared vertices, with other UVs.
    scene::Primitive p = fold();
    p.vertices.positions.push_back(p.vertices.positions[1]);
    p.vertices.positions.push_back(p.vertices.positions[2]);
    p.vertices.uvs.push_back({ "", { { 0, 0 }, { 1, 0 }, { 0, 1 }, { 1, 1 }, { 5, 5 }, { 6, 6 } } });
    p.indices = { 0, 1, 2, 4, 3, 5 };
    const vec3 n1 = cross(vec3{ 1, 0, 0 }, vec3{ 0, 1, 0 });
    const vec3 n2 = cross(vec3{ 0, 1, 0.2f }, vec3{ -1, 1, 0 });
    const vec3 smooth = normalize(n1 + n2);

    const prep::PreparedPrimitive &out = only(prepare(scene_of({ p })));
    ASSERT_EQ(out.positions.size(), size_t{ 6 });
    for (size_t o = 0; o < out.positions.size(); ++o)
    {
        const vec3 &pos = out.positions[o];
        const bool shared = same_point(pos, { 1, 0, 0 }) || same_point(pos, { 0, 1, 0 });
        if (shared)
        {
            expect_near(out.normals[o], smooth);
        }
    }
    // One edge list entry for the seam edge: three edges per triangle, one shared.
    ASSERT_EQ(wire_edges(out).size(), size_t{ 10 });

    // Distinct source positions are distinct points even at the same coordinates.
    p.vertices.source_position = { 0, 1, 2, 3, 4, 5 };
    const prep::PreparedPrimitive &apart = only(prepare(scene_of({ p })));
    for (size_t o = 0; o < apart.positions.size(); ++o)
    {
        const vec3 &pos = apart.positions[o];
        if (same_point(pos, { 1, 0, 0 }) || same_point(pos, { 0, 1, 0 }))
        {
            ASSERT_TRUE(
                std::fabs(apart.normals[o].x - smooth.x) > 1e-3f || std::fabs(apart.normals[o].y - smooth.y) > 1e-3f
            );
        }
    }
    ASSERT_EQ(wire_edges(apart).size(), size_t{ 12 });
}

TEST(prep_geometry, area_weighting)
{
    scene::Primitive p;
    p.vertices.positions = { { 0, 0, 0 }, { 10, 0, 0 }, { 0, 10, 0 }, { -1, 0, 0 }, { 0, -1, 0.3f } };
    p.indices = { 0, 1, 2, 0, 3, 4 };
    const vec3 large = cross(vec3{ 10, 0, 0 }, vec3{ 0, 10, 0 });
    const vec3 small = cross(vec3{ -1, 0, 0 }, vec3{ 0, -1, 0.3f });
    const prep::PreparedPrimitive &out = only(prepare(scene_of({ p })));
    const uint32_t origin = find_point(out.positions, { 0, 0, 0 });
    expect_near(out.normals[origin], normalize(large + small), 1e-6f);
    // Not the unweighted average of the two directions.
    const vec3 unweighted = normalize(normalize(large) + normalize(small));
    ASSERT_TRUE(std::fabs(out.normals[origin].y - unweighted.y) > 0.1f);
}

TEST(prep_geometry, stl_face_normals_on_flat_faces)
{
    scene::Primitive p;
    // Triangle 0 alone, triangle 1 alone with a zero face normal, triangles 2 and 3 a coplanar
    // pair that smooths together.
    p.vertices.positions = { { 0, 0, 0 }, { 1, 0, 0 },  { 0, 1, 0 },  { 5, 0, 0 },  { 6, 0, 0 },
                             { 5, 1, 0 }, { 10, 0, 0 }, { 11, 0, 0 }, { 10, 1, 0 }, { 11, 1, 0 } };
    p.indices = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 9, 8 };
    p.faces.normals = { { 1.2f, 0, 1.6f }, { 0, 0, 0 }, { 1, 0, 0 }, { 1, 0, 0 } };
    const prep::PreparedPrimitive &out = only(prepare(scene_of({ p })));
    check_invariants(out);
    for (size_t o = 0; o < out.positions.size(); ++o)
    {
        const vec3 expected = out.positions[o].x < 2.0f ? vec3{ 0.6f, 0.0f, 0.8f } : vec3{ 0.0f, 0.0f, 1.0f };
        expect_near(out.normals[o], expected);
    }
}

// The smallest float has no finite reciprocal, so scaling an area normal that short needs care.
TEST(prep_geometry, subnormal_face_areas_give_finite_normals)
{
    constexpr float smallest = std::numeric_limits<float>::denorm_min();
    scene::Primitive p;
    p.vertices.positions = {
        { 0, 0, 0 }, { smallest, 0, 0 }, { 0, 1, 0 }, { 0, 0, 0 }, { 0, 1, 0 }, { 0, 0, smallest }
    };
    const prep::PreparedPrimitive &out = only(prepare(scene_of({ p })));
    ASSERT_EQ(out.normals.size(), out.positions.size());
    ASSERT_TRUE(!out.normals.empty());
    for (const vec3 &n : out.normals)
    {
        ASSERT_TRUE(std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z));
    }
}

TEST(prep_geometry, tangents_for_normal_mapped_primitives)
{
    scene::Scene s;
    const uint32_t tex = add_texture(s);
    scene::Material plain;
    scene::Material mapped;
    mapped.normal_texture = ref(tex);
    s.materials = { plain, mapped };
    s.variants = { "mapped" };

    scene::Primitive base;
    add_quad(base, 0.0f, false);
    base.material = 0;

    scene::Primitive direct = base;
    direct.material = 1;

    scene::Primitive variant = base;
    variant.variants.push_back({ 1, { 0 } });

    scene::Primitive authored = direct;
    authored.vertices.tangents.assign(4, vec4{ 0.0f, 1.0f, 0.0f, -1.0f });

    scene::Primitive mirrored;
    add_quad(mirrored, 0.0f, false);
    add_quad(mirrored, 1.0f, true);
    mirrored.material = 1;

    scene::Mesh mesh;
    mesh.primitives = { base, direct, variant, authored, mirrored };
    s.meshes.push_back(mesh);
    const prep::GeometryResult result = prepare(s);
    const std::vector<prep::PreparedPrimitive> &out = result.meshes.at(0).primitives;
    for (const prep::PreparedPrimitive &p : out)
    {
        check_invariants(p);
    }
    ASSERT_TRUE(out[0].tangents.empty());
    ASSERT_EQ(out[0].material, uint32_t{ 1 });
    ASSERT_TRUE(out[0].variant_materials == std::vector<uint32_t>{ scene::NONE });
    ASSERT_EQ(out[1].tangents.size(), size_t{ 4 });
    ASSERT_EQ(out[2].tangents.size(), size_t{ 4 });
    ASSERT_TRUE(out[2].variant_materials == std::vector<uint32_t>{ 2 });
    for (const vec4 &t : out[3].tangents)
    {
        expect_near(t.xyz(), { 0.0f, 1.0f, 0.0f });
        ASSERT_EQ(t.w, -1.0f);
    }
    // u along +x gives +x with w = 1; mirrored u runs along -x and flips the handedness so the
    // bitangent still points along +v.
    const prep::PreparedPrimitive &m = out[4];
    ASSERT_EQ(m.tangents.size(), size_t{ 8 });
    for (size_t o = 0; o < m.positions.size(); ++o)
    {
        const vec4 &t = m.tangents[o];
        const bool flipped = m.positions[o].z == 1.0f;
        expect_near(t.xyz(), { flipped ? -1.0f : 1.0f, 0.0f, 0.0f });
        ASSERT_EQ(t.w, flipped ? -1.0f : 1.0f);
        const vec3 bitangent = cross(m.normals[o], t.xyz()) * t.w;
        expect_near(bitangent, { 0.0f, 1.0f, 0.0f });
    }
}

// Normal maps read the file's normals and tangents at unit length, whatever length it stores.
TEST(prep_geometry, normal_mapped_directions_are_unit)
{
    scene::Scene s;
    scene::Material mapped;
    mapped.normal_texture = ref(add_texture(s), 0);
    s.materials = { mapped, scene::Material{} };
    scene::Primitive quad;
    add_quad(quad, 0.0f, false);
    quad.vertices.normals = { { 0.0f, 0.0f, 3.0f }, { 0.0f, 3.0f, 4.0f }, { 0.0f, 0.0f, 0.5f }, {} };
    quad.vertices.tangents = {
        { 0.25f, 0.0f, 0.0f, -1.0f }, { 2.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f, 1.0f }, { 3.0f, 4.0f, 0.0f, 1.0f }
    };
    quad.material = 0;
    s.meshes = { scene::Mesh{ .primitives = { quad } } };
    const prep::GeometryResult built = prepare(s);
    const prep::PreparedPrimitive &p = only(built);
    const std::array<vec3, 4> normals = { { { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.6f, 0.8f }, { 0.0f, 0.0f, 1.0f }, {} } };
    const std::array<vec3, 4> tangents = { { { 1.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, {}, { 0.6f, 0.8f, 0.0f } } };
    for (size_t i = 0; i < 4; ++i)
    {
        expect_near(p.normals.at(i), normals.at(i));
        expect_near(p.tangents.at(i).xyz(), tangents.at(i));
    }
    ASSERT_EQ(p.tangents.at(0).w, -1.0f);
}

// The offsets of a morph target move with the base vectors they add to, here a normal of length 2 and a
// tangent of length 4, through a shape that lists its vertices and one that does not.
TEST(prep_geometry, morph_offsets_take_the_scale_of_unit_directions)
{
    scene::Scene s;
    scene::Material mapped;
    mapped.normal_texture = ref(add_texture(s), 0);
    s.materials = { mapped, scene::Material{} };
    scene::Primitive quad;
    add_quad(quad, 0.0f, false);
    quad.vertices.normals = { { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 2.0f }, {} };
    quad.vertices.tangents.assign(4, { 4.0f, 0.0f, 0.0f, 1.0f });
    scene::MorphShape every;
    every.normals.assign(4, { 2.0f, 0.0f, -2.0f });
    every.tangents.assign(4, { 0.0f, 2.0f, 0.0f });
    scene::MorphShape listed;
    listed.vertices = { 2 };
    listed.normals = { { 2.0f, 0.0f, -2.0f } };
    listed.tangents = { { 0.0f, 2.0f, 0.0f } };
    quad.targets.resize(2);
    quad.targets[0].shapes = { every };
    quad.targets[1].shapes = { listed };
    quad.material = 0;
    scene::Primitive plain = quad;
    plain.material = 1;
    s.meshes = { scene::Mesh{ .primitives = { quad } }, scene::Mesh{ .primitives = { plain } } };
    const prep::GeometryResult built = prepare(s);
    const prep::PreparedPrimitive &p = built.meshes.at(0).primitives.at(0);
    const scene::MorphShape &all = p.targets.at(0).shapes.at(0);
    const scene::MorphShape &one = p.targets.at(1).shapes.at(0);
    ASSERT_EQ(one.vertices.size(), size_t{ 1 });
    for (size_t i = 0; i < 4; ++i)
    {
        const bool twice = p.positions.at(i).x == 1.0f && p.positions.at(i).y == 1.0f;
        expect_near(all.normals.at(i), twice ? vec3{ 1.0f, 0.0f, -1.0f } : vec3{ 2.0f, 0.0f, -2.0f });
        expect_near(all.tangents.at(i), { 0.0f, 0.5f, 0.0f });
        ASSERT_EQ(twice, one.vertices[0] == i);
    }
    expect_near(one.normals.at(0), { 1.0f, 0.0f, -1.0f });
    expect_near(one.tangents.at(0), { 0.0f, 0.5f, 0.0f });
    // Without a normal map both keep the file's lengths.
    const prep::PreparedPrimitive &q = built.meshes.at(1).primitives.at(0);
    for (const vec3 &offset : q.targets.at(0).shapes.at(0).normals)
    {
        expect_near(offset, { 2.0f, 0.0f, -2.0f });
    }
}

// MikkTSpace projects onto the plane of the normal, which takes a unit one.
TEST(prep_geometry, tangents_built_from_normals_of_any_length)
{
    for (const float length : { 1.0f, 0.5f, 3.0f })
    {
        scene::Scene s;
        scene::Material mapped;
        mapped.normal_texture = ref(add_texture(s), 0);
        s.materials = { mapped };
        scene::Primitive quad;
        add_quad(quad, 0.0f, false);
        quad.vertices.normals.assign(4, vec3{ 0.6f, 0.0f, 0.8f } * length);
        quad.material = 0;
        s.meshes = { scene::Mesh{ .primitives = { quad } } };
        const prep::GeometryResult built = prepare(s);
        const prep::PreparedPrimitive &p = only(built);
        ASSERT_EQ(p.tangents.size(), size_t{ 4 });
        for (const vec4 &t : p.tangents)
        {
            expect_near(t.xyz(), { 0.8f, 0.0f, -0.6f });
        }
    }
}

// Tangents follow the UV set of the base's normal map, else the coat's. One set of tangents cannot serve
// two, which only matters where they are built here.
TEST(prep_geometry, tangents_follow_the_first_normal_map)
{
    scene::Scene s;
    const uint32_t tex = add_texture(s);
    const auto material = [tex](std::optional<uint32_t> base, std::optional<uint32_t> coat)
    {
        scene::Material m;
        m.clearcoat = scene::Clearcoat{ .factor = 1.0f };
        if (base)
        {
            m.normal_texture = ref(tex, *base);
        }
        if (coat)
        {
            m.clearcoat->normal_texture = ref(tex, *coat);
        }
        return m;
    };
    s.materials = { material({}, 1), material(0, 0), material(0, 1), material(1, 0), material(2, 1), material({}, {}) };
    scene::Primitive quad;
    add_quad(quad, 0.0f, false);
    // The second set's u runs along +y.
    scene::UvSet turned = quad.vertices.uvs.at(0);
    for (vec2 &uv : turned.values)
    {
        uv = { uv.y, -uv.x };
    }
    quad.vertices.uvs.push_back(turned);
    const auto prepared = [&](uint32_t with, bool authored)
    {
        scene::Primitive p = quad;
        p.material = with;
        if (authored)
        {
            p.vertices.tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
        }
        s.meshes = { scene::Mesh{ .primitives = { p } } };
        return prepare(s);
    };
    const std::vector<std::string> split = {
        "mesh #0: normal maps and anisotropies need different UV sets, tangents follow the first"
    };
    const vec3 x = { 1.0f, 0.0f, 0.0f };
    const vec3 y = { 0.0f, 1.0f, 0.0f };
    struct Expected
    {
        vec3 tangent;
        bool split = false;
    };
    const std::array<Expected, 4> expected = { { { y, false }, { x, false }, { x, true }, { y, true } } };
    for (uint32_t i = 0; i < expected.size(); ++i)
    {
        const prep::GeometryResult built = prepared(i, false);
        expect_near(only(built).tangents.at(0).xyz(), expected.at(i).tangent);
        ASSERT_TRUE(built.notes == (expected.at(i).split ? split : std::vector<std::string>{}));
        ASSERT_TRUE(prepared(i, true).notes.empty());
    }
    // The base's map reads a set the quad lacks, so the coat's gives the tangents.
    const prep::GeometryResult lacking = prepared(4, false);
    expect_near(only(lacking).tangents.at(0).xyz(), y);
    ASSERT_TRUE(
        lacking.notes == (std::vector<std::string>{ "mesh #0: a material reads a UV set the mesh does not have" })
    );
    ASSERT_TRUE(only(prepared(5, false)).tangents.empty());
}

// An anisotropy follows a normal map of any material the primitive can use, else its texture, else the first
// set. Tangents the file has stay, and a mesh without UVs gets none.
TEST(prep_geometry, tangents_for_anisotropy)
{
    scene::Scene s;
    const uint32_t tex = add_texture(s);
    scene::Material plain;
    plain.anisotropy = scene::Anisotropy{ .strength = 0.5f };
    scene::Material textured = plain;
    textured.anisotropy->texture = ref(tex, 1);
    scene::Material lacking = plain;
    lacking.anisotropy->texture = ref(tex, 2);
    scene::Material mapped;
    mapped.normal_texture = ref(tex, 0);
    scene::Material both = textured;
    both.normal_texture = ref(tex, 0);
    s.materials = { plain, textured, lacking, mapped, both };
    s.variants = { "mapped" };
    constexpr uint32_t PLAIN = 0;
    constexpr uint32_t TEXTURED = 1;
    constexpr uint32_t LACKING = 2;
    constexpr uint32_t MAPPED = 3;
    constexpr uint32_t BOTH = 4;

    scene::Primitive quad;
    add_quad(quad, 0.0f, false);
    // The second set's u runs along +y.
    scene::UvSet turned = quad.vertices.uvs.at(0);
    for (vec2 &uv : turned.values)
    {
        uv = { uv.y, -uv.x };
    }
    quad.vertices.uvs.push_back(turned);
    const auto prepared = [&s](scene::Primitive p, uint32_t with)
    {
        p.material = with;
        s.meshes = { scene::Mesh{ .primitives = { std::move(p) } } };
        return prepare(s);
    };
    const vec3 x = { 1.0f, 0.0f, 0.0f };
    const vec3 y = { 0.0f, 1.0f, 0.0f };
    const std::vector<std::string> silent;
    const std::vector<std::string> split = {
        "mesh #0: normal maps and anisotropies need different UV sets, tangents follow the first"
    };

    const prep::GeometryResult first = prepared(quad, PLAIN);
    expect_near(only(first).tangents.at(0).xyz(), x);
    ASSERT_TRUE(first.notes == silent);
    const prep::GeometryResult second = prepared(quad, TEXTURED);
    expect_near(only(second).tangents.at(0).xyz(), y);
    ASSERT_TRUE(second.notes == silent);
    const prep::GeometryResult normals_first = prepared(quad, BOTH);
    expect_near(only(normals_first).tangents.at(0).xyz(), x);
    ASSERT_TRUE(normals_first.notes == split);
    scene::Primitive switched = quad;
    switched.variants.push_back({ MAPPED, { 0 } });
    const prep::GeometryResult variant = prepared(switched, TEXTURED);
    expect_near(only(variant).tangents.at(0).xyz(), x);
    ASSERT_TRUE(variant.notes == split);

    scene::Primitive authored = quad;
    authored.vertices.tangents.assign(4, vec4{ 0.6f, 0.8f, 0.0f, 1.0f });
    const prep::GeometryResult kept = prepared(authored, BOTH);
    expect_near(only(kept).tangents.at(0).xyz(), { 0.6f, 0.8f, 0.0f });
    ASSERT_TRUE(kept.notes == silent);

    const prep::GeometryResult no_set = prepared(quad, LACKING);
    ASSERT_TRUE(only(no_set).tangents.empty());
    ASSERT_TRUE(
        no_set.notes ==
        (std::vector<std::string>{
            "mesh #0: a material reads a UV set the mesh does not have",
            "mesh #0: a normal map or an anisotropy needs a UV set the mesh does not have, no tangents" })
    );
    scene::Primitive bare = quad;
    bare.vertices.uvs.clear();
    const prep::GeometryResult round = prepared(bare, PLAIN);
    ASSERT_TRUE(only(round).tangents.empty());
    ASSERT_TRUE(
        round.notes ==
        (std::vector<std::string>{
            "mesh #0: a normal map or an anisotropy needs a UV set the mesh does not have, no tangents" })
    );
    for (const scene::Topology topology : { scene::Topology::Points, scene::Topology::Lines })
    {
        scene::Primitive thin = bare;
        thin.topology = topology;
        thin.vertices.normals.clear();
        thin.indices = { 0, 1 };
        const prep::GeometryResult result = prepared(thin, PLAIN);
        ASSERT_TRUE(only(result).tangents.empty());
        ASSERT_TRUE(result.notes == silent);
    }
}

TEST(prep_geometry, uv_sets_by_name_and_index)
{
    scene::Scene s;
    const uint32_t tex = add_texture(s);
    scene::Material m;
    m.base_color_texture = ref(tex, 0, "other");
    m.occlusion_texture = ref(tex, 1);
    m.emissive_texture = ref(tex, 5);
    s.materials = { m };

    scene::Primitive named;
    named.vertices.positions = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } };
    named.vertices.uvs = { { "main", { { 0, 0 }, { 0, 0 }, { 0, 0 } } },
                           { "detail", { { 1, 1 }, { 1, 1 }, { 1, 1 } } },
                           { "other", { { 2, 2 }, { 2, 2 }, { 2, 2 } } } };
    named.material = 0;
    scene::Primitive unnamed = named;
    for (scene::UvSet &set : unnamed.vertices.uvs)
    {
        set.name.clear();
    }
    s.meshes.push_back({});
    s.meshes[0].primitives = { named, unnamed };

    const prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
    const prep::GeometryResult result = prep::prepare_geometry(s, materials, {}, nullptr, nullptr);
    const prep::Material &material = materials.materials[1];
    const auto first_u = [](const prep::PreparedPrimitive &p, const prep::TextureSlot &slot)
    { return p.uvs.at(slot.uv_set).at(0).x; };
    const prep::PreparedPrimitive &a = result.meshes[0].primitives[0];
    const prep::PreparedPrimitive &b = result.meshes[0].primitives[1];
    // Three entries, all read; "main" is read by nothing and not prepared.
    ASSERT_EQ(a.uvs.size(), size_t{ 3 });
    ASSERT_EQ(first_u(a, material.base_color_texture), 2.0f);
    ASSERT_EQ(first_u(b, material.base_color_texture), 0.0f);
    ASSERT_EQ(first_u(a, material.occlusion_texture), 1.0f);
    ASSERT_TRUE(a.uvs.at(material.emissive_texture.uv_set).empty());
    // The UV checker shows the lowest set held: the occlusion's in one, the base color's in the other.
    ASSERT_EQ(a.checker_uv, material.occlusion_texture.uv_set);
    ASSERT_EQ(b.checker_uv, material.base_color_texture.uv_set);
    ASSERT_TRUE(
        result.notes == std::vector<std::string>{ "mesh #0: a material reads a UV set the mesh does not have" }
    );
}

// Every material a primitive can switch to finds its UV sets, whatever order its slots read them in.
// The primitive holds only the sets they read, and tangents follow the base's normal map.
TEST(prep_geometry, uv_sets_of_variant_materials)
{
    scene::Scene s;
    const uint32_t tex = add_texture(s);
    scene::Material both;
    both.normal_texture = ref(tex, 0);
    both.occlusion_texture = ref(tex, 1);
    scene::Material second;
    second.occlusion_texture = ref(tex, 1);
    scene::Material swapped;
    swapped.base_color_texture = ref(tex, 1);
    swapped.occlusion_texture = ref(tex, 0);
    // `second` comes first, so set 1 gets number 0.
    s.materials = { second, both, swapped };
    s.variants = { "second", "swapped" };

    scene::Primitive p;
    add_quad(p, 0.0f, false);
    p.vertices.uvs.push_back({ "", std::vector<vec2>(4, vec2{ 7.0f, 7.0f }) });
    p.vertices.uvs.push_back({ "", std::vector<vec2>(4, vec2{ 9.0f, 9.0f }) });
    p.material = 1;
    p.variants = { { 0, { 0 } }, { 2, { 1 } } };
    scene::Primitive bare = p;
    bare.material = scene::NONE;
    scene::Primitive alone = p;
    alone.material = 0;
    alone.variants.clear();
    s.meshes = { scene::Mesh{ .primitives = { p, bare, alone } } };

    prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
    const prep::GeometryResult result = prep::prepare_geometry(s, materials, {}, nullptr, nullptr);
    ASSERT_TRUE(result.notes.empty());
    const std::vector<prep::PreparedPrimitive> &out = result.meshes[0].primitives;
    for (size_t i = 0; i < 2; ++i)
    {
        const auto holds_first = [&](const prep::TextureSlot &slot)
        { return out[i].uvs.at(slot.uv_set).at(0).x <= 1.0f; };
        const auto holds_second = [&](const prep::TextureSlot &slot)
        { return out[i].uvs.at(slot.uv_set).at(0).x == 7.0f; };
        ASSERT_EQ(out[i].uvs.size(), size_t{ 2 });
        ASSERT_TRUE(holds_second(materials.materials[1].occlusion_texture));
        ASSERT_TRUE(holds_first(materials.materials[2].normal_texture));
        ASSERT_TRUE(holds_second(materials.materials[2].occlusion_texture));
        ASSERT_TRUE(holds_second(materials.materials[3].base_color_texture));
        ASSERT_TRUE(holds_first(materials.materials[3].occlusion_texture));
        ASSERT_EQ(out[i].checker_uv, uint32_t{ 1 });
    }
    expect_near(out[0].tangents.at(0).xyz(), { 1.0f, 0.0f, 0.0f });
    // The unlinked primitive reads set 1 alone.
    ASSERT_EQ(out[2].uvs.size(), size_t{ 1 });
    ASSERT_EQ(out[2].uvs[0].at(0).x, 7.0f);
    ASSERT_EQ(out[2].checker_uv, uint32_t{ 0 });

    // Numbers that disagree stop the load instead of drawing a wrong set.
    materials.uv_reads[1][0].set.index = 2;
    bool thrown = false;
    try
    {
        (void)prep::prepare_geometry(s, materials, {}, nullptr, nullptr);
    }
    catch (const std::logic_error &)
    {
        thrown = true;
    }
    ASSERT_TRUE(thrown);
}

TEST(prep_geometry, colors_from_faces_and_vertices)
{
    // Linear, so the face colors keep their values; normals given, so only colors split.
    scene::Primitive p = fold();
    p.vertices.normals.assign(4, vec3{ 0, 0, 1 });
    p.faces.colors = { { 1, 0, 0, 1 }, { 0, 0, 1, 1 } };
    p.faces.color_space = scene::ColorSpace::Linear;
    const prep::PreparedPrimitive &faces = only(prepare(scene_of({ p })));
    check_invariants(faces);
    ASSERT_EQ(faces.positions.size(), size_t{ 6 });
    for (size_t t = 0; t < 2; ++t)
    {
        const bool red = face_normal(faces, t).z > 0.999f;
        for (size_t k = 0; k < 3; ++k)
        {
            const prep::Color16 &c = faces.colors[faces.indices[(t * 3) + k]];
            ASSERT_EQ(c.r, red ? uint16_t{ 65535 } : uint16_t{ 0 });
            ASSERT_EQ(c.b, red ? uint16_t{ 0 } : uint16_t{ 65535 });
            ASSERT_EQ(c.a, uint16_t{ 65535 });
        }
    }

    // Vertex colors win and keep the vertices whole. sRGB and unknown spaces convert; alpha does
    // not; values round to the nearest step and clamp.
    const auto color_of = [&](const vec4 &value, scene::ColorSpace space)
    {
        scene::Primitive q = p;
        q.vertices.colors.push_back({ "", space, true, std::vector<vec4>(4, value) });
        const prep::PreparedPrimitive &out = only(prepare(scene_of({ q })));
        ASSERT_EQ(out.positions.size(), size_t{ 4 });
        return out.colors.at(0);
    };
    const prep::Color16 srgb = color_of({ 0.5f, 0.5f, 0.5f, 0.5f }, scene::ColorSpace::SRGB);
    ASSERT_EQ(srgb.r, uint16_t{ 14027 });
    ASSERT_EQ(srgb.a, uint16_t{ 32768 });
    ASSERT_EQ(color_of({ 0.5f, 0, 0, 1 }, scene::ColorSpace::Unknown).r, uint16_t{ 14027 });
    ASSERT_EQ(color_of({ 0.5f, 0, 0, 1 }, scene::ColorSpace::Linear).r, uint16_t{ 32768 });
    const prep::Color16 rounded =
        color_of({ 0.49f / 65535.0f, 0.51f / 65535.0f, 2.0f, -1.0f }, scene::ColorSpace::Linear);
    ASSERT_EQ(rounded.r, uint16_t{ 0 });
    ASSERT_EQ(rounded.g, uint16_t{ 1 });
    ASSERT_EQ(rounded.b, uint16_t{ 65535 });
    ASSERT_EQ(rounded.a, uint16_t{ 0 });
}

TEST(prep_geometry, edge_masks_follow_the_triangulator)
{
    // A quad, a concave pentagon and a triangle, triangulated by the importer's own
    // triangulator; each polygon sits at its own height so positions identify corners.
    const std::vector<std::vector<vec3>> polygons = {
        { { 0, 0, 0 }, { 1, 0, 0 }, { 1, 1, 0 }, { 0, 1, 0 } },
        { { 0, 0, 1 }, { 4, 0, 1 }, { 4, 4, 1 }, { 2, 1, 1 }, { 0, 4, 1 } },
        { { 0, 0, 2 }, { 1, 0, 2 }, { 0, 1, 2 } },
    };
    scene::Primitive p;
    importer::PolygonTriangulator triangulator;
    std::map<std::pair<float, float>, std::pair<size_t, size_t>> corner_of[3];
    for (size_t k = 0; k < polygons.size(); ++k)
    {
        const auto base = static_cast<uint32_t>(p.vertices.positions.size());
        std::vector<uint32_t> triangles;
        triangulator.triangulate(polygons[k].data(), polygons[k].size(), triangles);
        for (const uint32_t corner : triangles)
        {
            p.indices.push_back(base + corner);
        }
        for (size_t c = 0; c < polygons[k].size(); ++c)
        {
            p.vertices.positions.push_back(polygons[k][c]);
            corner_of[k][{ polygons[k][c].x, polygons[k][c].y }] = { k, c };
        }
        p.polygon_sizes.push_back(static_cast<uint32_t>(polygons[k].size()));
    }
    const prep::PreparedPrimitive &out = only(prepare(scene_of({ p })));
    check_invariants(out);
    std::array<size_t, 3> outline = {};
    for (size_t t = 0; t < out.edge_masks.size(); ++t)
    {
        for (size_t i = 0; i < 3; ++i)
        {
            const vec3 &a = out.positions[out.indices[(t * 3) + i]];
            const vec3 &b = out.positions[out.indices[(t * 3) + ((i + 1) % 3)]];
            const auto k = static_cast<size_t>(a.z);
            const size_t n = polygons[k].size();
            const size_t ca = corner_of[k].at({ a.x, a.y }).second;
            const size_t cb = corner_of[k].at({ b.x, b.y }).second;
            const bool consecutive = (ca + 1) % n == cb || (cb + 1) % n == ca;
            ASSERT_EQ((static_cast<unsigned>(out.edge_masks[t]) >> i) & 1u, consecutive ? 1u : 0u);
            outline[k] += consecutive ? 1 : 0;
        }
    }
    ASSERT_TRUE(outline == (std::array<size_t, 3>{ 4, 5, 3 }));
    ASSERT_EQ(wire_edges(out).size(), size_t{ 24 });

    // Without polygon sizes every triangle edge is real.
    p.polygon_sizes.clear();
    const prep::PreparedPrimitive &raw = only(prepare(scene_of({ p })));
    for (const uint8_t mask : raw.edge_masks)
    {
        ASSERT_EQ(static_cast<unsigned>(mask) & 7U, 7U);
    }
}

TEST(prep_geometry, cache_order_keeps_masks_with_triangles)
{
    const scene::Scene s = scene_of({ grid(24) });
    const prep::PreparedPrimitive &out = only(prepare(s));
    check_invariants(out);
    // The scrambled input order must have changed, or the test proves nothing.
    bool moved = false;
    const scene::Primitive &in = s.meshes[0].primitives[0];
    for (size_t c = 0; c < out.indices.size() && !moved; ++c)
    {
        moved = !same_point(out.positions[out.indices[c]], in.vertices.positions[in.indices[c]]);
    }
    ASSERT_TRUE(moved);
    // A quad's diagonal is the only edge that moves along both axes.
    for (size_t t = 0; t < out.edge_masks.size(); ++t)
    {
        for (size_t i = 0; i < 3; ++i)
        {
            const vec3 &a = out.positions[out.indices[(t * 3) + i]];
            const vec3 &b = out.positions[out.indices[(t * 3) + ((i + 1) % 3)]];
            const bool diagonal = a.x != b.x && a.y != b.y;
            ASSERT_EQ((static_cast<unsigned>(out.edge_masks[t]) >> i) & 1u, diagonal ? 0u : 1u);
        }
    }
    ASSERT_EQ(wire_edges(out).size(), size_t{ 2 } * 2 * 24 * 25);
}

// A vertex with this many triangles, some of them equal, takes the linear reordering.
TEST(prep_geometry, crowded_vertex_keeps_masks_with_triangles)
{
    constexpr uint32_t quads = 3000;
    constexpr uint32_t rim = quads * 2;
    scene::Primitive p;
    p.vertices.positions.emplace_back(0.0f, 0.0f, 0.0f);
    for (uint32_t i = 0; i < rim; ++i)
    {
        const float angle = 2.0f * std::numbers::pi_v<float> * static_cast<float>(i) / static_cast<float>(rim);
        // The height tells the quads' diagonals, at odd points, from their sides.
        p.vertices.positions.emplace_back(std::cos(angle), std::sin(angle), i % 2 == 1 ? 1.0f : 0.5f);
    }
    // Generated normals would split the crowded vertex.
    p.vertices.normals.assign(p.vertices.positions.size(), vec3(0.0f, 0.0f, 1.0f));
    for (uint32_t i = 0; i < quads; ++i)
    {
        const uint32_t at = ((i * 7) % quads) * 2;
        p.indices.insert(p.indices.end(), { 0, 1 + at, 2 + at, 0, 2 + at, 1 + ((at + 2) % rim) });
        p.polygon_sizes.push_back(4);
    }
    for (uint32_t i = 0; i < quads; ++i)
    {
        p.indices.insert(p.indices.end(), { 0, 1, 3 });
        p.polygon_sizes.push_back(3);
    }
    const prep::GeometryResult result = prepare(scene_of({ p }));
    const prep::PreparedPrimitive &out = only(result);
    check_invariants(out);
    ASSERT_EQ(out.edge_masks.size(), size_t{ quads } * 3);
    size_t sides = 0;
    for (size_t t = 0; t < out.edge_masks.size(); ++t)
    {
        for (size_t i = 0; i < 3; ++i)
        {
            const float a = out.positions[out.indices[(t * 3) + i]].z;
            const float b = out.positions[out.indices[(t * 3) + ((i + 1) % 3)]].z;
            const bool diagonal = std::min(a, b) == 0.0f && std::max(a, b) == 1.0f;
            ASSERT_EQ((static_cast<unsigned>(out.edge_masks[t]) >> i) & 1u, diagonal ? 0u : 1u);
            sides += diagonal ? 0 : 1;
        }
    }
    ASSERT_EQ(sides, size_t{ quads } * 7);
}

// Every per-vertex stream, morph shape, joint set and edge must move with its vertex, and the
// triangles must keep the cache order and their corner order. The fixture's file normals and
// tangents split nothing, so each output vertex is one source vertex, found by its position.
TEST(prep_geometry, fetch_order_follows_first_use)
{
    scene::Scene s;
    const uint32_t tex = add_texture(s);
    scene::Material mapped;
    mapped.normal_texture = ref(tex);
    s.materials = { mapped };
    constexpr uint32_t cells = 12;
    scene::Primitive p = grid(cells);
    p.material = 0;
    const auto count = static_cast<uint32_t>(p.vertices.positions.size());
    p.vertices.uvs.emplace_back();
    p.vertices.colors.push_back({ "", scene::ColorSpace::Linear, false, {} });
    scene::JointSet joints;
    scene::MorphTarget dense;
    dense.shapes.emplace_back();
    scene::MorphTarget sparse;
    sparse.shapes.emplace_back();
    sparse.shapes[0].vertices = { 3, 50, 100 };
    for (uint32_t v = 0; v < count; ++v)
    {
        const auto f = static_cast<float>(v);
        p.vertices.normals.emplace_back(0.0f, std::sin(f), std::cos(f));
        p.vertices.tangents.emplace_back(std::cos(f), 0.0f, -std::sin(f), v % 2 == 0 ? 1.0f : -1.0f);
        p.vertices.uvs[0].values.emplace_back(f, 0.5f * f);
        // Exact in 16-bit unorm: the prepared red channel is the vertex number.
        p.vertices.colors[0].values.emplace_back(f / 65535.0f, 0.0f, 0.0f, 1.0f);
        joints.joints.push_back({ static_cast<uint16_t>(v), 0, 0, 0 });
        joints.weights.emplace_back(1.0f, 0.0f, 0.0f, 0.0f);
        dense.shapes[0].positions.emplace_back(f, 0.0f, 0.0f);
    }
    for (const uint32_t v : sparse.shapes[0].vertices)
    {
        sparse.shapes[0].positions.emplace_back(1000.0f + static_cast<float>(v), 0.0f, 0.0f);
    }
    p.vertices.joints.push_back(joints);
    p.targets = { dense, sparse };
    s.meshes.push_back({});
    s.meshes[0].primitives = { p };

    std::vector<uint32_t> cache(p.indices.size());
    meshopt_optimizeVertexCache(cache.data(), p.indices.data(), p.indices.size(), count);

    for (const uint32_t limit : { prep::MAX_PRIMITIVE_ELEMENTS, 40U })
    {
        const prep::GeometryResult result = prepare(s, 60.0f, nullptr, limit);
        size_t corner = 0;
        for (const prep::PreparedPrimitive &out : result.meshes.at(0).primitives)
        {
            check_invariants(out);
            uint32_t next = 0;
            for (const uint32_t index : out.indices)
            {
                ASSERT_TRUE(index <= next);
                next += index == next ? 1U : 0U;
                ASSERT_TRUE(same_point(out.positions[index], p.vertices.positions[cache[corner]]));
                ++corner;
            }
            ASSERT_EQ(next, static_cast<uint32_t>(out.positions.size()));

            // Moved data keeps its bits, except the directions a normal map reads at unit length.
            const auto same = [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); };
            const scene::MorphShape &d = out.targets.at(0).shapes.at(0);
            for (size_t o = 0; o < out.positions.size(); ++o)
            {
                const uint32_t v = find_point(p.vertices.positions, out.positions[o]);
                const auto f = static_cast<float>(v);
                expect_near(out.normals[o], p.vertices.normals[v], 1e-6f);
                expect_near(out.tangents[o].xyz(), p.vertices.tangents[v].xyz(), 1e-6f);
                ASSERT_TRUE(same(out.tangents[o].w, p.vertices.tangents[v].w));
                ASSERT_TRUE(same(out.uvs.at(0)[o].x, f));
                ASSERT_EQ(out.colors[o].r, static_cast<uint16_t>(v));
                ASSERT_EQ(out.joints.at(0).joints[o][0], static_cast<uint16_t>(v));
                ASSERT_TRUE(same(d.positions[o].x, f));
            }
            const scene::MorphShape &sp = out.targets.at(1).shapes.at(0);
            ASSERT_TRUE(std::ranges::is_sorted(sp.vertices));
            for (size_t k = 0; k < sp.vertices.size(); ++k)
            {
                const uint32_t v = find_point(p.vertices.positions, out.positions[sp.vertices[k]]);
                ASSERT_TRUE(same(sp.positions[k].x, 1000.0f + static_cast<float>(v)));
            }
            // Grid edges join neighbors along one axis.
            const std::vector<uint32_t> edges = wire_edges(out);
            for (size_t e = 0; e < edges.size(); e += 2)
            {
                const uint32_t a = find_point(p.vertices.positions, out.positions[edges[e]]);
                const uint32_t b = find_point(p.vertices.positions, out.positions[edges[e + 1]]);
                const auto column = [](uint32_t v) { return static_cast<int>(v % (cells + 1)); };
                const auto row = [](uint32_t v) { return static_cast<int>(v / (cells + 1)); };
                ASSERT_EQ(std::abs(column(a) - column(b)) + std::abs(row(a) - row(b)), 1);
            }
        }
        ASSERT_EQ(corner, cache.size());
    }
}

TEST(prep_geometry, points_and_lines_pass_through)
{
    scene::Scene s;
    const uint32_t tex = add_texture(s);
    scene::Material mapped;
    mapped.normal_texture = ref(tex);
    mapped.base_color_texture = ref(tex);
    s.materials = { mapped };

    scene::Primitive points;
    points.topology = scene::Topology::Points;
    points.material = 0;
    points.vertices.positions = { { 3, 0, 0 }, { 1, 0, 0 }, { 2, 0, 0 } };
    points.vertices.uvs.push_back({ "", { { 0.25f, 0 }, { 0.5f, 0 }, { 0.75f, 0 } } });
    points.vertices.colors.push_back(
        { "", scene::ColorSpace::Linear, false, { { 1, 0, 0, 1 }, { 0, 1, 0, 1 }, { 0, 0, 1, 1 } } }
    );

    scene::Primitive lines = points;
    lines.topology = scene::Topology::Lines;
    lines.indices = { 2, 0, 0, 1 };
    lines.vertices.normals.assign(3, vec3{ 0, 1, 0 });

    s.meshes.push_back({});
    s.meshes[0].primitives = { points, lines };
    const prep::GeometryResult result = prepare(s);
    const prep::PreparedPrimitive &p = result.meshes[0].primitives[0];
    const prep::PreparedPrimitive &l = result.meshes[0].primitives[1];
    for (const prep::PreparedPrimitive *out : { &p, &l })
    {
        check_invariants(*out);
        ASSERT_EQ(out->positions.size(), size_t{ 3 });
        ASSERT_TRUE(out->tangents.empty());
        ASSERT_TRUE(out->edge_masks.empty());
        for (size_t v = 0; v < 3; ++v)
        {
            ASSERT_TRUE(same_point(out->positions[v], points.vertices.positions[v]));
            ASSERT_EQ(out->uvs.at(0).at(v).x, points.vertices.uvs[0].values[v].x);
        }
        ASSERT_EQ(out->colors.at(1).g, uint16_t{ 65535 });
    }
    ASSERT_TRUE(p.normals.empty());
    ASSERT_TRUE(p.indices.empty());
    ASSERT_EQ(l.normals.size(), size_t{ 3 });
    ASSERT_TRUE(l.indices == (std::vector<uint32_t>{ 2, 0, 0, 1 }));
}

// A triangle or line with all corners in one point draws nothing, so it does not count; one with
// two distinct corners shows in the wireframe style. Morphs and joints can open a triangle.
TEST(prep_geometry, bounds_hold_what_draws)
{
    const auto bounds_of = [](const scene::Primitive &p)
    {
        scene::Scene s;
        s.meshes.emplace_back().primitives.push_back(p);
        const prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
        return prep::prepare_geometry(s, materials, {}, nullptr, nullptr).meshes[0].primitives[0].bounds;
    };
    scene::Primitive p;
    p.vertices.positions = {
        { -1, -2, 0 },           { 3, -2, 0 }, { 0, 4, 1 }, { 1e30f, 1e30f, 1e30f }, { 1e30f, 1e30f, 1e30f },
        { 1e30f, 1e30f, 1e30f }, { -9, 0, 0 }
    };
    p.indices = { 3, 4, 5, 0, 1, 2, 3, 3, 3 };
    const dbox box = bounds_of(p);
    ASSERT_FALSE(box.empty);
    ASSERT_TRUE(box.min == (dvec3{ -1, -2, 0 }) && box.max == (dvec3{ 3, 4, 1 }));

    scene::Primitive line = p;
    line.indices = { 0, 1, 2, 6, 6, 0 };
    ASSERT_NEAR(bounds_of(line).min.x, -9.0, 0.0);

    scene::Primitive lines = p;
    lines.topology = scene::Topology::Lines;
    lines.indices = { 3, 4, 0, 1, 5, 5 };
    ASSERT_NEAR(bounds_of(lines).max.x, 3.0, 0.0);

    scene::Primitive nothing = p;
    nothing.indices = { 3, 4, 5 };
    ASSERT_TRUE(bounds_of(nothing).empty);

    scene::Primitive cloud = p;
    cloud.topology = scene::Topology::Points;
    cloud.indices = {};
    ASSERT_TRUE(bounds_of(cloud).max.x > 1e29);

    scene::Primitive morphed = p;
    morphed.targets.emplace_back().shapes.emplace_back().positions.assign(p.vertices.count(), { 1, 0, 0 });
    ASSERT_TRUE(bounds_of(morphed).max.x > 1e29);
    scene::Primitive skinned = p;
    skinned.vertices.joints.emplace_back();
    skinned.vertices.joints[0].joints.resize(p.vertices.count());
    skinned.vertices.joints[0].weights.resize(p.vertices.count());
    ASSERT_TRUE(bounds_of(skinned).max.x > 1e29);
}

TEST(prep_geometry, split_above_the_element_limit)
{
    scene::Primitive points;
    points.topology = scene::Topology::Points;
    for (int i = 0; i < 10; ++i)
    {
        points.vertices.positions.emplace_back(static_cast<float>(i), 0.0f, 0.0f);
    }
    const scene::Scene s = scene_of({ fold(), grid(3), points });
    const prep::GeometryResult whole = prepare(s);
    const prep::GeometryResult split = prepare(s, 60.0f, nullptr, 4);
    const std::vector<prep::PreparedPrimitive> &parts = split.meshes[0].primitives;
    // The fold fits; the 18 grid triangles become 4 + 4 + 4 + 4 + 2; the 10 points 4 + 4 + 2.
    ASSERT_EQ(parts.size(), size_t{ 1 + 5 + 3 });
    ASSERT_EQ(parts[0].source_primitive, uint32_t{ 0 });
    for (size_t i = 1; i <= 5; ++i)
    {
        ASSERT_EQ(parts[i].source_primitive, uint32_t{ 1 });
        ASSERT_EQ(parts[i].indices.size(), (i < 5 ? size_t{ 12 } : size_t{ 6 }));
    }
    for (size_t i = 6; i < 9; ++i)
    {
        ASSERT_EQ(parts[i].source_primitive, uint32_t{ 2 });
        ASSERT_EQ(parts[i].positions.size(), (i < 8 ? size_t{ 4 } : size_t{ 2 }));
    }

    // Each part holds only the vertices it uses, and together the parts draw the same triangles
    // in the same order as the unsplit primitive.
    const prep::PreparedPrimitive &grid_whole = whole.meshes[0].primitives[1];
    size_t corner = 0;
    for (size_t i = 1; i <= 5; ++i)
    {
        const prep::PreparedPrimitive &part = parts[i];
        check_invariants(part);
        std::vector<uint8_t> used(part.positions.size(), 0);
        for (const uint32_t index : part.indices)
        {
            used[index] = 1;
            ASSERT_TRUE(same_point(part.positions[index], grid_whole.positions[grid_whole.indices[corner]]));
            ++corner;
        }
        ASSERT_TRUE(std::ranges::all_of(used, [](uint8_t u) { return u != 0; }));
    }
    ASSERT_EQ(corner, grid_whole.indices.size());
}

TEST(prep_geometry, morph_targets_and_joints_follow_vertex_splits)
{
    scene::Primitive p = cube();
    scene::MorphTarget dense;
    dense.shapes.emplace_back();
    scene::MorphTarget sparse;
    sparse.shapes.emplace_back();
    scene::JointSet joints;
    for (uint32_t v = 0; v < 8; ++v)
    {
        dense.shapes[0].positions.emplace_back(static_cast<float>(v), 0.0f, 0.0f);
        joints.joints.push_back({ static_cast<uint16_t>(v), 0, 0, 0 });
        joints.weights.emplace_back(1.0f, 0.0f, 0.0f, 0.0f);
    }
    sparse.shapes[0].vertices = { 1, 6 };
    sparse.shapes[0].positions = { { 10, 0, 0 }, { 60, 0, 0 } };
    p.targets = { dense, sparse };
    p.vertices.joints.push_back(joints);
    const std::vector<vec3> source = p.vertices.positions;
    scene::Scene s = scene_of({ p });
    s.meshes[0].origin = { 1e7, -2.5, 3.0 };
    s.meshes[0].morph_weights = { 0.25f, 0.75f };

    const prep::GeometryResult result = prepare(s);
    // The mesh keeps what its primitives are relative to and what drives their targets.
    const prep::PreparedMesh &mesh = result.meshes.at(0);
    ASSERT_TRUE(mesh.origin.x == 1e7 && mesh.origin.y == -2.5 && mesh.origin.z == 3.0);
    ASSERT_TRUE(mesh.morph_weights == (std::vector<float>{ 0.25f, 0.75f }));
    const prep::PreparedPrimitive &out = only(result);
    check_invariants(out);
    ASSERT_EQ(out.positions.size(), size_t{ 24 });
    ASSERT_EQ(out.targets.size(), size_t{ 2 });
    const scene::MorphShape &d = out.targets[0].shapes.at(0);
    const scene::MorphShape &sp = out.targets[1].shapes.at(0);
    ASSERT_EQ(d.positions.size(), size_t{ 24 });
    ASSERT_TRUE(d.vertices.empty());
    for (size_t o = 0; o < out.positions.size(); ++o)
    {
        const uint32_t v = find_point(source, out.positions[o]);
        ASSERT_EQ(d.positions[o].x, static_cast<float>(v));
        ASSERT_EQ(out.joints.at(0).joints[o][0], static_cast<uint16_t>(v));
    }
    // Each listed corner of the cube split into three vertices.
    ASSERT_EQ(sp.vertices.size(), size_t{ 6 });
    ASSERT_TRUE(std::ranges::is_sorted(sp.vertices));
    for (size_t k = 0; k < sp.vertices.size(); ++k)
    {
        const uint32_t v = find_point(source, out.positions[sp.vertices[k]]);
        ASSERT_TRUE(v == 1 || v == 6);
        ASSERT_EQ(sp.positions[k].x, v == 1 ? 10.0f : 60.0f);
    }
}

// The frame applies position, normal and tangent deltas only, so prep drops a shape's UV and
// color deltas and says that the mesh's morphs leave them at rest.
TEST(prep_geometry, morph_uv_and_color_deltas_are_noted_and_dropped)
{
    for (const bool uv : { true, false })
    {
        scene::Primitive p = cube();
        scene::MorphTarget target;
        target.shapes.emplace_back();
        scene::MorphShape &shape = target.shapes[0];
        shape.vertices = { 2 };
        shape.positions = { { 1, 0, 0 } };
        if (uv)
        {
            shape.uvs = { {}, { { 0.5f, 0.5f } } };
        }
        else
        {
            shape.colors = { { { 1, 0, 0, 0 } } };
        }
        p.targets = { target };
        const prep::GeometryResult result = prepare(scene_of({ p }));
        ASSERT_TRUE(
            result.notes ==
            std::vector<std::string>{ "mesh #0: morph targets move UVs or colors, which are not animated" }
        );
        const prep::PreparedPrimitive primitive = only(result);
        const scene::MorphShape &out = primitive.targets.at(0).shapes.at(0);
        ASSERT_EQ(out.positions.size(), out.vertices.size());
        ASSERT_TRUE(out.uvs.empty() && out.colors.empty());
    }
}

TEST(prep_geometry, same_result_for_any_pool)
{
    scene::Scene s;
    const uint32_t tex = add_texture(s);
    scene::Material mapped;
    mapped.normal_texture = ref(tex);
    s.materials = { mapped };
    // Large enough that one primitive's stages split into several ranges.
    scene::Primitive big = grid(160);
    big.vertices.uvs.emplace_back();
    for (const vec3 &pos : big.vertices.positions)
    {
        big.vertices.uvs[0].values.emplace_back(pos.x * 0.1f, pos.y * 0.1f);
    }
    for (size_t v = 0; v < big.vertices.positions.size(); v += 3)
    {
        big.vertices.positions[v].z = static_cast<float>(v % 7) * 0.3f;
    }
    big.material = 0;
    scene::Primitive grouped = fold();
    grouped.faces.smoothing_groups = { 1, 2 };
    s.meshes.push_back({});
    s.meshes[0].primitives = { big, grouped, cube() };
    s.meshes.push_back({});
    s.meshes[1].primitives = { grid(20) };

    const prep::GeometryResult serial = prepare(s, 45.0f);
    for (const size_t threads : { size_t{ 1 }, size_t{ 8 } })
    {
        platform::ThreadPool pool(threads);
        const prep::GeometryResult pooled = prepare(s, 45.0f, &pool);
        ASSERT_EQ(pooled.meshes.size(), serial.meshes.size());
        for (size_t m = 0; m < serial.meshes.size(); ++m)
        {
            ASSERT_EQ(pooled.meshes[m].primitives.size(), serial.meshes[m].primitives.size());
            for (size_t i = 0; i < serial.meshes[m].primitives.size(); ++i)
            {
                check_invariants(pooled.meshes[m].primitives[i]);
                ASSERT_TRUE(same_primitive(pooled.meshes[m].primitives[i], serial.meshes[m].primitives[i]));
            }
        }
        ASSERT_TRUE(pooled.notes == serial.notes);
    }
    ASSERT_FALSE(serial.meshes[0].primitives[0].tangents.empty());
}

TEST(prep_geometry, progress_and_cancellation)
{
    const scene::Scene s = scene_of({ cube(), fold() });
    const prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
    platform::Progress progress;
    const prep::GeometryResult done = prep::prepare_geometry(s, materials, {}, nullptr, &progress);
    ASSERT_EQ(done.meshes.size(), size_t{ 1 });
    const platform::Progress::Snapshot snapshot = progress.snapshot();
    ASSERT_TRUE(std::string(snapshot.stage) == "geometry");
    ASSERT_EQ(snapshot.done, uint64_t{ 2 });
    ASSERT_EQ(snapshot.total, uint64_t{ 2 });

    progress.cancel();
    const prep::GeometryResult cancelled = prep::prepare_geometry(s, materials, {}, nullptr, &progress);
    ASSERT_TRUE(cancelled.meshes.empty());
}

TEST(prep_geometry, fixtures_prepare_end_to_end)
{
    for (const char *path : { "tests/fixtures/bump_dome.obj", "tests/fixtures/z_up.stl", "tests/fixtures/points.ply",
                              "tests/fixtures/blend_stack.gltf", "tests/fixtures/spot_wide.gltf" })
    {
        const scene::Scene s = import_ok(path);
        const prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
        const prep::GeometryResult result = prep::prepare_geometry(s, materials, {}, nullptr, nullptr);
        ASSERT_EQ(result.meshes.size(), s.meshes.size());
        for (size_t m = 0; m < s.meshes.size(); ++m)
        {
            const std::vector<scene::Primitive> &in = s.meshes[m].primitives;
            const std::vector<prep::PreparedPrimitive> &out = result.meshes[m].primitives;
            ASSERT_EQ(out.size(), in.size());
            for (size_t i = 0; i < in.size(); ++i)
            {
                check_invariants(out[i]);
                const size_t corners = in[i].indices.empty() ? in[i].vertices.count() : in[i].indices.size();
                if (in[i].topology == scene::Topology::Points)
                {
                    ASSERT_EQ(out[i].positions.size(), corners);
                    continue;
                }
                ASSERT_EQ(out[i].indices.size(), corners);
                ASSERT_TRUE(!out[i].positions.empty());
                if (in[i].topology == scene::Topology::Triangles)
                {
                    ASSERT_EQ(out[i].normals.size(), out[i].positions.size());
                    ASSERT_TRUE(!wire_edges(out[i]).empty());
                }
            }
        }
    }
}
