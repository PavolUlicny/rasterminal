#include "tests/loader_util.h"
#include "tests/test.h"

#include "src/import/import.h"
#include "src/scene/scene.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    importer::ImportResult import_off(const std::string &text)
    {
        const TmpFile file(tmp_path("rast_off.off"), text);
        return importer::import_scene(file.path, importer::ImportOptions{});
    }

    scene::Scene import_ok(const std::string &text)
    {
        importer::ImportResult result = import_off(text);
        if (!result.ok)
        {
            ASSERT_FAIL("refused: " + result.error);
        }
        return std::move(result.scene);
    }

    const scene::Primitive &only_primitive(const scene::Scene &scene)
    {
        ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
        ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 1 });
        return scene.meshes[0].primitives[0];
    }

    void expect_error(const std::string &text, std::string_view reason)
    {
        const importer::ImportResult result = import_off(text);
        ASSERT_FALSE(result.ok);
        if (result.error.find(reason) == std::string::npos)
        {
            ASSERT_FAIL("expected \"" + std::string(reason) + "\", got \"" + result.error + "\"");
        }
    }

    void expect_color(const vec4 &color, const vec4 &want)
    {
        ASSERT_NEAR(color.x, want.x, 1e-6f);
        ASSERT_NEAR(color.y, want.y, 1e-6f);
        ASSERT_NEAR(color.z, want.z, 1e-6f);
        ASSERT_NEAR(color.w, want.w, 1e-6f);
    }

    // A vertex's position in the file, whose mesh origin the scene keeps apart.
    void expect_position(const scene::Scene &scene, size_t vertex, double x, double y, double z)
    {
        const scene::Mesh &mesh = scene.meshes.at(0);
        const vec3 &p = mesh.primitives.at(0).vertices.positions.at(vertex);
        ASSERT_NEAR(static_cast<double>(p.x) + mesh.origin.x, x, 1e-6);
        ASSERT_NEAR(static_cast<double>(p.y) + mesh.origin.y, y, 1e-6);
        ASSERT_NEAR(static_cast<double>(p.z) + mesh.origin.z, z, 1e-6);
    }

    // The colors of a triangle whose three vertex lines end in these.
    scene::ColorSet triangle_colors(const std::string &a, const std::string &b, const std::string &c)
    {
        const scene::Scene scene =
            import_ok("COFF\n3 1 0\n0 0 0 " + a + "\n1 0 0 " + b + "\n0 1 0 " + c + "\n3 0 1 2\n");
        const std::vector<scene::ColorSet> &sets = only_primitive(scene).vertices.colors;
        ASSERT_EQ(sets.size(), size_t{ 1 });
        return sets[0];
    }

    constexpr const char *kTriangle = "3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
} // namespace

TEST(off_format, triangle_and_quad)
{
    const scene::Scene scene = import_ok("OFF\n5 2 0\n0 0 5\n1 0 5\n1 1 5\n0 1 5\n2 0 5\n4 0 1 2 3\n3 1 4 2\n");
    ASSERT_TRUE(scene.source.format == "OFF");
    ASSERT_TRUE(scene.materials.empty());
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.material, scene::NONE);
    ASSERT_TRUE(primitive.topology == scene::Topology::Triangles);
    ASSERT_EQ(primitive.indices.size(), size_t{ 9 });
    ASSERT_TRUE(primitive.polygon_sizes == (std::vector<uint32_t>{ 4, 3 }));
    ASSERT_TRUE(primitive.vertices.colors.empty());
    ASSERT_TRUE(primitive.vertices.normals.empty());
    expect_position(scene, 4, 2.0, 0.0, 5.0);
}

TEST(off_format, counts_after_comments_and_other_line_ends)
{
    for (const std::string &header :
         { std::string("OFF\n# generated\n\n#\n"), std::string("OFF # generated\n"), std::string("OFF#generated\n"),
           std::string("OFF "), std::string("OFF"), std::string("# generated\nOFF\n"), std::string(),
           std::string("\xEF\xBB\xBFOFF\n") })
    {
        ASSERT_EQ(only_primitive(import_ok(header + kTriangle)).indices.size(), size_t{ 3 });
    }
    for (const char *text :
         { "OFF\r# generated\r3 1 0\r0 0 0\r1 0 0\r0 1 0\r3 0 1 2\r",
           "OFF\r\n# generated\r\n3 1 0\r\n0 0 0\r\n1 0 0\r\n0 1 0\r\n3 0 1 2\r\n",
           "OFF\n3 1\n0 0 0 # a\n\n1 0 0# b\n# c\n0 1 0\n3 0 1 2", "OFF\n3\n1\n0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
           "OFF\n3\n1\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n" })
    {
        ASSERT_EQ(only_primitive(import_ok(text)).indices.size(), size_t{ 3 });
    }
}

// A long polygon's corners may continue on the next line.
TEST(off_format, polygon_of_many_corners_over_two_lines)
{
    std::string text = "OFF\n12 1 0\n";
    for (int i = 0; i < 12; i++)
    {
        const int side = i / 3;
        const int step = i % 3;
        const int x = side == 0 ? step : (side == 1 ? 3 : (side == 2 ? 3 - step : 0));
        const int y = side == 0 ? 0 : (side == 1 ? step : (side == 2 ? 3 : 3 - step));
        text += std::to_string(x) + " " + std::to_string(y) + " 0\n";
    }
    const scene::Scene scene = import_ok(text + "12 0 1 2 3 4 5\n6 7 8 9 10 11 255 0 0\n");
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.indices.size(), size_t{ 30 });
    ASSERT_TRUE(primitive.polygon_sizes == std::vector<uint32_t>{ 12 });
    ASSERT_EQ(primitive.faces.colors.size(), size_t{ 1 });
}

TEST(off_format, color_forms)
{
    const scene::ColorSet bytes = triangle_colors("255 0 0 255", "0 255 0 255", "0 0 255 255");
    ASSERT_FALSE(bytes.has_alpha);
    expect_color(bytes.values.at(0), { 1.0f, 0.0f, 0.0f, 1.0f });
    expect_color(bytes.values.at(1), { 0.0f, 1.0f, 0.0f, 1.0f });

    const scene::ColorSet translucent = triangle_colors("255 0 0 1", "0 255 0 128", "0 0 255 128");
    ASSERT_TRUE(translucent.has_alpha);
    expect_color(translucent.values.at(0), { 1.0f, 0.0f, 0.0f, 1.0f / 255.0f });

    const scene::ColorSet three = triangle_colors("255 0 0", "0 255 0", "0 0 255");
    ASSERT_FALSE(three.has_alpha);
    expect_color(three.values.at(2), { 0.0f, 0.0f, 1.0f, 1.0f });

    const scene::ColorSet unit = triangle_colors("1.0 0.0 0.0 0.5", "0.0 1.0 0.0 0.5", "0.0 0.0 1.0 0.5");
    ASSERT_TRUE(unit.has_alpha);
    expect_color(unit.values.at(0), { 1.0f, 0.0f, 0.0f, 0.5f });
}

// Integers 0 and 1 are bytes, except beside colors with a decimal point: there printf's %g wrote
// 0.0 and 1.0.
TEST(off_format, integers_of_zero_and_one_follow_the_other_colors)
{
    expect_color(triangle_colors("1 1 0", "0 0 0", "1 0 0").values.at(0), { 1.0f / 255.0f, 1.0f / 255.0f, 0.0f, 1.0f });
    const scene::ColorSet unit = triangle_colors("1 1 0 1", "0.5 0 0 1", "1 0 0");
    ASSERT_FALSE(unit.has_alpha);
    expect_color(unit.values.at(0), { 1.0f, 1.0f, 0.0f, 1.0f });
    expect_color(unit.values.at(2), { 1.0f, 0.0f, 0.0f, 1.0f });
}

// Geomview puts normals before colors. MeshLab names and writes them in the other order.
TEST(off_format, colors_follow_the_order_of_the_keyword)
{
    const scene::Scene geomview = import_ok("STCNOFF\n3 1 0\n"
                                            "0 0 0 0 0 1 255 0 0 255 0.25 0.5\n"
                                            "1 0 0 0 0 1 0 255 0 1 0 0\n"
                                            "0 1 0 0 0 1 0.0 0.0 1.0 0.5 0 0\n"
                                            "3 0 1 2\n");
    const scene::VertexData &first = only_primitive(geomview).vertices;
    ASSERT_NEAR(first.normals.at(0).z, 1.0f, 0.0f);
    expect_color(first.colors.at(0).values.at(0), { 1.0f, 0.0f, 0.0f, 1.0f });
    expect_color(first.colors[0].values.at(1), { 0.0f, 1.0f, 0.0f, 1.0f / 255.0f });
    expect_color(first.colors[0].values.at(2), { 0.0f, 0.0f, 1.0f, 0.5f });
    ASSERT_NEAR(first.uvs.at(0).values.at(0).x, 0.25f, 0.0f);

    const scene::Scene meshlab =
        import_ok("NCOFF\n3 1 0\n0 0 0 255 0 0 255 0 0 1\n1 0 0 0 255 0 255 0 0 1\n0 1 0 0 0 255 255 0 0 1\n3 0 1 2\n");
    const scene::VertexData &second = only_primitive(meshlab).vertices;
    ASSERT_NEAR(second.normals.at(0).z, 1.0f, 0.0f);
    expect_color(second.colors.at(0).values.at(0), { 1.0f, 0.0f, 0.0f, 1.0f });
}

// A lone integer indexes a colormap, which only Geomview has.
TEST(off_format, colormap_indexes_are_dropped)
{
    const importer::ImportResult result = import_off("COFF\n3 1 0\n0 0 0 3\n1 0 0 4\n0 1 0 5\n3 0 1 2 7\n");
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(only_primitive(result.scene).vertices.colors.empty());
    ASSERT_TRUE(only_primitive(result.scene).faces.colors.empty());
}

TEST(off_format, malformed_colors_are_refused)
{
    for (const char *color : { "255 0", "255 0 0.5", "256 0 0", "0 0 -1", "0 0 x", "0 0 0 0 0", "0.5" })
    {
        const std::string reason = ": a color is 3 or 4 integers 0..255 or 3 or 4 numbers 0..1";
        expect_error(
            std::string("COFF\n3 1 0\n0 0 0 ") + color + "\n1 0 0 0 255 0\n0 1 0 0 0 255\n3 0 1 2\n",
            "OFF vertex 0" + reason
        );
        expect_error(std::string("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2 ") + color + "\n", "OFF face 0" + reason);
    }
}

TEST(off_format, face_colors)
{
    const scene::Scene scene =
        import_ok("OFF\n4 3 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3 255 0 0\n3 0 1 2\n3 0 2 3 0 0 255 51\n");
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.faces.colors.size(), size_t{ 3 });
    expect_color(primitive.faces.colors[0], { 1.0f, 0.0f, 0.0f, 1.0f });
    expect_color(primitive.faces.colors[1], { 0.666f, 0.666f, 0.666f, 1.0f });
    expect_color(primitive.faces.colors[2], { 0.0f, 0.0f, 1.0f, 0.2f });
}

TEST(off_format, faces_of_one_and_two_corners_are_points_and_lines)
{
    const scene::Scene scene =
        import_ok("COFF\n4 4 0\n0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n1 1 0 255 255 255 128\n"
                  "3 0 1 2\n2 2 3\n0\n1 0\n");
    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    const std::vector<scene::Primitive> &parts = scene.meshes[0].primitives;
    ASSERT_EQ(parts.size(), size_t{ 3 });
    ASSERT_TRUE(parts[0].topology == scene::Topology::Points);
    ASSERT_TRUE(parts[0].indices == std::vector<uint32_t>{ 0 });
    ASSERT_TRUE(parts[1].topology == scene::Topology::Lines);
    ASSERT_TRUE(parts[1].indices == (std::vector<uint32_t>{ 2, 3 }));
    ASSERT_TRUE(parts[2].topology == scene::Topology::Triangles);
    // Only the line reaches the translucent vertex.
    ASSERT_FALSE(parts[0].vertices.colors.at(0).has_alpha);
    ASSERT_TRUE(parts[1].vertices.colors.at(0).has_alpha);
    ASSERT_FALSE(parts[2].vertices.colors.at(0).has_alpha);
}

TEST(off_format, vertices_without_faces_are_a_point_cloud)
{
    const scene::Scene scene = import_ok("COFF\n2 0 0\n0 0 0 255 0 0\n4 0 0 0 0 255 51\n");
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_TRUE(primitive.topology == scene::Topology::Points);
    ASSERT_EQ(primitive.vertices.count(), size_t{ 2 });
    ASSERT_TRUE(primitive.vertices.colors.at(0).has_alpha);
}

TEST(off_format, other_dimensions)
{
    const scene::Scene homogeneous = import_ok("4OFF\n3 1 0\n0 0 0 1\n4 0 0 2\n0 2 0 0.5\n3 0 1 2\n");
    expect_position(homogeneous, 1, 2.0, 0.0, 0.0);
    expect_position(homogeneous, 2, 0.0, 4.0, 0.0);
    const scene::Scene plane = import_ok("nOFF\n2\n3 1 0\n0 0\n3 0\n0 5\n3 0 1 2\n");
    expect_position(plane, 2, 0.0, 5.0, 0.0);
    ASSERT_TRUE(import_off("nOFF\n1\n8 1 0\n0\n1\n2\n3\n4\n5\n6\n7\n3 0 1 2\n").ok);
    expect_error("nOFF\n4\n1 0 0\n0 0 0 0\n", "not 1 to 3");
    expect_error("4OFF\n1 0 0\n1 0 0 0\n", "not finite");
}

// The vertices are far from the origin and close together, so floats alone would merge them.
TEST(off_format, positions_far_from_the_origin_keep_their_detail)
{
    const scene::Scene scene = import_ok("OFF\n3 1 0\n5000000.01 0 0\n5000000.02 0 0\n5000000.01 0.01 0\n3 0 1 2\n");
    expect_position(scene, 0, 5000000.01, 0.0, 0.0);
    expect_position(scene, 1, 5000000.02, 0.0, 0.0);
}

// A stray vertex that no face uses neither moves the origin nor has to fit a float around it.
TEST(off_format, unused_vertices_do_not_matter)
{
    const scene::Scene scene = import_ok("OFF\n4 1 0\n0 0 0\n1 0 0\n0 1 0\n1e300 0 0\n3 0 1 2\n");
    ASSERT_NEAR(scene.meshes.at(0).origin.x, 0.5, 0.0);
}

// A face with all corners in one point draws nothing, so it does not move the origin, but its
// vertices are stored and have to fit. A point and a line do draw.
TEST(off_format, faces_without_size_leave_the_origin)
{
    const auto with = [](const std::string &vertices, const std::string &face)
    { return "OFF\n6 2 0\n0 0 0\n1 0 0\n0 1 0\n" + vertices + "3 0 1 2\n" + face + "\n"; };
    const std::string far_away = "1e9 0 0\n1e9 0 0\n1e9 1 0\n";
    for (const char *face : { "3 3 4 3", "3 3 3 3", "2 3 4", "4 3 4 4 3" })
    {
        ASSERT_NEAR(import_ok(with(far_away, face)).meshes.at(0).origin.x, 0.5, 0.0);
    }
    for (const char *face : { "1 3", "2 3 5", "3 3 4 5" })
    {
        ASSERT_NEAR(import_ok(with(far_away, face)).meshes.at(0).origin.x, 5e8, 0.0);
    }
    expect_error(with("1e300 0 0\n1e300 0 0\n1e300 0 0\n", "3 3 4 5"), "more than float range");
    // With nothing to draw, every vertex places the origin.
    ASSERT_NEAR(import_ok("OFF\n1 1 0\n1e300 0 0\n3 0 0 0\n").meshes.at(0).origin.x, 1e300, 0.0);
}

TEST(off_format, malformed_files_are_refused)
{
    expect_error("", "no vertex and face counts");
    expect_error("solid\n", "no vertex and face counts");
    expect_error("OFF BINARY\n", "binary OFF files are not supported");
    expect_error("OFF\n0 0 0\n", "no vertices");
    expect_error("OFF\n1 1 0\n0 0 0\n0\n", "without corners");
    expect_error("OFF\n999999999 1 0\n0 0 0\n", "more than the file holds");
    expect_error("OFF\n1 999999999 0\n0 0 0\n", "more than the file holds");
    expect_error("OFF\n18446744073709551615 1 0\n0 0 0\n", "more than the file holds");
    expect_error("OFF\n1 18446744073709551615 0\n0 0 0\n", "more than the file holds");
    expect_error("OFF\n3 1 0\n0 0 0\n1 0\n0 1 0\n3 0 1 2\n", "OFF vertex 1: too few numbers, or not numbers");
    expect_error("OFF\n3 1 0\n0 0 0\n1 0 nan\n0 1 0\n3 0 1 2\n", "OFF vertex 1: too few numbers, or not numbers");
    expect_error("OFF\n3 0 0\n0 0 0\n1 0 0\n", "OFF vertex 2: too few numbers, or not numbers");
    expect_error("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 3\n", "OFF face 0: vertex 3 out of range");
    expect_error("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1\n", "OFF face 0 is not a corner count");
    expect_error("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n-3 0 1 2\n", "OFF face 0 is not a corner count");
    expect_error("OFF\n3 2 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n", "OFF face 1 is not a corner count");
    expect_error("OFF\n2 1 0\n-3e38 0 0\n1e39 0 0\n2 0 1\n", "more than float range");
}
