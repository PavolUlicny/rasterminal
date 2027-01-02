#include "tests/inline_bmp.h"
#include "tests/loader_util.h"
#include "tests/test.h"

#include "src/import/import.h"
#include "src/scene/attributes.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    importer::ImportResult import_scene_or_fail(const std::string &path)
    {
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import_scene(\"" + path + "\") failed: " + result.error);
        }
        return result;
    }

    void assert_import_rejects(const std::string &path)
    {
        const importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (result.ok)
        {
            ASSERT_FAIL("import_scene(\"" + path + "\") should have failed");
        }
        if (result.error.empty())
        {
            ASSERT_FAIL("import_scene(\"" + path + "\") failed without a reason");
        }
    }

    const scene::Primitive &only_primitive(const scene::Scene &scene)
    {
        ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
        ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 1 });
        return scene.meshes[0].primitives[0];
    }

    double primitive_area(const scene::Primitive &primitive)
    {
        double total = 0.0;
        for (size_t i = 0; i + 2 < primitive.indices.size(); i += 3)
        {
            const vec3 &a = primitive.vertices.positions[primitive.indices[i]];
            const vec3 &b = primitive.vertices.positions[primitive.indices[i + 1]];
            const vec3 &c = primitive.vertices.positions[primitive.indices[i + 2]];
            total += 0.5 * static_cast<double>(cross(b - a, c - a).length());
        }
        return total;
    }

    const scene::CustomAttribute *custom_attribute(const scene::Primitive &primitive, const char *name)
    {
        for (const scene::CustomAttribute &attribute : primitive.vertices.custom)
        {
            if (attribute.name == name)
            {
                return &attribute;
            }
        }
        return nullptr;
    }

    std::string triangle_fixture_header(const char *format)
    {
        return std::string("ply\nformat ") + format +
               " 1.0\n"
               "element vertex 3\n"
               "property float x\nproperty float y\nproperty float z\n"
               "property float nx\nproperty float ny\nproperty float nz\n"
               "property float u\nproperty float v\n"
               "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
               "element face 1\n"
               "property list uchar int vertex_indices\n"
               "end_header\n";
    }

    void check_triangle_attributes(const scene::Primitive &primitive)
    {
        ASSERT_EQ(primitive.topology, scene::Topology::Triangles);
        ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
        ASSERT_EQ(primitive.indices.size(), size_t{ 3 });
        ASSERT_NEAR(primitive.vertices.positions[1].x, 1.0f, 1e-6f);
        ASSERT_NEAR(primitive.vertices.positions[2].y, 1.0f, 1e-6f);

        ASSERT_EQ(primitive.vertices.normals.size(), size_t{ 3 });
        ASSERT_NEAR(primitive.vertices.normals[0].z, 1.0f, 1e-6f);

        ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
        ASSERT_EQ(primitive.vertices.uvs[0].values.size(), size_t{ 3 });
        ASSERT_NEAR(primitive.vertices.uvs[0].values[1].x, 1.0f, 1e-6f);
        ASSERT_NEAR(primitive.vertices.uvs[0].values[2].y, 1.0f, 1e-6f);

        ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
        ASSERT_TRUE(primitive.vertices.colors[0].has_alpha);
        ASSERT_EQ(primitive.vertices.colors[0].values.size(), size_t{ 3 });
        ASSERT_NEAR(primitive.vertices.colors[0].values[0].x, 1.0f, 1e-6f);
        ASSERT_NEAR(primitive.vertices.colors[0].values[0].y, 128.0f / 255.0f, 1e-6f);
        ASSERT_NEAR(primitive.vertices.colors[0].values[0].w, 1.0f, 1e-6f);
    }
} // namespace

TEST(ply_scene, triangle_and_attributes)
{
    const std::string text = triangle_fixture_header("ascii") + "0 0 0 0 0 1 0 0 255 128 0 255\n"
                                                                "1 0 0 0 0 1 1 0 255 128 0 255\n"
                                                                "0 1 0 0 0 1 0 1 255 128 0 255\n"
                                                                "3 0 1 2\n";
    const TmpFile file(tmp_path("ply_scene_triangle.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    check_triangle_attributes(only_primitive(result.scene));
}

TEST(ply_scene, polygons_keep_their_sizes)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 7\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 2\n"
                             "property list uchar int vertex_indices\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n1 1 0\n0 1 0\n2 0 0\n3 0 0\n2 1 0\n"
                             "4 0 1 2 3\n"
                             "3 4 5 6\n";
    const TmpFile file(tmp_path("ply_scene_polygons.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.indices.size(), size_t{ 9 });
    ASSERT_NEAR(primitive_area(primitive), 1.5, 1e-5);
    ASSERT_EQ(primitive.polygon_sizes.size(), size_t{ 2 });
    ASSERT_EQ(primitive.polygon_sizes[0], uint32_t{ 4 });
    ASSERT_EQ(primitive.polygon_sizes[1], uint32_t{ 3 });
}

TEST(ply_scene, concave_polygon_area)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 6\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 1\n"
                             "property list uchar int vertex_indices\n"
                             "end_header\n"
                             "0 0 0\n2 0 0\n2 1 0\n1 1 0\n1 2 0\n0 2 0\n"
                             "6 0 1 2 3 4 5\n";
    const TmpFile file(tmp_path("ply_scene_concave.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.polygon_sizes.size(), size_t{ 1 });
    ASSERT_EQ(primitive.polygon_sizes[0], uint32_t{ 6 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 12 });
    ASSERT_NEAR(primitive_area(primitive), 3.0, 1e-5);
}

TEST(ply_scene, edges_become_lines)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 1\n"
                             "property list uchar int vertex_indices\n"
                             "element edge 2\n"
                             "property int vertex1\nproperty int vertex2\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n"
                             "3 0 1 2\n"
                             "0 1\n"
                             "1 2\n";
    const TmpFile file(tmp_path("ply_scene_edges.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_EQ(result.scene.meshes.size(), size_t{ 1 });
    ASSERT_EQ(result.scene.meshes[0].primitives.size(), size_t{ 2 });
    ASSERT_EQ(result.scene.meshes[0].primitives[0].topology, scene::Topology::Triangles);

    const scene::Primitive &lines = result.scene.meshes[0].primitives[1];
    ASSERT_EQ(lines.topology, scene::Topology::Lines);
    ASSERT_EQ(lines.vertices.positions.size(), size_t{ 3 });
    const std::vector<uint32_t> expected = { 0, 1, 1, 2 };
    ASSERT_TRUE(lines.indices == expected);
}

TEST(ply_scene, face_alpha_and_normals)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 1\n"
                             "property list uchar int vertex_indices\n"
                             "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
                             "property float nx\nproperty float ny\nproperty float nz\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n"
                             "3 0 1 2 255 0 0 51 0 0 2\n";
    const TmpFile file(tmp_path("ply_scene_face_alpha.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_TRUE(result.diagnostics.messages().empty());
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.faces.colors.size(), size_t{ 1 });
    ASSERT_NEAR(primitive.faces.colors[0].x, 1.0, 1e-6);
    ASSERT_NEAR(primitive.faces.colors[0].w, 0.2, 1e-6);
    ASSERT_EQ(primitive.faces.normals.size(), size_t{ 1 });
    ASSERT_NEAR(primitive.faces.normals[0].z, 2.0, 1e-6);
}

// Two strips in one list, separated by -1. Every other triangle of a strip is wound back, and
// the repeated 3 of the second strip makes a zero-area triangle that is left out.
TEST(ply_scene, triangle_strips)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 6\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element tristrips 1\n"
                             "property list int int vertex_indices\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 2 0\n1 2 0\n"
                             "10 0 1 2 3 -1 2 3 3 4 5\n";
    const TmpFile file(tmp_path("ply_scene_strips.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.topology, scene::Topology::Triangles);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 6 });
    const std::vector<uint32_t> expected = { 0, 1, 2, 2, 1, 3, 3, 4, 5 };
    ASSERT_TRUE(primitive.indices == expected);

    const std::string bad = "ply\nformat ascii 1.0\n"
                            "element vertex 3\n"
                            "property float x\nproperty float y\nproperty float z\n"
                            "element tristrips 1\n"
                            "property list int int vertex_indices\n"
                            "end_header\n"
                            "0 0 0\n1 0 0\n0 1 0\n"
                            "3 0 1 7\n";
    const TmpFile bad_file(tmp_path("ply_scene_bad_strips.ply"), bad);
    assert_import_rejects(bad_file.path);
}

// A strip run of three indices is one triangle, kept even when degenerate as a face would be,
// rather than leaving the file as points. Degenerate joins in longer runs are still dropped.
TEST(ply_scene, three_index_strip_run_is_a_triangle)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 4\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element tristrips 2\n"
                             "property list int int vertex_indices\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n1 1 0\n"
                             "3 0 1 1\n"
                             "9 2 2 3 -1 0 1 2 2 3\n";
    const TmpFile file(tmp_path("ply_scene_degenerate_strip.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.topology, scene::Topology::Triangles);
    const std::vector<uint32_t> expected = { 0, 1, 1, 2, 2, 3, 0, 1, 2 };
    ASSERT_TRUE(primitive.indices == expected);
}

// FLT_MAX printed with nine digits is just above FLT_MAX as a double but rounds to it.
TEST(ply_scene, ascii_float_max_spelling)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 1\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "end_header\n"
                             "3.4028235e38 0 0\n";
    const TmpFile file(tmp_path("ply_scene_float_max.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_EQ(only_primitive(result.scene).vertices.positions.size(), size_t{ 1 });
}

TEST(ply_scene, vertex_only_files_are_points)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n";
    const TmpFile file(tmp_path("ply_scene_points.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.topology, scene::Topology::Points);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_TRUE(primitive.indices.empty());
}

TEST(ply_scene, custom_properties)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 2\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float quality\n"
                             "property int flags\n"
                             "property list uchar int labels\n"
                             "end_header\n"
                             "0 0 0 0.5 7 2 3 4\n"
                             "1 0 0 0.25 -2 1 5\n";
    const TmpFile file(tmp_path("ply_scene_custom.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    const scene::CustomAttribute *quality = custom_attribute(primitive, "quality");
    ASSERT_TRUE(quality != nullptr);
    ASSERT_EQ(quality->components, uint32_t{ 1 });
    ASSERT_EQ(quality->values.size(), size_t{ 2 });
    ASSERT_NEAR(quality->values[0], 0.5f, 1e-6f);
    ASSERT_NEAR(quality->values[1], 0.25f, 1e-6f);

    const scene::CustomAttribute *flags = custom_attribute(primitive, "flags");
    ASSERT_TRUE(flags != nullptr);
    ASSERT_EQ(flags->components, uint32_t{ 1 });
    ASSERT_NEAR(flags->values[0], 7.0f, 1e-6f);
    ASSERT_NEAR(flags->values[1], -2.0f, 1e-6f);

    bool noted = false;
    for (const std::string &message : result.diagnostics.messages())
    {
        if (message.find("ignored vertex list property 'labels'") != std::string::npos)
        {
            noted = true;
        }
    }
    ASSERT_TRUE(noted);
}

// A plain property may not borrow a reserved name: as "splat:scale" it would read as splat
// data, and with one component it fails validation.
TEST(ply_scene, reserved_property_names_are_dropped)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 1\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float splat:scale\n"
                             "property float skin:dq_weight\n"
                             "end_header\n"
                             "0 0 0 0.5 1\n";
    const TmpFile file(tmp_path("ply_scene_reserved.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_TRUE(only_primitive(result.scene).vertices.custom.empty());
    const std::vector<std::string> &notes = result.diagnostics.messages();
    ASSERT_TRUE(std::ranges::find(notes, "ignored vertex property 'splat:scale': the name is reserved") != notes.end());
    ASSERT_TRUE(
        std::ranges::find(notes, "ignored vertex property 'skin:dq_weight': the name is reserved") != notes.end()
    );
}

TEST(ply_scene, per_corner_uvs_split_seams_and_keep_source_points)
{
    // Both triangles use UV (0, 0) at vertex 0 and disagree at vertex 2, so only that
    // corner splits; the output vertices keep the PLY index they came from.
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 4\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 2\n"
                             "property list uchar int vertex_indices\n"
                             "property list uchar float texcoord\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
                             "3 0 1 2  6 0 0 1 0 1 1\n"
                             "3 0 2 3  6 0 0 0.5 0.5 0 1\n";
    const TmpFile file(tmp_path("ply_scene_seams.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 5 });
    ASSERT_EQ(primitive.vertices.source_position.size(), size_t{ 5 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 6 });

    size_t at_zero = 0;
    size_t at_two = 0;
    for (const uint32_t source : primitive.vertices.source_position)
    {
        if (source == 0)
        {
            at_zero++;
        }
        if (source == 2)
        {
            at_two++;
        }
    }
    ASSERT_EQ(at_zero, size_t{ 1 });
    ASSERT_EQ(at_two, size_t{ 2 });
}

TEST(ply_scene, out_of_range_and_short_faces_fail)
{
    const std::string header = "ply\nformat ascii 1.0\n"
                               "element vertex 3\n"
                               "property float x\nproperty float y\nproperty float z\n"
                               "element face 1\n"
                               "property list uchar int vertex_indices\n"
                               "end_header\n"
                               "0 0 0\n1 0 0\n0 1 0\n";

    TmpFile too_large(tmp_path("ply_scene_index_99.ply"), header + "3 0 1 99\n");
    assert_import_rejects(too_large.path);

    TmpFile negative(tmp_path("ply_scene_index_negative.ply"), header + "3 0 1 -1\n");
    assert_import_rejects(negative.path);

    TmpFile short_face(tmp_path("ply_scene_short_face.ply"), header + "2 0 1\n");
    assert_import_rejects(short_face.path);
}

TEST(ply_scene, double_positions_use_an_origin)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 3\n"
                             "property double x\nproperty double y\nproperty double z\n"
                             "element face 1\n"
                             "property list uchar int vertex_indices\n"
                             "end_header\n"
                             "10000000 10000000 10000000\n"
                             "10000001 10000000 10000000\n"
                             "10000000 10000001 10000000\n"
                             "3 0 1 2\n";
    const TmpFile file(tmp_path("ply_scene_double.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    const scene::dvec3 &origin = result.scene.meshes[0].origin;
    ASSERT_NEAR(origin.x, 10000000.5, 1e-6);
    ASSERT_NEAR(origin.y, 10000000.5, 1e-6);
    ASSERT_NEAR(origin.z, 10000000.0, 1e-6);

    const double expected[3][3] = { { 10000000.0, 10000000.0, 10000000.0 },
                                    { 10000001.0, 10000000.0, 10000000.0 },
                                    { 10000000.0, 10000001.0, 10000000.0 } };
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    for (size_t i = 0; i < primitive.vertices.positions.size(); i++)
    {
        const double x = origin.x + static_cast<double>(primitive.vertices.positions[i].x);
        const double y = origin.y + static_cast<double>(primitive.vertices.positions[i].y);
        const double z = origin.z + static_cast<double>(primitive.vertices.positions[i].z);
        ASSERT_NEAR(x, expected[i][0], 1e-6);
        ASSERT_NEAR(y, expected[i][1], 1e-6);
        ASSERT_NEAR(z, expected[i][2], 1e-6);
    }
}

// A NaN first in the bounds made the origin, and so every position, NaN; the failure must
// name the vertex that holds it.
TEST(ply_scene, double_position_not_finite_names_its_vertex)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 3\n"
                             "property double x\nproperty double y\nproperty double z\n"
                             "element face 1\n"
                             "property list uchar int vertex_indices\n"
                             "end_header\n"
                             "0 0 nan\n"
                             "1 0 0\n"
                             "0 1 0\n"
                             "3 0 1 2\n";
    const TmpFile file(tmp_path("ply_scene_double_nan.ply"), text);

    const importer::ImportResult result = importer::import_scene(file.path, importer::ImportOptions{});
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "invalid scene: meshes[0].primitives[0].vertices.positions[0]: not finite");
}

// Centred on a span of 1e39, the unit triangle's own offsets overflow a float, so without the
// check the failure named an authored zero.
TEST(ply_scene, double_positions_past_float_span_fail)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 4\n"
                             "property double x\nproperty double y\nproperty double z\n"
                             "element face 2\n"
                             "property list uchar int vertex_indices\n"
                             "end_header\n"
                             "0 0 0\n"
                             "1 0 0\n"
                             "0 1 0\n"
                             "1e39 0 0\n"
                             "3 0 1 2\n"
                             "3 1 3 2\n";
    const TmpFile file(tmp_path("ply_scene_double_span.ply"), text);

    const importer::ImportResult result = importer::import_scene(file.path, importer::ImportOptions{});
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "PLY vertex positions span more than float range");
}

// Adding the bounds of an axis with no span at 1e308 overflows, though the origin is that
// coordinate and every offset is zero.
TEST(ply_scene, zero_span_axis_near_double_max_loads)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 3\n"
                             "property double x\nproperty double y\nproperty double z\n"
                             "element face 1\n"
                             "property list uchar int vertex_indices\n"
                             "end_header\n"
                             "1e308 0 0\n"
                             "1e308 1 0\n"
                             "1e308 0 1\n"
                             "3 0 1 2\n";
    const TmpFile file(tmp_path("ply_scene_zero_span.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_NEAR(result.scene.meshes[0].origin.x, 1e308, 0.0);
    ASSERT_NEAR(primitive.vertices.positions[2].x, 0.0f, 0.0f);
}

// Per-corner texture coordinates keep only the rows the faces use. Row 0 at 1e20 is dropped,
// so it must not move the origin: centred on it, x 0 and 1 round to the same float.
TEST(ply_scene, dropped_rows_leave_the_origin_alone)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 4\n"
                             "property double x\nproperty double y\nproperty double z\n"
                             "element face 1\n"
                             "property list uchar int vertex_indices\n"
                             "property list uchar float texcoord\n"
                             "end_header\n"
                             "1e20 0 0\n"
                             "0 0 0\n"
                             "1 0 0\n"
                             "0 1 0\n"
                             "3 1 2 3 6 0 0 1 0 0 1\n";
    const TmpFile file(tmp_path("ply_scene_dropped_row.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    const scene::dvec3 &origin = result.scene.meshes[0].origin;
    ASSERT_EQ(primitive.vertices.count(), static_cast<size_t>(3));
    const double expected_x[3] = { 0.0, 1.0, 0.0 };
    for (size_t i = 0; i < 3; i++)
    {
        ASSERT_NEAR(origin.x + static_cast<double>(primitive.vertices.positions[i].x), expected_x[i], 1e-6);
    }
}

// Nor does a row that no face uses, or only one with all corners in one point, which draws nothing.
TEST(ply_scene, rows_that_draw_nothing_leave_the_origin_alone)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 6\n"
                             "property double x\nproperty double y\nproperty double z\n"
                             "element face 2\n"
                             "property list uchar int vertex_indices\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n"
                             "1e9 0 0\n1e9 0 0\n-1e9 0 0\n"
                             "3 0 1 2\n"
                             "3 3 4 3\n";
    const TmpFile file(tmp_path("ply_scene_far_face.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_NEAR(result.scene.meshes[0].origin.x, 0.5, 0.0);
    ASSERT_EQ(only_primitive(result.scene).vertices.positions[3].x, 1e9f);
}

// The same for the other elements: rows 3 to 5 lie in one far point.
TEST(ply_scene, strips_and_edges_without_size_leave_the_origin_alone)
{
    const struct
    {
        const char *elements;
        const char *rows;
    } cases[] = {
        { "element edge 2\nproperty int vertex1\nproperty int vertex2\n", "1 2\n3 4\n" },
        { "element tristrips 1\nproperty list int int vertex_indices\n", "7 0 1 2 -1 3 4 5\n" },
        { "element face 1\nproperty list uchar int vertex_indices\n"
          "element edge 1\nproperty int vertex1\nproperty int vertex2\n"
          "element tristrips 1\nproperty list int int vertex_indices\n",
          "3 0 1 2\n3 4\n3 3 4 5\n" },
    };
    for (const auto &c : cases)
    {
        std::string text = "ply\nformat ascii 1.0\n"
                           "element vertex 6\n"
                           "property double x\nproperty double y\nproperty double z\n";
        text += c.elements;
        text += "end_header\n"
                "0 0 0\n1 0 0\n0 1 0\n1e9 0 0\n1e9 0 0\n1e9 0 0\n";
        text += c.rows;
        const TmpFile file(tmp_path("ply_scene_far_elements.ply"), text);
        const importer::ImportResult result = import_scene_or_fail(file.path);
        ASSERT_NEAR(result.scene.meshes[0].origin.x, 0.5, 0.0);
        ASSERT_EQ(result.scene.meshes[0].primitives[0].vertices.positions[3].x, 1e9f);
    }
}

// A strip row too short for a triangle keeps no rows, so it must not keep the whole table and
// let the dropped 1e20 row move the origin.
TEST(ply_scene, strips_without_a_triangle_leave_the_origin_alone)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 4\n"
                             "property double x\nproperty double y\nproperty double z\n"
                             "element face 1\n"
                             "property list uchar int vertex_indices\n"
                             "property list uchar float texcoord\n"
                             "element tristrips 1\n"
                             "property list int int vertex_indices\n"
                             "end_header\n"
                             "1e20 0 0\n"
                             "0 0 0\n"
                             "1 0 0\n"
                             "0 1 0\n"
                             "3 1 2 3 6 0 0 1 0 0 1\n"
                             "2 1 2\n";
    const TmpFile file(tmp_path("ply_scene_short_strip.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_NEAR(result.scene.meshes[0].origin.x + static_cast<double>(primitive.vertices.positions[1].x), 1.0, 1e-6);
}

TEST(ply_scene, texture_file_makes_a_phong_material)
{
    {
        const TmpFile image(tmp_path("ply_scene_tex.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
        const std::string text = "ply\nformat ascii 1.0\n"
                                 "comment TextureFile ply_scene_tex.png\n"
                                 "element vertex 3\n"
                                 "property float x\nproperty float y\nproperty float z\n"
                                 "property float u\nproperty float v\n"
                                 "element face 1\n"
                                 "property list uchar int vertex_indices\n"
                                 "end_header\n"
                                 "0 0 0 0 0\n1 0 0 1 0\n0 1 0 0 1\n"
                                 "3 0 1 2\n";
        const TmpFile file(tmp_path("ply_scene_textured.ply"), text);

        const importer::ImportResult result = import_scene_or_fail(file.path);
        ASSERT_EQ(result.scene.images.size(), size_t{ 1 });
        ASSERT_EQ(result.scene.textures.size(), size_t{ 1 });
        ASSERT_EQ(result.scene.textures[0].image, uint32_t{ 0 });
        ASSERT_EQ(result.scene.materials.size(), size_t{ 1 });
        ASSERT_EQ(result.scene.materials[0].model, scene::ShadingModel::Phong);
        const scene::Material &material = result.scene.materials[0];
        if (!material.phong.has_value())
        {
            ASSERT_FAIL("expected a Phong material block");
        }
        ASSERT_EQ(material.phong->diffuse_texture.texture, uint32_t{ 0 });
        ASSERT_NEAR(material.phong->diffuse.x, 1.0f, 1e-6f);
        // PLY has no sidedness or refraction property.
        ASSERT_EQ(material.sidedness, scene::Sidedness::Unstated);
        ASSERT_FALSE(material.phong->optical_density.has_value());
        ASSERT_EQ(only_primitive(result.scene).material, uint32_t{ 0 });
    }

    const std::string text = "ply\nformat ascii 1.0\n"
                             "comment TextureFile ply_scene_tex.png\n"
                             "element vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 1\n"
                             "property list uchar int vertex_indices\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n"
                             "3 0 1 2\n";
    const TmpFile file(tmp_path("ply_scene_untextured.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_TRUE(result.scene.images.empty());
    ASSERT_TRUE(result.scene.textures.empty());
    ASSERT_TRUE(result.scene.materials.empty());
}

// Two TextureFile lines; each face's texnumber picks one, so the quad (on texture 1) and the
// triangle (on texture 0) become one primitive each, with only the vertices they use. A
// texnumber past the files is rejected.
TEST(ply_scene, texnumber_picks_a_texture_file)
{
    const TmpFile first(tmp_path("ply_scene_tex_a.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const TmpFile second(tmp_path("ply_scene_tex_b.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const std::string head = "ply\nformat ascii 1.0\n"
                             "comment TextureFile ply_scene_tex_a.png\n"
                             "comment TextureFile ply_scene_tex_b.png\n"
                             "element vertex 6\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float u\nproperty float v\n"
                             "element face 2\n"
                             "property list uchar int vertex_indices\n"
                             "property int texnumber\n"
                             "end_header\n"
                             "0 0 0 0 0\n1 0 0 1 0\n1 1 0 1 1\n0 1 0 0 1\n2 0 0 0 0\n2 1 0 0 1\n";
    const TmpFile file(tmp_path("ply_scene_texnumber.ply"), head + "4 0 1 2 3 1\n3 1 4 5 0\n");

    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_EQ(result.scene.meshes.size(), size_t{ 1 });
    const std::vector<scene::Primitive> &primitives = result.scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 2 });
    ASSERT_EQ(result.scene.materials.size(), size_t{ 2 });
    ASSERT_EQ(result.scene.images.size(), size_t{ 2 });

    const scene::Primitive &quad = primitives[0];
    ASSERT_EQ(quad.vertices.positions.size(), size_t{ 4 });
    ASSERT_EQ(quad.indices.size(), size_t{ 6 });
    ASSERT_TRUE(quad.polygon_sizes == (std::vector<uint32_t>{ 4 }));
    const scene::Material &quad_material = result.scene.materials[quad.material];
    ASSERT_TRUE(quad_material.phong.has_value());
    const uint32_t quad_image = result.scene.textures[quad_material.phong->diffuse_texture.texture].image;
    ASSERT_TRUE(result.scene.images[quad_image].uri.find("ply_scene_tex_b.png") != std::string::npos);

    const scene::Primitive &triangle = primitives[1];
    ASSERT_EQ(triangle.vertices.positions.size(), size_t{ 3 });
    ASSERT_TRUE(triangle.polygon_sizes == (std::vector<uint32_t>{ 3 }));
    ASSERT_TRUE(triangle.vertices.source_position == (std::vector<uint32_t>{ 1, 4, 5 }));
    const scene::Material &triangle_material = result.scene.materials[triangle.material];
    ASSERT_TRUE(triangle_material.phong.has_value());
    const uint32_t triangle_image = result.scene.textures[triangle_material.phong->diffuse_texture.texture].image;
    ASSERT_TRUE(result.scene.images[triangle_image].uri.find("ply_scene_tex_a.png") != std::string::npos);

    const TmpFile bad(tmp_path("ply_scene_bad_texnumber.ply"), head + "4 0 1 2 3 2\n3 1 4 5 0\n");
    assert_import_rejects(bad.path);
}

// VCGLib writes texnumber -1 for a face without a texture: such faces get no material, and a
// file with only those makes no material at all. Other negative numbers are still rejected.
TEST(ply_scene, texnumber_minus_one_means_no_material)
{
    const TmpFile image(tmp_path("ply_scene_tex_none.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const std::string head = "ply\nformat ascii 1.0\n"
                             "comment TextureFile ply_scene_tex_none.png\n"
                             "element vertex 5\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float u\nproperty float v\n"
                             "element face 3\n"
                             "property list uchar int vertex_indices\n"
                             "property int texnumber\n"
                             "end_header\n"
                             "0 0 0 0 0\n1 0 0 1 0\n0 1 0 0 1\n2 0 0 1 1\n2 1 0 0 1\n";
    {
        const TmpFile file(tmp_path("ply_scene_tex_mixed.ply"), head + "3 0 1 2 0\n3 1 3 4 -1\n3 2 1 4 0\n");
        const importer::ImportResult result = import_scene_or_fail(file.path);
        ASSERT_EQ(result.scene.meshes.size(), size_t{ 1 });
        const std::vector<scene::Primitive> &primitives = result.scene.meshes[0].primitives;
        ASSERT_EQ(primitives.size(), size_t{ 2 });
        ASSERT_EQ(result.scene.materials.size(), size_t{ 1 });
        ASSERT_EQ(primitives[0].material, uint32_t{ 0 });
        ASSERT_EQ(primitives[0].indices.size(), size_t{ 6 });
        ASSERT_EQ(primitives[1].material, scene::NONE);
        ASSERT_TRUE(primitives[1].vertices.source_position == (std::vector<uint32_t>{ 1, 3, 4 }));
    }
    {
        const TmpFile file(tmp_path("ply_scene_tex_unused.ply"), head + "3 0 1 2 -1\n3 1 3 4 -1\n3 2 1 4 -1\n");
        const importer::ImportResult result = import_scene_or_fail(file.path);
        ASSERT_EQ(only_primitive(result.scene).material, scene::NONE);
        ASSERT_TRUE(result.scene.materials.empty());
        ASSERT_TRUE(result.scene.images.empty());
    }
    const TmpFile bad(tmp_path("ply_scene_tex_minus_two.ply"), head + "3 0 1 2 0\n3 1 3 4 -2\n3 2 1 4 0\n");
    assert_import_rejects(bad.path);
}

// Faces on interleaved textures, one a quad and one untextured, fall into one primitive per
// texture in order of first use, each keeping its faces in file order.
TEST(ply_scene, texnumber_split_groups_interleaved_faces)
{
    const TmpFile first(tmp_path("ply_scene_tex_c.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const TmpFile second(tmp_path("ply_scene_tex_d.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const std::string text = "ply\nformat ascii 1.0\n"
                             "comment TextureFile ply_scene_tex_c.png\n"
                             "comment TextureFile ply_scene_tex_d.png\n"
                             "element vertex 8\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float u\nproperty float v\n"
                             "element face 5\n"
                             "property list uchar int vertex_indices\n"
                             "property int texnumber\n"
                             "end_header\n"
                             "0 0 0 0 0\n1 0 0 0 0\n1 1 0 0 0\n2 1 0 0 0\n"
                             "2 2 0 0 0\n1 2 0 0 0\n0 2 0 0 0\n0 3 0 0 0\n"
                             "3 0 1 2 1\n4 2 3 4 5 0\n3 5 6 7 1\n3 0 2 4 -1\n3 1 3 5 0\n";
    const TmpFile file(tmp_path("ply_scene_tex_interleaved.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_EQ(result.scene.meshes.size(), size_t{ 1 });
    const std::vector<scene::Primitive> &primitives = result.scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 3 });
    const auto image_of = [&](const scene::Primitive &primitive)
    {
        const scene::Material &material = result.scene.materials[primitive.material];
        return result.scene.images[result.scene.textures[material.phong->diffuse_texture.texture].image].uri;
    };
    const auto sources = [](const scene::Primitive &primitive)
    {
        std::vector<uint32_t> sorted = primitive.vertices.source_position;
        std::ranges::sort(sorted);
        return sorted;
    };

    ASSERT_TRUE(image_of(primitives[0]).find("ply_scene_tex_d.png") != std::string::npos);
    ASSERT_TRUE(primitives[0].polygon_sizes == (std::vector<uint32_t>{ 3, 3 }));
    ASSERT_TRUE(primitives[0].vertices.source_position == (std::vector<uint32_t>{ 0, 1, 2, 5, 6, 7 }));

    ASSERT_TRUE(image_of(primitives[1]).find("ply_scene_tex_c.png") != std::string::npos);
    ASSERT_TRUE(primitives[1].polygon_sizes == (std::vector<uint32_t>{ 4, 3 }));
    ASSERT_EQ(primitives[1].indices.size(), size_t{ 9 });
    ASSERT_TRUE(sources(primitives[1]) == (std::vector<uint32_t>{ 1, 2, 3, 4, 5 }));

    ASSERT_EQ(primitives[2].material, scene::NONE);
    ASSERT_TRUE(primitives[2].polygon_sizes == (std::vector<uint32_t>{ 3 }));
    ASSERT_TRUE(primitives[2].vertices.source_position == (std::vector<uint32_t>{ 0, 2, 4 }));
}

// Without UVs the faces take no texture, but their texnumbers must still name a TextureFile.
TEST(ply_scene, texnumber_is_checked_without_uvs)
{
    const TmpFile image(tmp_path("ply_scene_tex_nouv.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const std::string head = "ply\nformat ascii 1.0\n"
                             "comment TextureFile ply_scene_tex_nouv.png\n"
                             "element vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 2\n"
                             "property list uchar int vertex_indices\n"
                             "property int texnumber\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n";
    const TmpFile file(tmp_path("ply_scene_tex_nouv.ply"), head + "3 0 1 2 0\n3 0 2 1 -1\n");
    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_EQ(only_primitive(result.scene).material, scene::NONE);
    ASSERT_TRUE(result.scene.materials.empty());

    const TmpFile bad(tmp_path("ply_scene_tex_nouv_bad.ply"), head + "3 0 1 2 0\n3 0 2 1 1\n");
    assert_import_rejects(bad.path);
}

// With no TextureFile line a texnumber can only be -1, since there is no file for 0 to name.
TEST(ply_scene, texnumber_without_texture_files_is_checked)
{
    const std::string head = "ply\nformat ascii 1.0\n"
                             "element vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float u\nproperty float v\n"
                             "element face 2\n"
                             "property list uchar int vertex_indices\n"
                             "property int texnumber\n"
                             "end_header\n"
                             "0 0 0 0 0\n1 0 0 1 0\n0 1 0 0 1\n";
    const TmpFile file(tmp_path("ply_scene_tex_nofile.ply"), head + "3 0 1 2 -1\n3 0 2 1 -1\n");
    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_EQ(only_primitive(result.scene).material, scene::NONE);
    ASSERT_TRUE(result.scene.materials.empty());

    const TmpFile bad(tmp_path("ply_scene_tex_nofile_bad.ply"), head + "3 0 1 2 -1\n3 0 2 1 0\n");
    assert_import_rejects(bad.path);
}

// A vertex no face uses stays in the face primitive when faces split by texture, as it does
// when they do not.
TEST(ply_scene, texnumber_split_keeps_unused_vertices)
{
    const TmpFile first(tmp_path("ply_scene_tex_e.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const TmpFile second(tmp_path("ply_scene_tex_f.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const std::string text = "ply\nformat ascii 1.0\n"
                             "comment TextureFile ply_scene_tex_e.png\n"
                             "comment TextureFile ply_scene_tex_f.png\n"
                             "element vertex 5\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float u\nproperty float v\n"
                             "element face 2\n"
                             "property list uchar int vertex_indices\n"
                             "property int texnumber\n"
                             "end_header\n"
                             "0 0 0 0 0\n1 0 0 1 0\n0 1 0 0 1\n7 8 9 0.5 0.25\n1 1 0 1 1\n"
                             "3 0 1 2 0\n3 1 4 2 1\n";
    const TmpFile file(tmp_path("ply_scene_tex_unused_vertex.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_EQ(result.scene.meshes.size(), size_t{ 1 });
    const std::vector<scene::Primitive> &primitives = result.scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 2 });
    const scene::VertexData &kept = primitives[0].vertices;
    ASSERT_TRUE(kept.source_position == (std::vector<uint32_t>{ 0, 1, 2, 3 }));
    ASSERT_NEAR(kept.positions[3].x, 7.0f, 1e-6f);
    ASSERT_NEAR(kept.uvs[0].values[3].y, 0.25f, 1e-6f);
    ASSERT_TRUE(primitives[1].vertices.source_position == (std::vector<uint32_t>{ 1, 4, 2 }));
}

// A TextureFile comment in a file without faces names a texture nothing uses.
TEST(ply_scene, texture_file_without_faces)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "comment TextureFile ply_scene_tex_points.png\n"
                             "element vertex 2\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "end_header\n"
                             "0 0 0\n1 0 0\n";
    const TmpFile file(tmp_path("ply_scene_tex_points.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &points = only_primitive(result.scene);
    ASSERT_EQ(points.topology, scene::Topology::Points);
    ASSERT_EQ(points.material, scene::NONE);
    ASSERT_TRUE(result.scene.materials.empty());
}

TEST(ply_scene, gaussian_splats)
{
    std::string text = "ply\nformat ascii 1.0\n"
                       "element vertex 1\n"
                       "property float x\nproperty float y\nproperty float z\n"
                       "property float nx\nproperty float ny\nproperty float nz\n"
                       "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                       "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
                       "property float opacity\n"
                       "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    for (int i = 0; i < 9; i++)
    {
        text += "property float f_rest_" + std::to_string(i) + "\n";
    }
    // rot_0 is w in 3DGS; the scene keeps glTF's x y z w order.
    text += "end_header\n"
            "0 0 0 0 0 0 "
            "0.6931471805599453 0.6931471805599453 0.6931471805599453 "
            "2 0 0 0 0 1 0 -1 0 1 2 3 4 5 6 7 8\n";
    const TmpFile file(tmp_path("ply_scene_splats.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.topology, scene::Topology::Points);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 1 });
    ASSERT_EQ(primitive.vertices.normals.size(), size_t{ 1 });

    const scene::CustomAttribute *scale = custom_attribute(primitive, "splat:scale");
    ASSERT_TRUE(scale != nullptr);
    ASSERT_EQ(scale->components, uint32_t{ 3 });
    for (const float value : scale->values)
    {
        ASSERT_NEAR(value, 2.0f, 1e-6f);
    }

    const scene::CustomAttribute *rotation = custom_attribute(primitive, "splat:rotation");
    ASSERT_TRUE(rotation != nullptr);
    ASSERT_EQ(rotation->components, uint32_t{ 4 });
    ASSERT_NEAR(rotation->values[0], 0.0f, 1e-6f);
    ASSERT_NEAR(rotation->values[1], 0.0f, 1e-6f);
    ASSERT_NEAR(rotation->values[2], 0.0f, 1e-6f);
    ASSERT_NEAR(rotation->values[3], 1.0f, 1e-6f);

    const scene::CustomAttribute *opacity = custom_attribute(primitive, "splat:opacity");
    ASSERT_TRUE(opacity != nullptr);
    ASSERT_EQ(opacity->components, uint32_t{ 1 });
    ASSERT_NEAR(opacity->values[0], 0.5f, 1e-6f);

    const scene::CustomAttribute *sh = custom_attribute(primitive, "splat:sh");
    ASSERT_TRUE(sh != nullptr);
    ASSERT_EQ(sh->components, uint32_t{ 9 });
    const std::vector<float> expected = { 0, 3, 6, 1, 4, 7, 2, 5, 8 };
    ASSERT_EQ(sh->values.size(), expected.size());
    for (size_t i = 0; i < expected.size(); i++)
    {
        ASSERT_NEAR(sh->values[i], expected[i], 1e-6f);
    }

    constexpr float SH_BASE = 0.2820947917738781f;
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    ASSERT_TRUE(primitive.vertices.colors[0].has_alpha);
    ASSERT_NEAR(primitive.vertices.colors[0].values[0].x, 0.5f + SH_BASE, 1e-6f);
    ASSERT_NEAR(primitive.vertices.colors[0].values[0].y, 0.5f, 1e-6f);
    ASSERT_NEAR(primitive.vertices.colors[0].values[0].z, 0.5f - SH_BASE, 1e-6f);
    ASSERT_NEAR(primitive.vertices.colors[0].values[0].w, 0.5f, 1e-6f);

    std::string bad = "ply\nformat ascii 1.0\nelement vertex 1\n"
                      "property float x\nproperty float y\nproperty float z\n"
                      "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                      "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
                      "property float opacity\n"
                      "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    for (int i = 0; i < 10; i++)
    {
        bad += "property float f_rest_" + std::to_string(i) + "\n";
    }
    bad += "end_header\n0 0 0 0 0 0 0 0 0 1 0 0 0 0";
    for (int i = 0; i < 10; i++)
    {
        bad += " " + std::to_string(i);
    }
    bad += "\n";
    const TmpFile bad_file(tmp_path("ply_scene_splats_bad_rest.ply"), bad);
    assert_import_rejects(bad_file.path);
}

// The coefficients' header order does not matter: each name gives its index. A gap in the
// numbering is rejected.
TEST(ply_scene, splat_coefficients_in_any_header_order)
{
    const std::string head = "ply\nformat ascii 1.0\n"
                             "element vertex 1\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                             "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
                             "property float opacity\n"
                             "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    std::string text = head;
    std::string values;
    for (int i = 8; i >= 0; i--)
    {
        text += "property float f_rest_" + std::to_string(i) + "\n";
        values += " " + std::to_string(i);
    }
    text += "end_header\n0 0 0 0 0 0 1 0 0 0 0 0 0 0" + values + "\n";
    const TmpFile file(tmp_path("ply_scene_splats_reversed.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::CustomAttribute *sh = custom_attribute(only_primitive(result.scene), "splat:sh");
    ASSERT_TRUE(sh != nullptr);
    const std::vector<float> expected = { 0, 3, 6, 1, 4, 7, 2, 5, 8 };
    ASSERT_EQ(sh->values.size(), expected.size());
    for (size_t i = 0; i < expected.size(); i++)
    {
        ASSERT_NEAR(sh->values[i], expected[i], 1e-6f);
    }

    std::string gap = head;
    for (const int i : { 0, 1, 2, 3, 4, 5, 6, 7, 9 })
    {
        gap += "property float f_rest_" + std::to_string(i) + "\n";
    }
    gap += "end_header\n0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 2 3 4 5 6 7 9\n";
    const TmpFile gap_file(tmp_path("ply_scene_splats_gap.ply"), gap);
    assert_import_rejects(gap_file.path);
}

// The scene holds unit quaternions: 3DGS files store them unnormalized and w first. A zero
// quaternion has no rotation and becomes the identity, with a note.
TEST(ply_scene, splat_rotations_are_normalized)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 2\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                             "property float rot_0\nproperty float rot_1\nproperty float rot_2\n"
                             "property float rot_3\n"
                             "property float opacity\n"
                             "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                             "end_header\n"
                             "0 0 0 0 0 0 4 3 2 1 0 0 0 0\n"
                             "1 0 0 0 0 0 0 0 0 0 0 0 0 0\n";
    const TmpFile file(tmp_path("ply_scene_splat_rotations.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    const scene::CustomAttribute *rotation = custom_attribute(primitive, "splat:rotation");
    ASSERT_TRUE(rotation != nullptr);
    ASSERT_EQ(rotation->components, uint32_t{ 4 });
    const float length = std::sqrt(30.0f);
    const float expected[] = { 3.0f / length, 2.0f / length, 1.0f / length, 4.0f / length, 0.0f, 0.0f, 0.0f, 1.0f };
    ASSERT_EQ(rotation->values.size(), sizeof(expected) / sizeof(expected[0]));
    for (size_t i = 0; i < rotation->values.size(); i++)
    {
        ASSERT_NEAR(rotation->values[i], expected[i], 1e-6f);
    }
    const std::vector<std::string> &notes = result.diagnostics.messages();
    ASSERT_TRUE(std::ranges::find(notes, "1 splat has a zero or non-finite rotation, read as none") != notes.end());
}

// Double quaternions whose squared norm overflows or underflows still normalize to their axis.
// A NaN after a larger component is still read as no rotation.
TEST(ply_scene, splat_rotations_at_double_range_ends)
{
    const std::string text = "ply\nformat ascii 1.0\n"
                             "element vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                             "property double rot_0\nproperty double rot_1\nproperty double rot_2\n"
                             "property double rot_3\n"
                             "property float opacity\n"
                             "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                             "end_header\n"
                             "0 0 0 0 0 0 0 1e200 0 0 0 0 0 0\n"
                             "1 0 0 0 0 0 0 0 -1e-200 0 0 0 0 0\n"
                             "2 0 0 0 0 0 1 nan 0 0 0 0 0 0\n";
    const TmpFile file(tmp_path("ply_scene_splat_rotation_range.ply"), text);

    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::CustomAttribute *rotation = custom_attribute(only_primitive(result.scene), "splat:rotation");
    ASSERT_TRUE(rotation != nullptr);
    const float expected[] = { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f };
    ASSERT_EQ(rotation->values.size(), sizeof(expected) / sizeof(expected[0]));
    for (size_t i = 0; i < rotation->values.size(); i++)
    {
        ASSERT_NEAR(rotation->values[i], expected[i], 1e-6f);
    }
    const std::vector<std::string> &notes = result.diagnostics.messages();
    ASSERT_TRUE(std::ranges::find(notes, "1 splat has a zero or non-finite rotation, read as none") != notes.end());
}

TEST(ply_scene, version_without_the_encoding)
{
    const std::string text = "ply\nformat binary_little_endian 1.0\n"
                             "element vertex 1\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "end_header\n" +
                             std::string(12, '\0');
    const TmpFile file(tmp_path("ply_scene_version.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    ASSERT_TRUE(result.scene.source.version == "1.0");
    const std::vector<scene::Property> &properties = result.scene.extras.properties;
    const auto encoding =
        std::ranges::find_if(properties, [](const scene::Property &property) { return property.name == "encoding"; });
    ASSERT_TRUE(encoding != properties.end());
    ASSERT_TRUE(encoding->value == "binary_little_endian");
}

TEST(ply_scene, big_endian_binary)
{
    std::string text = triangle_fixture_header("binary_big_endian");
    const float positions[3][3] = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } };
    const float uvs[3][2] = { { 0, 0 }, { 1, 0 }, { 0, 1 } };
    for (int i = 0; i < 3; i++)
    {
        emit_f32_be(text, positions[i][0]);
        emit_f32_be(text, positions[i][1]);
        emit_f32_be(text, positions[i][2]);
        emit_f32_be(text, 0.0f);
        emit_f32_be(text, 0.0f);
        emit_f32_be(text, 1.0f);
        emit_f32_be(text, uvs[i][0]);
        emit_f32_be(text, uvs[i][1]);
        text.push_back(static_cast<char>(255));
        text.push_back(static_cast<char>(128));
        text.push_back(static_cast<char>(0));
        text.push_back(static_cast<char>(255));
    }
    text.push_back(3);
    emit_u32_be(text, 0);
    emit_u32_be(text, 1);
    emit_u32_be(text, 2);
    const TmpFile file(tmp_path("ply_scene_big_endian.ply"), text);

    check_triangle_attributes(only_primitive(import_scene_or_fail(file.path).scene));
}

namespace
{
    void emit_f64_le(std::string &out, double value)
    {
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int i = 0; i < 8; i++)
        {
            out.push_back(static_cast<char>((bits >> (i * 8)) & 0xFFU));
        }
    }

    // A unit triangle with the given vertex and face property lines and rows.
    std::string ascii_triangle(
        const std::string &vertex_properties,
        const std::string &face_properties,
        const std::array<std::string, 3> &vertex_rows,
        const std::string &face_row
    )
    {
        return "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n" +
               vertex_properties + "element face 1\nproperty list uchar int vertex_indices\n" + face_properties +
               "end_header\n0 0 0 " + vertex_rows[0] + "\n1 0 0 " + vertex_rows[1] + "\n0 1 0 " + vertex_rows[2] +
               "\n" + face_row + "\n";
    }

    // The same unit triangle in binary little endian, with nothing after the face's indices
    // unless the caller appends it.
    std::string binary_triangle_header(const std::string &vertex_properties, const std::string &face_properties)
    {
        return "ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
               "property float x\nproperty float y\nproperty float z\n" +
               vertex_properties + "element face 1\nproperty list uchar int vertex_indices\n" + face_properties +
               "end_header\n";
    }

    void emit_unit_triangle_positions(std::string &out)
    {
        for (const float value : { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f })
        {
            emit_f32_le(out, value);
        }
    }

    void emit_triangle_indices(std::string &out)
    {
        out.push_back(3);
        emit_u32_le(out, 0);
        emit_u32_le(out, 1);
        emit_u32_le(out, 2);
    }

    void check_color(const vec4 &color, float r, float g, float b)
    {
        ASSERT_NEAR(color.x, r, 1e-6f);
        ASSERT_NEAR(color.y, g, 1e-6f);
        ASSERT_NEAR(color.z, b, 1e-6f);
    }

    const vec2 &corner_uv(const scene::Primitive &primitive, size_t corner)
    {
        ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
        return primitive.vertices.uvs[0].values[primitive.indices[corner]];
    }

    size_t count_at(const scene::Primitive &primitive, float x, float y, float z)
    {
        size_t count = 0;
        for (const vec3 &position : primitive.vertices.positions)
        {
            if (position.x == x && position.y == y && position.z == z)
            {
                count++;
            }
        }
        return count;
    }

    const scene::Image &diffuse_image(const scene::Scene &scene, const scene::Primitive &primitive)
    {
        ASSERT_TRUE(primitive.material < scene.materials.size());
        const scene::Material &material = scene.materials[primitive.material];
        ASSERT_TRUE(material.phong.has_value());
        const uint32_t texture = material.phong->diffuse_texture.texture;
        ASSERT_TRUE(texture < scene.textures.size());
        ASSERT_TRUE(scene.textures[texture].image < scene.images.size());
        return scene.images[scene.textures[texture].image];
    }
} // namespace

TEST(ply_scene, vertex_color_types_and_aliases)
{
    const std::string rows = "1.0 0.5 0.0";
    const TmpFile alias(
        tmp_path("ply_scene_color_alias.ply"), ascii_triangle(
                                                   "property uchar r\nproperty uchar g\nproperty uchar b\n", "",
                                                   { "10 20 30", "10 20 30", "10 20 30" }, "3 0 1 2"
                                               )
    );
    const importer::ImportResult alias_result = import_scene_or_fail(alias.path);
    const scene::Primitive &alias_primitive = only_primitive(alias_result.scene);
    ASSERT_EQ(alias_primitive.vertices.colors.size(), size_t{ 1 });
    ASSERT_FALSE(alias_primitive.vertices.colors[0].has_alpha);
    check_color(alias_primitive.vertices.colors[0].values[0], 10.0f / 255.0f, 20.0f / 255.0f, 30.0f / 255.0f);

    // Float colors are already in [0, 1] and are not divided.
    const TmpFile floats(
        tmp_path("ply_scene_color_float.ply"),
        ascii_triangle(
            "property float red\nproperty float green\nproperty float blue\n", "", { rows, rows, rows }, "3 0 1 2"
        )
    );
    const importer::ImportResult float_result = import_scene_or_fail(floats.path);
    check_color(only_primitive(float_result.scene).vertices.colors[0].values[2], 1.0f, 0.5f, 0.0f);

    const TmpFile shorts(
        tmp_path("ply_scene_color_ushort.ply"),
        ascii_triangle(
            "property ushort red\nproperty ushort green\nproperty ushort blue\nproperty ushort alpha\n", "",
            { "65535 32768 0 32768", "65535 32768 0 32768", "65535 32768 0 32768" }, "3 0 1 2"
        )
    );
    const importer::ImportResult short_result = import_scene_or_fail(shorts.path);
    const scene::ColorSet &short_colors = only_primitive(short_result.scene).vertices.colors[0];
    ASSERT_TRUE(short_colors.has_alpha);
    check_color(short_colors.values[0], 1.0f, 32768.0f / 65535.0f, 0.0f);
    ASSERT_NEAR(short_colors.values[0].w, 32768.0f / 65535.0f, 1e-6f);

    std::string doubles =
        binary_triangle_header("property double red\nproperty double green\nproperty double blue\n", "");
    for (int i = 0; i < 3; i++)
    {
        emit_f32_le(doubles, static_cast<float>(i));
        emit_f32_le(doubles, 0.0f);
        emit_f32_le(doubles, 0.0f);
        emit_f64_le(doubles, 0.2);
        emit_f64_le(doubles, 0.4);
        emit_f64_le(doubles, 0.6);
    }
    emit_triangle_indices(doubles);
    const TmpFile double_file(tmp_path("ply_scene_color_double.ply"), doubles);
    const importer::ImportResult double_result = import_scene_or_fail(double_file.path);
    check_color(only_primitive(double_result.scene).vertices.colors[0].values[1], 0.2f, 0.4f, 0.6f);
}

TEST(ply_scene, face_color_types_and_aliases)
{
    const TmpFile alias(
        tmp_path("ply_scene_face_alias.ply"),
        ascii_triangle(
            "", "property uchar r\nproperty uchar g\nproperty uchar b\n", { "", "", "" }, "3 0 1 2 100 150 200"
        )
    );
    const importer::ImportResult alias_result = import_scene_or_fail(alias.path);
    const scene::Primitive &alias_primitive = only_primitive(alias_result.scene);
    ASSERT_TRUE(alias_primitive.vertices.colors.empty());
    ASSERT_EQ(alias_primitive.faces.colors.size(), size_t{ 1 });
    check_color(alias_primitive.faces.colors[0], 100.0f / 255.0f, 150.0f / 255.0f, 200.0f / 255.0f);

    std::string bytes = binary_triangle_header("", "property uchar red\nproperty uchar green\nproperty uchar blue\n");
    emit_unit_triangle_positions(bytes);
    emit_triangle_indices(bytes);
    bytes.push_back(static_cast<char>(0));
    bytes.push_back(static_cast<char>(0));
    bytes.push_back(static_cast<char>(255));
    const TmpFile binary(tmp_path("ply_scene_face_binary.ply"), bytes);
    const importer::ImportResult binary_result = import_scene_or_fail(binary.path);
    check_color(only_primitive(binary_result.scene).faces.colors[0], 0.0f, 0.0f, 1.0f);

    std::string doubles =
        binary_triangle_header("", "property double red\nproperty double green\nproperty double blue\n");
    emit_unit_triangle_positions(doubles);
    emit_triangle_indices(doubles);
    emit_f64_le(doubles, 1.0);
    emit_f64_le(doubles, 0.5);
    emit_f64_le(doubles, 0.0);
    const TmpFile double_file(tmp_path("ply_scene_face_double.ply"), doubles);
    const importer::ImportResult double_result = import_scene_or_fail(double_file.path);
    check_color(only_primitive(double_result.scene).faces.colors[0], 1.0f, 0.5f, 0.0f);
}

// Face colors do not replace what the vertices carry: authored normals (pointing against the
// winding on purpose), per-vertex UVs and per-vertex colors all stay beside them.
TEST(ply_scene, face_colors_keep_vertex_attributes)
{
    const TmpFile normals(
        tmp_path("ply_scene_face_color_normals.ply"),
        ascii_triangle(
            "property float nx\nproperty float ny\nproperty float nz\n",
            "property uchar red\nproperty uchar green\nproperty uchar blue\n", { "0 0 -1", "0 0 -1", "0 0 -1" },
            "3 0 1 2 255 0 0"
        )
    );
    const importer::ImportResult normal_result = import_scene_or_fail(normals.path);
    const scene::Primitive &normal_primitive = only_primitive(normal_result.scene);
    ASSERT_EQ(normal_primitive.vertices.normals.size(), size_t{ 3 });
    for (const vec3 &normal : normal_primitive.vertices.normals)
    {
        ASSERT_NEAR(normal.z, -1.0f, 1e-6f);
    }
    ASSERT_TRUE(normal_primitive.vertices.uvs.empty());
    ASSERT_EQ(normal_primitive.faces.colors.size(), size_t{ 1 });

    const TmpFile uvs(
        tmp_path("ply_scene_face_color_uvs.ply"),
        ascii_triangle(
            "property float s\nproperty float t\n", "property uchar red\nproperty uchar green\nproperty uchar blue\n",
            { "0.1 0.2", "0.3 0.4", "0.5 0.6" }, "3 0 1 2 255 0 0"
        )
    );
    const importer::ImportResult uv_result = import_scene_or_fail(uvs.path);
    const scene::Primitive &uv_primitive = only_primitive(uv_result.scene);
    ASSERT_EQ(uv_primitive.vertices.uvs.size(), size_t{ 1 });
    ASSERT_NEAR(uv_primitive.vertices.uvs[0].values[1].x, 0.3f, 1e-6f);
    ASSERT_NEAR(uv_primitive.vertices.uvs[0].values[1].y, 0.4f, 1e-6f);
    ASSERT_EQ(uv_primitive.faces.colors.size(), size_t{ 1 });

    const TmpFile both(
        tmp_path("ply_scene_face_and_vertex_colors.ply"),
        ascii_triangle(
            "property uchar red\nproperty uchar green\nproperty uchar blue\n",
            "property uchar red\nproperty uchar green\nproperty uchar blue\n", { "255 0 0", "0 255 0", "0 0 255" },
            "3 0 1 2 0 0 0"
        )
    );
    const importer::ImportResult both_result = import_scene_or_fail(both.path);
    const scene::Primitive &both_primitive = only_primitive(both_result.scene);
    ASSERT_EQ(both_primitive.vertices.colors.size(), size_t{ 1 });
    check_color(both_primitive.vertices.colors[0].values[0], 1.0f, 0.0f, 0.0f);
    check_color(both_primitive.vertices.colors[0].values[1], 0.0f, 1.0f, 0.0f);
    check_color(both_primitive.vertices.colors[0].values[2], 0.0f, 0.0f, 1.0f);
    ASSERT_EQ(both_primitive.faces.colors.size(), size_t{ 1 });
    check_color(both_primitive.faces.colors[0], 0.0f, 0.0f, 0.0f);
}

TEST(ply_scene, int_face_colors_are_rejected)
{
    const TmpFile file(
        tmp_path("ply_scene_face_color_int.ply"),
        ascii_triangle(
            "", "property int red\nproperty int green\nproperty int blue\n", { "", "", "" }, "3 0 1 2 255 0 0"
        )
    );
    assert_import_rejects(file.path);
}

TEST(ply_scene, uv_property_aliases)
{
    const std::array<std::string, 3> rows = { "0.1 0.2", "0.3 0.4", "0.5 0.6" };
    for (const char *names :
         { "property float s\nproperty float t\n", "property float texture_u\nproperty float texture_v\n" })
    {
        const TmpFile file(tmp_path("ply_scene_uv_alias.ply"), ascii_triangle(names, "", rows, "3 0 1 2"));
        const importer::ImportResult result = import_scene_or_fail(file.path);
        const scene::Primitive &primitive = only_primitive(result.scene);
        ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
        ASSERT_NEAR(primitive.vertices.uvs[0].values[0].x, 0.1f, 1e-6f);
        ASSERT_NEAR(primitive.vertices.uvs[0].values[0].y, 0.2f, 1e-6f);
        ASSERT_NEAR(primitive.vertices.uvs[0].values[2].x, 0.5f, 1e-6f);
    }
}

TEST(ply_scene, vertex_index_singular_name)
{
    const std::string text = "ply\nformat ascii 1.0\nelement vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 1\nproperty list uchar int vertex_index\nend_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
    const TmpFile file(tmp_path("ply_scene_vertex_index.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.topology, scene::Topology::Triangles);
    ASSERT_TRUE(primitive.indices == (std::vector<uint32_t>{ 0, 1, 2 }));
}

TEST(ply_scene, binary_face_index_types)
{
    for (const char *type : { "uchar", "char", "ushort", "short", "uint", "int" })
    {
        const std::string name = type;
        std::string bytes = "ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
                            "property float x\nproperty float y\nproperty float z\n"
                            "element face 1\nproperty list uchar " +
                            name + " vertex_indices\nend_header\n";
        emit_unit_triangle_positions(bytes);
        bytes.push_back(3);
        const size_t width = (name == "uchar" || name == "char") ? 1 : (name == "ushort" || name == "short") ? 2 : 4;
        for (uint32_t index = 0; index < 3; index++)
        {
            for (size_t b = 0; b < width; b++)
            {
                bytes.push_back(static_cast<char>(b == 0 ? index : 0));
            }
        }
        const TmpFile file(tmp_path("ply_scene_index_type.ply"), bytes);
        const importer::ImportResult result = import_scene_or_fail(file.path);
        ASSERT_TRUE(only_primitive(result.scene).indices == (std::vector<uint32_t>{ 0, 1, 2 }));
    }
}

TEST(ply_scene, header_errors_are_rejected)
{
    const std::string elements = "element vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                                 "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
                                 "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
    // NumPy's byte-order spelling is not a PLY format, and neither a missing nor an unknown
    // format may default to ASCII.
    for (const std::string &text :
         { "ply\nformat bogus_nonsense 1.0\n" + elements, "ply\nformat binary_< 1.0\n" + elements, "ply\n" + elements,
           std::string("ply\nformat\nelement vertex 0\nend_header\n") })
    {
        const TmpFile file(tmp_path("ply_scene_header_error.ply"), text);
        assert_import_rejects(file.path);
    }
}

TEST(ply_scene, missing_or_unusable_vertex_data_is_rejected)
{
    const TmpFile no_vertices(
        tmp_path("ply_scene_no_vertices.ply"),
        "ply\nformat ascii 1.0\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n3 0 1 2\n"
    );
    assert_import_rejects(no_vertices.path);

    const TmpFile no_position(
        tmp_path("ply_scene_no_position.ply"), "ply\nformat ascii 1.0\nelement vertex 3\nproperty float dummy\n"
                                               "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
                                               "0\n0\n0\n3 0 1 2\n"
    );
    assert_import_rejects(no_position.path);

    const TmpFile zero_vertices(
        tmp_path("ply_scene_zero_vertices.ply"), "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\n"
                                                 "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
    );
    assert_import_rejects(zero_vertices.path);

    const TmpFile negative(
        tmp_path("ply_scene_negative_count.ply"), "ply\nformat binary_little_endian 1.0\nelement vertex -1\n"
                                                  "property float x\nelement face 1\n"
                                                  "property list uchar int vertex_indices\nend_header\n"
    );
    assert_import_rejects(negative.path);

    assert_import_rejects(tmp_path("ply_scene_no_such_file.ply"));
}

// Vertex rows without faces are points, so an empty face element leaves them as points too.
TEST(ply_scene, zero_faces_leave_points)
{
    const std::string text = "ply\nformat ascii 1.0\nelement vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n";
    const TmpFile file(tmp_path("ply_scene_zero_faces.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.topology, scene::Topology::Points);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
}

TEST(ply_scene, non_finite_float_attributes_are_rejected)
{
    std::string position = binary_triangle_header("", "");
    emit_u32_le(position, 0x7F800000U); // +inf
    for (const float value : { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f })
    {
        emit_f32_le(position, value);
    }
    emit_triangle_indices(position);
    const TmpFile position_file(tmp_path("ply_scene_inf_position.ply"), position);
    assert_import_rejects(position_file.path);

    std::string uv = binary_triangle_header("property float s\nproperty float t\n", "");
    const float corners[3][3] = { { -1, -1, 0 }, { 1, -1, 0 }, { 0, 1, 0 } };
    for (int i = 0; i < 3; i++)
    {
        for (const float c : corners[i])
        {
            emit_f32_le(uv, c);
        }
        if (i == 0)
        {
            emit_u32_le(uv, 0x7FC00000U); // quiet NaN
        }
        else
        {
            emit_f32_le(uv, 0.0f);
        }
        emit_f32_le(uv, 0.0f);
    }
    emit_triangle_indices(uv);
    const TmpFile uv_file(tmp_path("ply_scene_nan_uv.ply"), uv);
    assert_import_rejects(uv_file.path);
}

// One bad index rejects the whole file, whatever else the faces carry.
TEST(ply_scene, out_of_range_index_rejects_with_face_data)
{
    const std::string head = "ply\nformat ascii 1.0\nelement vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n";
    const std::string rows = "0 0 0\n1 0 0\n0 1 0\n";
    const std::vector<std::string> texts = {
        head +
            "element face 1\nproperty list uchar int vertex_indices\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" +
            rows + "3 0 1 99 255 0 0\n",
        head + "element face 2\nproperty list uchar int vertex_indices\nend_header\n" + rows + "3 0 1 2\n3 0 1 99\n",
        head +
            "element face 2\nproperty list uchar int vertex_indices\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" +
            rows + "3 0 1 2 255 0 0\n3 0 1 99 0 255 0\n",
        head +
            "element face 1\nproperty list uchar int vertex_indices\nproperty list uchar float texcoord\n"
            "end_header\n" +
            rows + "3 0 1 99  6 0 0 1 0 0 1\n",
    };
    for (const std::string &text : texts)
    {
        const TmpFile file(tmp_path("ply_scene_bad_index.ply"), text);
        assert_import_rejects(file.path);
    }
}

TEST(ply_scene, per_corner_uvs_follow_corner_order)
{
    for (const char *name : { "texcoord", "texture_uv" })
    {
        const std::string text = "ply\nformat ascii 1.0\nelement vertex 3\n"
                                 "property float x\nproperty float y\nproperty float z\n"
                                 "element face 1\nproperty list uchar int vertex_indices\n"
                                 "property list uchar float " +
                                 std::string(name) +
                                 "\nend_header\n"
                                 "0 0 0\n1 0 0\n0 1 0\n"
                                 "3 0 1 2  6 0.1 0.2 0.3 0.4 0.5 0.6\n";
        const TmpFile file(tmp_path("ply_scene_corner_uvs.ply"), text);
        const importer::ImportResult result = import_scene_or_fail(file.path);
        const scene::Primitive &primitive = only_primitive(result.scene);
        ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
        ASSERT_NEAR(corner_uv(primitive, 0).x, 0.1f, 1e-6f);
        ASSERT_NEAR(corner_uv(primitive, 0).y, 0.2f, 1e-6f);
        ASSERT_NEAR(corner_uv(primitive, 1).x, 0.3f, 1e-6f);
        ASSERT_NEAR(corner_uv(primitive, 1).y, 0.4f, 1e-6f);
        ASSERT_NEAR(corner_uv(primitive, 2).x, 0.5f, 1e-6f);
        ASSERT_NEAR(corner_uv(primitive, 2).y, 0.6f, 1e-6f);
    }
}

TEST(ply_scene, per_corner_uvs_in_binary)
{
    for (const bool big_endian : { false, true })
    {
        for (const bool doubles : { false, true })
        {
            std::string bytes = std::string("ply\nformat ") +
                                (big_endian ? "binary_big_endian" : "binary_little_endian") +
                                " 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                                "element face 1\nproperty list uchar int vertex_indices\n"
                                "property list uchar " +
                                (doubles ? "double" : "float") + " texcoord\nend_header\n";
            for (const float value : { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f })
            {
                big_endian ? emit_f32_be(bytes, value) : emit_f32_le(bytes, value);
            }
            bytes.push_back(3);
            for (uint32_t index = 0; index < 3; index++)
            {
                big_endian ? emit_u32_be(bytes, index) : emit_u32_le(bytes, index);
            }
            bytes.push_back(6);
            for (const double value : { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 })
            {
                if (doubles && !big_endian)
                {
                    emit_f64_le(bytes, value);
                }
                else if (doubles)
                {
                    std::string little;
                    emit_f64_le(little, value);
                    bytes.append(little.rbegin(), little.rend());
                }
                else
                {
                    big_endian ? emit_f32_be(bytes, static_cast<float>(value))
                               : emit_f32_le(bytes, static_cast<float>(value));
                }
            }
            const TmpFile file(tmp_path("ply_scene_corner_uvs_binary.ply"), bytes);
            const importer::ImportResult result = import_scene_or_fail(file.path);
            const scene::Primitive &primitive = only_primitive(result.scene);
            ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
            ASSERT_NEAR(corner_uv(primitive, 0).x, 0.1f, 1e-6f);
            ASSERT_NEAR(corner_uv(primitive, 2).y, 0.6f, 1e-6f);
        }
    }
}

TEST(ply_scene, per_corner_uvs_on_polygons)
{
    const std::string head = "ply\nformat ascii 1.0\nelement vertex 4\n"
                             "property float x\nproperty float y\nproperty float z\n";
    const std::string face_properties = "property list uchar int vertex_indices\nproperty list uchar float texcoord\n"
                                        "end_header\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n";

    const TmpFile quad(
        tmp_path("ply_scene_corner_uv_quad.ply"),
        head + "element face 1\n" + face_properties + "4 0 1 2 3  8 0 0 1 0 1 1 0 1\n"
    );
    const importer::ImportResult quad_result = import_scene_or_fail(quad.path);
    const scene::Primitive &quad_primitive = only_primitive(quad_result.scene);
    ASSERT_EQ(quad_primitive.vertices.positions.size(), size_t{ 4 });
    ASSERT_EQ(quad_primitive.indices.size(), size_t{ 6 });
    ASSERT_TRUE(quad_primitive.polygon_sizes == (std::vector<uint32_t>{ 4 }));
    ASSERT_NEAR(primitive_area(quad_primitive), 1.0, 1e-6);

    // The quad's u is its position's x plus 2, so it shares no vertex with the triangle and its
    // vertex numbers are not the file's.
    const TmpFile mixed(
        tmp_path("ply_scene_corner_uv_mixed.ply"),
        head + "element face 2\n" + face_properties + "3 0 1 2  6 0 0 1 0 1 1\n4 0 1 2 3  8 2 0 3 0 3 1 2 1\n"
    );
    const importer::ImportResult mixed_result = import_scene_or_fail(mixed.path);
    const scene::Primitive &mixed_primitive = only_primitive(mixed_result.scene);
    ASSERT_EQ(mixed_primitive.indices.size(), size_t{ 9 });
    ASSERT_TRUE(mixed_primitive.polygon_sizes == (std::vector<uint32_t>{ 3, 4 }));
    ASSERT_NEAR(primitive_area(mixed_primitive), 1.5, 1e-6);
    for (size_t i = 0; i < 9; i++)
    {
        const float x = mixed_primitive.vertices.positions[mixed_primitive.indices[i]].x;
        ASSERT_NEAR(corner_uv(mixed_primitive, i).x, i < 3 ? x : x + 2.0f, 1e-6f);
    }

    // Corners that agree on position and UV share one vertex.
    const TmpFile shared(
        tmp_path("ply_scene_corner_uv_shared.ply"),
        head + "element face 2\n" + face_properties + "3 0 1 2  6 0 0 1 0 1 1\n3 0 2 3  6 0 0 1 1 0 1\n"
    );
    const importer::ImportResult shared_result = import_scene_or_fail(shared.path);
    const scene::Primitive &shared_primitive = only_primitive(shared_result.scene);
    ASSERT_EQ(shared_primitive.vertices.positions.size(), size_t{ 4 });
    ASSERT_EQ(count_at(shared_primitive, 0, 0, 0), size_t{ 1 });
    ASSERT_EQ(count_at(shared_primitive, 1, 1, 0), size_t{ 1 });

    const TmpFile wrong_count(
        tmp_path("ply_scene_corner_uv_count.ply"), "ply\nformat ascii 1.0\nelement vertex 3\n"
                                                   "property float x\nproperty float y\nproperty float z\n"
                                                   "element face 1\n" +
                                                       face_properties.substr(0, face_properties.find("0 0 0")) +
                                                       "0 0 0\n1 0 0\n0 1 0\n3 0 1 2  5 0 0 1 0 1\n"
    );
    assert_import_rejects(wrong_count.path);
}

// Per-corner UVs win over per-vertex ones, which hold a value no corner uses.
TEST(ply_scene, per_corner_uvs_override_vertex_uvs)
{
    const std::string text = "ply\nformat ascii 1.0\nelement vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float s\nproperty float t\n"
                             "element face 1\nproperty list uchar int vertex_indices\n"
                             "property list uchar float texcoord\nend_header\n"
                             "0 0 0  0.9 0.9\n1 0 0  0.9 0.9\n0 1 0  0.9 0.9\n"
                             "3 0 1 2  6 0.1 0.2 0.3 0.4 0.5 0.6\n";
    const TmpFile file(tmp_path("ply_scene_corner_uv_override.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    for (const vec2 &uv : primitive.vertices.uvs[0].values)
    {
        ASSERT_TRUE(uv.x < 0.7f);
        ASSERT_TRUE(uv.y < 0.7f);
    }
}

// Corners split along a UV seam copy every other attribute from the PLY vertex they came from.
TEST(ply_scene, per_corner_uv_seams_copy_vertex_attributes)
{
    const std::string text = "ply\nformat ascii 1.0\nelement vertex 4\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "property float nx\nproperty float ny\nproperty float nz\n"
                             "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                             "element face 2\nproperty list uchar int vertex_indices\n"
                             "property list uchar float texcoord\nend_header\n"
                             "0 0 0  0 0 1  255 0 0\n1 0 0  0 0 1  0 255 0\n"
                             "1 1 0  0 0 1  0 0 255\n0 1 0  0 0 1  255 255 0\n"
                             "3 0 1 2  6 0 0 1 0 1 1\n"
                             "3 0 2 3  6 0.5 0.5 0.5 0.5 0 1\n";
    const TmpFile file(tmp_path("ply_scene_seam_attributes.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 6 });
    ASSERT_EQ(count_at(primitive, 0, 0, 0), size_t{ 2 });
    ASSERT_EQ(count_at(primitive, 1, 1, 0), size_t{ 2 });
    ASSERT_EQ(primitive.vertices.normals.size(), size_t{ 6 });
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    for (size_t i = 0; i < primitive.vertices.positions.size(); i++)
    {
        ASSERT_NEAR(primitive.vertices.normals[i].z, 1.0f, 1e-6f);
        const vec3 &position = primitive.vertices.positions[i];
        const vec4 &color = primitive.vertices.colors[0].values[i];
        if (position.x == 0.0f && position.y == 0.0f)
        {
            check_color(color, 1.0f, 0.0f, 0.0f);
        }
        else if (position.x == 1.0f && position.y == 1.0f)
        {
            check_color(color, 0.0f, 0.0f, 1.0f);
        }
    }
}

TEST(ply_scene, per_corner_uvs_with_face_colors)
{
    const std::string text = "ply\nformat ascii 1.0\nelement vertex 3\n"
                             "property float x\nproperty float y\nproperty float z\n"
                             "element face 1\nproperty list uchar int vertex_indices\n"
                             "property list uchar float texcoord\n"
                             "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                             "0 0 0\n1 0 0\n0 1 0\n"
                             "3 0 1 2  6 0.1 0.2 0.3 0.4 0.5 0.6  255 0 0\n";
    const TmpFile file(tmp_path("ply_scene_corner_uv_face_color.ply"), text);
    const importer::ImportResult result = import_scene_or_fail(file.path);
    const scene::Primitive &primitive = only_primitive(result.scene);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_NEAR(corner_uv(primitive, 0).x, 0.1f, 1e-6f);
    ASSERT_NEAR(corner_uv(primitive, 0).y, 0.2f, 1e-6f);
    ASSERT_NEAR(corner_uv(primitive, 1).x, 0.3f, 1e-6f);
    ASSERT_NEAR(corner_uv(primitive, 2).x, 0.5f, 1e-6f);
    ASSERT_EQ(primitive.faces.colors.size(), size_t{ 1 });
    check_color(primitive.faces.colors[0], 1.0f, 0.0f, 0.0f);
}

TEST(ply_scene, texture_file_decodes_beside_the_model)
{
    const std::string vertex_uvs = "property float u\nproperty float v\n";
    const std::array<std::string, 3> uv_rows = { "0 0", "1 0", "0 1" };
    const auto check_red = [](const importer::ImportResult &result)
    {
        const scene::Image &image = diffuse_image(result.scene, only_primitive(result.scene));
        ASSERT_EQ(image.levels.size(), size_t{ 1 });
        ASSERT_EQ(image.levels[0].pixels.size(), size_t{ 4 });
        ASSERT_EQ(image.levels[0].pixels[0], uint8_t{ 255 });
        ASSERT_EQ(image.levels[0].pixels[1], uint8_t{ 0 });
        ASSERT_EQ(image.levels[0].pixels[2], uint8_t{ 0 });
    };

    // The whole rest of the comment is the file name, spaces included.
    const TmpFile spaced(tmp_path("ply scene spaced.bmp"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const TmpFile spaced_model(
        tmp_path("ply_scene_spaced_texture.ply"),
        "ply\nformat ascii 1.0\ncomment TextureFile ply scene spaced.bmp\n" +
            ascii_triangle(vertex_uvs, "", uv_rows, "3 0 1 2").substr(std::string("ply\nformat ascii 1.0\n").size())
    );
    check_red(import_scene_or_fail(spaced_model.path));

    const TmpFile corner(tmp_path("ply_scene_corner_texture.bmp"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const TmpFile corner_model(
        tmp_path("ply_scene_corner_texture.ply"), "ply\nformat ascii 1.0\ncomment TextureFile "
                                                  "ply_scene_corner_texture.bmp\nelement vertex 3\n"
                                                  "property float x\nproperty float y\nproperty float z\n"
                                                  "element face 1\nproperty list uchar int vertex_indices\n"
                                                  "property list uchar float texcoord\nend_header\n"
                                                  "0 0 0\n1 0 0\n0 1 0\n3 0 1 2  6 0.1 0.2 0.3 0.4 0.5 0.6\n"
    );
    check_red(import_scene_or_fail(corner_model.path));

    std::string binary =
        "ply\nformat binary_little_endian 1.0\ncomment TextureFile ply_scene_corner_texture.bmp\n" +
        binary_triangle_header(vertex_uvs, "").substr(std::string("ply\nformat binary_little_endian 1.0\n").size());
    const float rows[3][5] = { { 0, 0, 0, 0, 0 }, { 1, 0, 0, 1, 0 }, { 0, 1, 0, 0, 1 } };
    for (const auto &row : rows)
    {
        for (const float value : row)
        {
            emit_f32_le(binary, value);
        }
    }
    emit_triangle_indices(binary);
    const TmpFile binary_model(tmp_path("ply_scene_binary_texture.ply"), binary);
    check_red(import_scene_or_fail(binary_model.path));
}

// Without a texnumber property every face uses the first TextureFile, here the one that exists.
TEST(ply_scene, first_texture_file_without_texnumber)
{
    const TmpFile image(tmp_path("ply_scene_first_texture.bmp"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const TmpFile model(
        tmp_path("ply_scene_first_texture.ply"),
        "ply\nformat ascii 1.0\ncomment TextureFile ply_scene_first_texture.bmp\n"
        "comment TextureFile ply_scene_no_such_texture.bmp\n" +
            ascii_triangle("property float u\nproperty float v\n", "", { "0 0", "1 0", "0 1" }, "3 0 1 2")
                .substr(std::string("ply\nformat ascii 1.0\n").size())
    );
    const importer::ImportResult result = import_scene_or_fail(model.path);
    const scene::Image &image_used = diffuse_image(result.scene, only_primitive(result.scene));
    ASSERT_TRUE(image_used.uri.find("ply_scene_first_texture.bmp") != std::string::npos);
    ASSERT_EQ(image_used.levels.size(), size_t{ 1 });
}

// A TextureFile that does not exist still loads the model, with the image left undecoded.
TEST(ply_scene, missing_texture_file_is_not_fatal)
{
    const TmpFile model(
        tmp_path("ply_scene_missing_texture.ply"),
        "ply\nformat ascii 1.0\ncomment TextureFile ply_scene_texture_does_not_exist.bmp\n" +
            ascii_triangle("property float u\nproperty float v\n", "", { "0 0", "1 0", "0 1" }, "3 0 1 2")
                .substr(std::string("ply\nformat ascii 1.0\n").size())
    );
    const importer::ImportResult result = import_scene_or_fail(model.path);
    ASSERT_EQ(result.scene.images.size(), size_t{ 1 });
    ASSERT_TRUE(result.scene.images[0].levels.empty());
}

TEST(ply_scene, uvs_without_texture_file_make_no_material)
{
    const TmpFile model(
        tmp_path("ply_scene_uvs_no_texture.ply"),
        ascii_triangle("property float u\nproperty float v\n", "", { "0 0", "1 0", "0 1" }, "3 0 1 2")
    );
    const importer::ImportResult result = import_scene_or_fail(model.path);
    ASSERT_EQ(only_primitive(result.scene).material, scene::NONE);
    ASSERT_TRUE(result.scene.materials.empty());
    ASSERT_TRUE(result.scene.textures.empty());
}
