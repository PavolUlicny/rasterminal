#include "tests/inline_bmp.h"
#include "tests/loader_util.h"
#include "tests/test.h"

#include "src/import/import.h"
#include "src/scene/attributes.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
    ASSERT_TRUE(
        std::find(notes.begin(), notes.end(), "ignored vertex property 'splat:scale': the name is reserved") !=
        notes.end()
    );
    ASSERT_TRUE(
        std::find(notes.begin(), notes.end(), "ignored vertex property 'skin:dq_weight': the name is reserved") !=
        notes.end()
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
    for (size_t i = 0; i < primitive.vertices.positions.size(); i++)
    {
        const double x = origin.x + static_cast<double>(primitive.vertices.positions[i].x);
        const double y = origin.y + static_cast<double>(primitive.vertices.positions[i].y);
        const double z = origin.z + static_cast<double>(primitive.vertices.positions[i].z);
        ASSERT_NEAR(x, expected[i][0], 1e-6 * expected[i][0]);
        ASSERT_NEAR(y, expected[i][1], 1e-6 * expected[i][1]);
        ASSERT_NEAR(z, expected[i][2], 1e-6 * expected[i][2]);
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
        std::sort(sorted.begin(), sorted.end());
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
    ASSERT_TRUE(
        std::find(notes.begin(), notes.end(), "1 splat has a zero or non-finite rotation, read as none") != notes.end()
    );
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
    ASSERT_TRUE(
        std::find(notes.begin(), notes.end(), "1 splat has a zero or non-finite rotation, read as none") != notes.end()
    );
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
    const auto encoding = std::find_if(
        properties.begin(), properties.end(),
        [](const scene::Property &property) { return property.name == "encoding"; }
    );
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
