#include "tests/loader_util.h"
#include "tests/test.h"

#include "src/import/import.h"
#include "src/scene/scene.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace
{
    // Binary STL payload built record by record; finish() writes the triangle count at offset 80.
    struct BinaryStl
    {
        std::string bytes;
        uint32_t triangles = 0;

        explicit BinaryStl(std::string header = "test binary") : bytes(std::move(header))
        {
            bytes.resize(80, ' ');
            emit_u32_le(bytes, 0);
        }

        void add(const std::array<float, 3> &normal, const std::array<float, 9> &corners, uint16_t attribute = 0)
        {
            for (float value : normal)
            {
                emit_f32_le(bytes, value);
            }
            for (float value : corners)
            {
                emit_f32_le(bytes, value);
            }
            bytes.push_back(static_cast<char>(attribute & 0xFFU));
            bytes.push_back(static_cast<char>(attribute >> 8U));
            triangles++;
        }

        [[nodiscard]] std::string finish() const
        {
            std::string out = bytes;
            out[80] = static_cast<char>(triangles & 0xFFU);
            out[81] = static_cast<char>((triangles >> 8U) & 0xFFU);
            out[82] = static_cast<char>((triangles >> 16U) & 0xFFU);
            out[83] = static_cast<char>((triangles >> 24U) & 0xFFU);
            return out;
        }
    };

    std::string ascii_facet(const std::string &normal, const std::string &a, const std::string &b, const std::string &c)
    {
        return "facet normal " + normal + "\n  outer loop\n    vertex " + a + "\n    vertex " + b + "\n    vertex " +
               c + "\n  endloop\nendfacet\n";
    }

    scene::Scene import_scene_or_fail(const std::string &path)
    {
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import_scene(\"" + path + "\") failed: " + result.error);
        }
        return std::move(result.scene);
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

    std::string encoding_of(const scene::Scene &scene)
    {
        for (const scene::Property &property : scene.extras.properties)
        {
            if (property.name == "encoding")
            {
                return property.value;
            }
        }
        return {};
    }

    const scene::Primitive &only_primitive(const scene::Scene &scene)
    {
        ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
        ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 1 });
        return scene.meshes[0].primitives[0];
    }
} // namespace

TEST(stl_scene, binary_shares_equal_positions)
{
    BinaryStl file;
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 1, 1, 0 });
    file.add({ 0.0f, 0.0f, 2.0f }, { 0, 0, 0, 1, 1, 0, 0, 1, 0 });
    TmpFile stl(tmp_path("stl_scene_share.stl"), file.finish());

    const scene::Scene scene = import_scene_or_fail(stl.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.topology, scene::Topology::Triangles);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 4 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 6 });

    const std::array<uint32_t, 6> expected = { 0, 1, 2, 0, 2, 3 };
    for (size_t i = 0; i < expected.size(); i++)
    {
        ASSERT_EQ(primitive.indices[i], expected[i]);
    }

    ASSERT_EQ(primitive.faces.normals.size(), size_t{ 2 });
    ASSERT_NEAR(primitive.faces.normals[0].z, 1.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.normals[1].z, 2.0f, 1e-6f);
}

TEST(stl_scene, degenerate_and_repeated_triangles_are_kept)
{
    BinaryStl file;
    file.add({ 0.0f, 0.0f, 1.0f }, { 5, 5, 5, 5, 5, 5, 5, 5, 5 });
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
    TmpFile stl(tmp_path("stl_scene_degenerate.stl"), file.finish());

    const scene::Scene scene = import_scene_or_fail(stl.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 4 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 9 });

    const std::array<uint32_t, 9> expected = { 0, 0, 0, 1, 2, 3, 1, 2, 3 };
    for (size_t i = 0; i < expected.size(); i++)
    {
        ASSERT_EQ(primitive.indices[i], expected[i]);
    }
}

TEST(stl_scene, negative_zero_shares_with_zero)
{
    BinaryStl file;
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    file.add({ 0.0f, 0.0f, 1.0f }, { -0.0f, 0, 0, -0.0f, 0, 0, -0.0f, 0, 0 });
    TmpFile stl(tmp_path("stl_scene_negative_zero.stl"), file.finish());

    const scene::Scene scene = import_scene_or_fail(stl.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 1 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 6 });
}

TEST(stl_scene, root_node_carries_the_zup_rotation)
{
    BinaryStl binary;
    binary.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 1, 1, 0, 0, 0, 1, 0 });
    TmpFile binary_file(tmp_path("stl_scene_rotation_bin.stl"), binary.finish());

    const std::string ascii = "solid part\n" + ascii_facet("0 0 1", "0 0 1", "1 0 0", "0 1 0") + "endsolid part\n";
    TmpFile ascii_file(tmp_path("stl_scene_rotation_ascii.stl"), ascii);

    const auto check = [](const scene::Scene &scene, const char *encoding)
    {
        ASSERT_TRUE(scene.source.format == "STL");
        ASSERT_TRUE(scene.source.version.empty());
        ASSERT_TRUE(encoding_of(scene) == encoding);
        ASSERT_EQ(scene.source.up, scene::Axis::Unknown);
        ASSERT_EQ(scene.source.handedness, scene::Handedness::Right);

        ASSERT_EQ(scene.scenes.size(), size_t{ 1 });
        ASSERT_EQ(scene.scenes[0].nodes.size(), size_t{ 1 });
        ASSERT_EQ(scene.scenes[0].nodes[0], uint32_t{ 0 });
        ASSERT_EQ(scene.default_scene, uint32_t{ 0 });

        ASSERT_EQ(scene.nodes.size(), size_t{ 1 });
        ASSERT_EQ(scene.nodes[0].mesh, uint32_t{ 0 });
        ASSERT_NEAR(scene.nodes[0].local.trs.rotation.x, -std::sqrt(0.5), 1e-12);
        ASSERT_NEAR(scene.nodes[0].local.trs.rotation.y, 0.0, 1e-12);
        ASSERT_NEAR(scene.nodes[0].local.trs.rotation.z, 0.0, 1e-12);
        ASSERT_NEAR(scene.nodes[0].local.trs.rotation.w, std::sqrt(0.5), 1e-12);

        // The rotation belongs to the node; the primitive keeps the file's coordinates.
        const scene::Primitive &primitive = only_primitive(scene);
        ASSERT_NEAR(primitive.vertices.positions[0].z, 1.0f, 1e-6f);
    };

    check(import_scene_or_fail(binary_file.path), "binary");
    check(import_scene_or_fail(ascii_file.path), "ascii");
}

TEST(stl_scene, ascii_solids_become_named_primitives)
{
    const std::string first = ascii_facet("0 0 1", "0 0 0", "1 0 0", "0 1 0");
    const std::string second = ascii_facet("0 0 1", "2 0 0", "3 0 0", "2 1 0");
    const std::string text =
        "solid a\n" + first + "endsolid a\n" + "solid b\n" + second + "endsolid b\n" + "solid empty\nendsolid empty\n";
    TmpFile stl(tmp_path("stl_scene_solids.stl"), text);

    const scene::Scene scene = import_scene_or_fail(stl.path);
    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 2 });
    ASSERT_TRUE(scene.meshes[0].primitives[0].name == "a");
    ASSERT_TRUE(scene.meshes[0].primitives[1].name == "b");
}

TEST(stl_scene, ascii_strict_numbers)
{
    const std::string prefix = "solid s\n";
    const std::string suffix = "  endloop\nendfacet\nendsolid s\n";

    TmpFile bad_vertex(
        tmp_path("stl_scene_bad_vertex.stl"),
        prefix + "facet normal 0 0 1\n  outer loop\n    vertex 1 2 abc\n    vertex 1 0 0\n    vertex 0 1 0\n" + suffix
    );
    assert_import_rejects(bad_vertex.path);

    TmpFile comma(
        tmp_path("stl_scene_comma.stl"), prefix +
                                             "facet normal 0 0 1\n  outer loop\n    vertex 1,5 0 0\n    vertex 1 0 0\n"
                                             "    vertex 0 1 0\n" +
                                             suffix
    );
    assert_import_rejects(comma.path);

    TmpFile short_normal(
        tmp_path("stl_scene_short_normal.stl"),
        prefix +
            "facet normal 0 0\n  outer loop\n    vertex 0 0 0\n    vertex 1 0 0\n"
            "    vertex 0 1 0\n" +
            suffix
    );
    assert_import_rejects(short_normal.path);

    TmpFile good(
        tmp_path("stl_scene_numbers.stl"),
        prefix + ascii_facet("1.0 -0.5 0", "1e2 -0.5 +3", "1 0 0", "0 1 0") + "endsolid s\n"
    );
    const scene::Scene scene = import_scene_or_fail(good.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_NEAR(primitive.vertices.positions[0].x, 100.0f, 1e-4f);
    ASSERT_NEAR(primitive.vertices.positions[0].y, -0.5f, 1e-6f);
    ASSERT_NEAR(primitive.vertices.positions[0].z, 3.0f, 1e-6f);
}

TEST(stl_scene, ascii_grammar_errors)
{
    TmpFile nested(
        tmp_path("stl_scene_nested.stl"),
        "solid s\nfacet normal 0 0 1\nfacet normal 0 0 1\n  outer loop\n    vertex 0 0 0\n"
        "    vertex 1 0 0\n    vertex 0 1 0\n  endloop\nendfacet\nendsolid s\n"
    );
    assert_import_rejects(nested.path);

    TmpFile four_vertices(
        tmp_path("stl_scene_four_vertices.stl"),
        "solid s\nfacet normal 0 0 1\n  outer loop\n    vertex 0 0 0\n    vertex 1 0 0\n"
        "    vertex 0 1 0\n    vertex 1 1 0\n  endloop\nendfacet\nendsolid s\n"
    );
    assert_import_rejects(four_vertices.path);

    const std::string facet_open = "solid s\nfacet normal 0 0 1\n  outer loop\n";
    TmpFile two_vertices(
        tmp_path("stl_scene_two_vertices.stl"),
        facet_open + "    vertex 0 0 0\n    vertex 1 0 0\n  endloop\nendfacet\nendsolid s\n"
    );
    assert_import_rejects(two_vertices.path);

    TmpFile outer_box(
        tmp_path("stl_scene_outer_box.stl"), facet_open +
                                                 "    vertex 0 0 0\n    vertex 1 0 0\n    vertex 0 1 0\n  outer box\n"
                                                 "  endloop\nendfacet\nendsolid s\n"
    );
    assert_import_rejects(outer_box.path);

    // The complete facet keeps the file from failing for having no triangles.
    TmpFile unterminated(
        tmp_path("stl_scene_unterminated.stl"), "solid s\n" + ascii_facet("0 0 1", "0 0 0", "1 0 0", "0 1 0") +
                                                    "facet normal 0 0 1\n  outer loop\n" +
                                                    "    vertex 0 0 0\n    vertex 1 0 0\n    vertex 0 1 0\n  endloop\n"
    );
    assert_import_rejects(unterminated.path);
}

TEST(stl_scene, viscam_colors)
{
    BinaryStl file;
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 }, static_cast<uint16_t>(0x8000U | (31U << 10U)));
    file.add({ 0.0f, 0.0f, 1.0f }, { 2, 0, 0, 3, 0, 0, 2, 1, 0 }, static_cast<uint16_t>(0x8000U | (15U << 5U)));
    file.add({ 0.0f, 0.0f, 1.0f }, { 4, 0, 0, 5, 0, 0, 4, 1, 0 });
    TmpFile stl(tmp_path("stl_scene_viscam.stl"), file.finish());

    const scene::Scene scene = import_scene_or_fail(stl.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.faces.colors.size(), size_t{ 3 });
    ASSERT_NEAR(primitive.faces.colors[0].x, 1.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[0].y, 0.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[0].z, 0.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[1].y, 15.0f / 31.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[2].x, 1.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[2].y, 1.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[2].z, 1.0f, 1e-6f);
}

TEST(stl_scene, magics_colors)
{
    std::string header = "COLOR=";
    header.push_back(static_cast<char>(255));
    header.push_back(static_cast<char>(128));
    header.push_back('\0');
    header.push_back(static_cast<char>(255));

    BinaryStl file(header);
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 }, static_cast<uint16_t>(31U << 10U));
    file.add({ 0.0f, 0.0f, 1.0f }, { 2, 0, 0, 3, 0, 0, 2, 1, 0 }, static_cast<uint16_t>(0x8000U));
    TmpFile stl(tmp_path("stl_scene_magics.stl"), file.finish());

    const scene::Scene scene = import_scene_or_fail(stl.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.faces.colors.size(), size_t{ 2 });
    ASSERT_NEAR(primitive.faces.colors[0].x, 0.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[0].y, 0.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[0].z, 1.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[1].x, 1.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[1].y, 128.0f / 255.0f, 1e-6f);
    ASSERT_NEAR(primitive.faces.colors[1].z, 0.0f, 1e-6f);
}

TEST(stl_scene, no_colors_without_extensions)
{
    BinaryStl file;
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
    TmpFile stl(tmp_path("stl_scene_no_colors.stl"), file.finish());

    const scene::Scene scene = import_scene_or_fail(stl.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_TRUE(primitive.faces.colors.empty());
}

TEST(stl_scene, binary_streams_across_chunks)
{
    constexpr uint32_t TRIANGLES = 10000;
    BinaryStl file;
    for (uint32_t i = 0; i < TRIANGLES; i++)
    {
        const auto base = static_cast<float>(i * 3U);
        file.add({ 0.0f, 0.0f, 1.0f }, { base, 0, 0, base + 1, 0, 0, base + 2, 0, 0 });
    }
    TmpFile stl(tmp_path("stl_scene_chunks.stl"), file.finish());

    const scene::Scene scene = import_scene_or_fail(stl.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 30000 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 30000 });
    ASSERT_NEAR(primitive.vertices.positions[29997].x, 29997.0f, 1e-3f);
    ASSERT_NEAR(primitive.vertices.positions[29998].x, 29998.0f, 1e-3f);
    ASSERT_NEAR(primitive.vertices.positions[29999].x, 29999.0f, 1e-3f);
    ASSERT_EQ(primitive.indices[29997], uint32_t{ 29997 });
    ASSERT_EQ(primitive.indices[29998], uint32_t{ 29998 });
    ASSERT_EQ(primitive.indices[29999], uint32_t{ 29999 });
}

TEST(stl_scene, ascii_lines_across_chunks)
{
    constexpr size_t FACETS = 2500;
    std::string text = "solid big\n";
    std::vector<size_t> starts;
    for (size_t i = 0; i < FACETS; i++)
    {
        starts.push_back(text.size());
        const std::string x = std::to_string(i);
        text += ascii_facet("0 0 1", x + " 0 0", x + " 1 0", x + " 0 1");
    }
    text += "endsolid big\n";
    ASSERT_TRUE(text.size() > size_t{ 200 } * 1024);

    // The facet whose text spans the first 64 KB boundary proves that lines carried across
    // chunks are reassembled rather than split.
    size_t straddling = starts.size();
    for (size_t i = 0; i < starts.size(); i++)
    {
        const size_t end = i + 1 < starts.size() ? starts[i + 1] : text.size();
        if (starts[i] < size_t{ 64 } * 1024 && end > size_t{ 64 } * 1024)
        {
            straddling = i;
            break;
        }
    }
    ASSERT_TRUE(straddling < starts.size());

    TmpFile stl(tmp_path("stl_scene_ascii_chunks.stl"), text);
    const scene::Scene scene = import_scene_or_fail(stl.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.indices.size(), FACETS * 3);
    ASSERT_EQ(primitive.vertices.positions.size(), FACETS * 3);
    ASSERT_EQ(primitive.indices[straddling * 3], static_cast<uint32_t>(straddling * 3));
    ASSERT_NEAR(primitive.vertices.positions[straddling * 3].x, static_cast<float>(straddling), 1e-3f);
}

TEST(stl_scene, truncated_and_inflated_binary)
{
    BinaryStl truncated_file;
    truncated_file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
    std::string truncated = truncated_file.finish();
    truncated[80] = 2; // declares two triangles but holds one
    TmpFile truncated_stl(tmp_path("stl_scene_truncated.stl"), truncated);
    assert_import_rejects(truncated_stl.path);

    std::string inflated(80, 'X');
    emit_u32_le(inflated, 0xFFFFFFFFU);
    TmpFile inflated_stl(tmp_path("stl_scene_inflated.stl"), inflated);
    assert_import_rejects(inflated_stl.path);
}

// A binary file whose 80-byte header starts with `solid` still loads as binary, because the
// declared count fits its size; one shorter than its declared count is rejected rather than
// parsed as the ASCII the header suggests.
TEST(stl_scene, solid_prefixed_header_detects_binary_by_size)
{
    BinaryStl file("solid looks ascii but is binary");
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
    TmpFile stl(tmp_path("stl_scene_solid_binary.stl"), file.finish());

    const scene::Scene scene = import_scene_or_fail(stl.path);
    ASSERT_TRUE(encoding_of(scene) == "binary");
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 3 });

    std::string truncated = file.finish();
    truncated[80] = 2; // declares two triangles but holds one
    TmpFile truncated_stl(tmp_path("stl_scene_solid_truncated.stl"), truncated);
    assert_import_rejects(truncated_stl.path);
}

// The header holds a whole ASCII facet, as `outer loop` is optional, and the records after it
// read as unknown lines. The count's zero bytes still mark the file as a truncated binary.
TEST(stl_scene, truncated_binary_with_an_ascii_header_is_binary)
{
    BinaryStl file("solid\nfacet normal 0 0 1\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendfacet\n");
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
    std::string truncated = file.finish();
    truncated[80] = 2; // declares two triangles but holds one
    TmpFile stl(tmp_path("stl_scene_ascii_header_truncated.stl"), truncated);

    const importer::ImportResult result = importer::import_scene(stl.path, importer::ImportOptions{});
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error.find("binary STL declares 2 triangles but the file holds 1") != std::string::npos);
}

// Bytes after the last solid are not part of it: an old DOS end-of-file mark or zero padding.
TEST(stl_scene, ascii_allows_trailing_padding)
{
    const std::string solid = "solid s\n" + ascii_facet("0 0 1", "0 0 0", "1 0 0", "0 1 0") + "endsolid s\n";
    TmpFile stl(tmp_path("stl_scene_ascii_padding.stl"), solid + "\x1a" + std::string(16, '\0'));
    const scene::Scene scene = import_scene_or_fail(stl.path);
    ASSERT_TRUE(encoding_of(scene) == "ascii");
    ASSERT_EQ(only_primitive(scene).indices.size(), size_t{ 3 });
}

// An ASCII file shorter than a binary preamble ends inside the count bytes or before them, and
// its padding fills the rest: the count reads as 1,706,596 triangles in the first file and as
// zero in the second, neither of which makes it binary.
TEST(stl_scene, short_ascii_with_padding_in_the_count_bytes)
{
    const std::string facet = "facet normal 0 0 1\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendfacet\n";
    const std::string straddling = "solid\n" + facet + "endsolid\n";
    ASSERT_EQ(straddling.size(), size_t{ 82 });
    const std::string before = "solid\n" + facet;
    ASSERT_TRUE(before.size() < 80);
    for (const std::string &text : { straddling + "\x1a" + std::string(16, '\0'), before + std::string(20, '\0') })
    {
        TmpFile stl(tmp_path("stl_scene_short_ascii_padding.stl"), text);
        const scene::Scene scene = import_scene_or_fail(stl.path);
        ASSERT_TRUE(encoding_of(scene) == "ascii");
        ASSERT_EQ(only_primitive(scene).indices.size(), size_t{ 3 });
    }
}

// A truncated binary whose header holds an ASCII facet and whose count is four tab bytes reads
// as ASCII, and its records' bytes reject it. So does a zero byte inside ASCII text.
TEST(stl_scene, ascii_rejects_binary_bytes)
{
    BinaryStl file("solid\nfacet normal 0 0 1\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendfacet\n");
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
    std::string truncated = file.finish();
    truncated.replace(80, 4, "\t\t\t\t");
    TmpFile binary(tmp_path("stl_scene_tab_count.stl"), truncated);
    assert_import_rejects(binary.path);

    std::string text = "solid s\n" + ascii_facet("0 0 1", "0 0 0", "1 0 0", "0 1 0") + "endsolid s\n";
    text.insert(text.find("endloop"), 1, '\0');
    TmpFile ascii(tmp_path("stl_scene_ascii_zero_byte.stl"), text);
    const importer::ImportResult result = importer::import_scene(ascii.path, importer::ImportOptions{});
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error.find("ASCII STL has a binary byte at line 7") != std::string::npos);
}

TEST(stl_scene, ascii_bom_and_long_leading_whitespace)
{
    const std::string solid = "solid part\n" + ascii_facet("0 0 1", "0 0 0", "1 0 0", "0 1 0") + "endsolid part\n";
    // `solid` sits past the 80 bytes of a binary header, across their end, and after \v and \f.
    for (const std::string &before : { std::string("\xEF\xBB\xBF"), "\xEF\xBB\xBF" + std::string(90, ' ') + "\n",
                                       std::string(90, ' '), std::string(77, '\n'), std::string("\v\f") })
    {
        TmpFile stl(tmp_path("stl_scene_ascii_preamble.stl"), before + solid);
        const scene::Scene scene = import_scene_or_fail(stl.path);
        ASSERT_TRUE(encoding_of(scene) == "ascii");
        ASSERT_TRUE(only_primitive(scene).name == "part");
        ASSERT_EQ(only_primitive(scene).indices.size(), size_t{ 3 });
    }
}

// The body is longer than one read chunk, so some CRLF pairs fall across a chunk's end.
TEST(stl_scene, ascii_line_endings)
{
    constexpr size_t FACETS = 1500;
    std::string text = "solid part\n";
    for (size_t i = 0; i < FACETS; i++)
    {
        text += ascii_facet("0 0 1", std::to_string(i) + " 0 0", "1 0 0", "0 1 0");
    }
    text += "vertex 0 0 0\n"; // outside a facet, to name its line
    const size_t error_line = 2 + (FACETS * 7);
    for (const std::string ending : { "\n", "\r\n", "\r" })
    {
        std::string converted;
        for (const char c : text)
        {
            converted += c == '\n' ? ending : std::string(1, c);
        }
        TmpFile bad(tmp_path("stl_scene_ascii_endings_bad.stl"), converted);
        const importer::ImportResult result = importer::import_scene(bad.path, importer::ImportOptions{});
        ASSERT_TRUE(
            result.error.find("vertex outside a facet at line " + std::to_string(error_line)) != std::string::npos
        );

        TmpFile good(
            tmp_path("stl_scene_ascii_endings.stl"), converted.substr(0, converted.size() - 12 - ending.size())
        );
        const scene::Scene scene = import_scene_or_fail(good.path);
        ASSERT_TRUE(only_primitive(scene).name == "part");
        ASSERT_EQ(only_primitive(scene).indices.size(), FACETS * 3);
    }
}

TEST(stl_scene, ascii_keeps_file_positions_and_authored_normals)
{
    // The authored facet normal points away from the counter-clockwise winding on purpose.
    const std::string text = "solid s\n" + ascii_facet("0 0 -1", "1 2 3", "4 5 6", "7 8 9") + "endsolid s\n";
    TmpFile stl(tmp_path("stl_scene_positions.stl"), text);

    const scene::Scene scene = import_scene_or_fail(stl.path);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_NEAR(primitive.vertices.positions[0].x, 1.0f, 1e-6f);
    ASSERT_NEAR(primitive.vertices.positions[0].y, 2.0f, 1e-6f);
    ASSERT_NEAR(primitive.vertices.positions[0].z, 3.0f, 1e-6f);
    ASSERT_NEAR(primitive.vertices.positions[1].x, 4.0f, 1e-6f);
    ASSERT_NEAR(primitive.vertices.positions[2].x, 7.0f, 1e-6f);

    ASSERT_EQ(primitive.material, scene::NONE);
    ASSERT_TRUE(scene.materials.empty());
    ASSERT_TRUE(primitive.vertices.colors.empty());
    ASSERT_TRUE(primitive.faces.colors.empty());
    ASSERT_TRUE(primitive.vertices.normals.empty());
    ASSERT_EQ(primitive.faces.normals.size(), size_t{ 1 });
    ASSERT_NEAR(primitive.faces.normals[0].z, -1.0f, 1e-6f);
}

TEST(stl_scene, rejects_files_without_triangles)
{
    TmpFile tiny(tmp_path("stl_scene_tiny.stl"), "abc");
    assert_import_rejects(tiny.path);

    TmpFile bare_solid(tmp_path("stl_scene_bare_solid.stl"), "solid\n");
    assert_import_rejects(bare_solid.path);

    TmpFile header_only(tmp_path("stl_scene_header_only.stl"), std::string(80, 'X'));
    assert_import_rejects(header_only.path);

    TmpFile zero(tmp_path("stl_scene_zero_triangles.stl"), BinaryStl(std::string(80, 'X')).finish());
    assert_import_rejects(zero.path);

    TmpFile empty_solid(tmp_path("stl_scene_empty_solid.stl"), "solid empty\nendsolid empty\n");
    assert_import_rejects(empty_solid.path);
}

TEST(stl_scene, missing_file_is_rejected)
{
    assert_import_rejects(tmp_path("stl_scene_no_such_file.stl"));
}

TEST(stl_scene, non_finite_position_is_rejected)
{
    std::string bytes(80, 'X');
    emit_u32_le(bytes, 1);
    for (int i = 0; i < 3; i++)
    {
        emit_f32_le(bytes, 0.0f);
    }
    emit_u32_le(bytes, 0x7FC00000U); // quiet NaN
    for (const float value : { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f })
    {
        emit_f32_le(bytes, value);
    }
    bytes.append(2, '\0');
    TmpFile stl(tmp_path("stl_scene_nan.stl"), bytes);
    assert_import_rejects(stl.path);
}

// The binary layout is a lower bound on the size, so bytes after the last record are ignored,
// whether or not the header starts with `solid`.
TEST(stl_scene, binary_ignores_trailing_bytes)
{
    for (const std::string header : { "plain header", "solid binary with trailing bytes" })
    {
        BinaryStl file(header);
        file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
        TmpFile stl(tmp_path("stl_scene_trailing.stl"), file.finish() + std::string(20, '\xFF'));
        const scene::Scene scene = import_scene_or_fail(stl.path);
        ASSERT_TRUE(encoding_of(scene) == "binary");
        ASSERT_EQ(only_primitive(scene).indices.size(), size_t{ 3 });
    }
}

// Keywords and a newline in a header that does not start with `solid` do not make it ASCII.
TEST(stl_scene, binary_header_with_ascii_keywords)
{
    std::string header = "STL export of solid part; facet normal data included\n";
    header.resize(80, '\0');
    BinaryStl file(header);
    file.add({ 0.0f, 0.0f, 1.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
    TmpFile stl(tmp_path("stl_scene_chatty_header.stl"), file.finish());
    const scene::Scene scene = import_scene_or_fail(stl.path);
    ASSERT_TRUE(encoding_of(scene) == "binary");
    ASSERT_EQ(only_primitive(scene).indices.size(), size_t{ 3 });
}

// Over 64 KB of records with no newline byte: the ASCII line length limit must not apply.
TEST(stl_scene, binary_without_newlines_ignores_the_line_limit)
{
    BinaryStl file(std::string(80, 'X'));
    for (int i = 0; i < 1400; i++)
    {
        file.add({ 0.0f, 0.0f, 0.0f }, { 0, 0, 0, 1, 0, 0, 0, 1, 0 });
    }
    const std::string bytes = file.finish();
    ASSERT_TRUE(bytes.size() > size_t{ 64 } * 1024);
    ASSERT_TRUE(bytes.find('\n') == std::string::npos);
    TmpFile stl(tmp_path("stl_scene_no_newlines.stl"), bytes);
    const scene::Scene scene = import_scene_or_fail(stl.path);
    ASSERT_EQ(only_primitive(scene).indices.size(), size_t{ 4200 });
}

TEST(stl_scene, ascii_line_over_the_limit_is_rejected)
{
    std::string text = "solid s\n" + ascii_facet("0 0 1", "0 0 0", "1 0 0", "0 1 0");
    text.append(70000, 'j');
    text += "\nendsolid s\n";
    TmpFile stl(tmp_path("stl_scene_long_line.stl"), text);
    assert_import_rejects(stl.path);
}

// Variants of the first line that still classify as ASCII: a tab or CRLF before `solid`, the
// keyword in upper case, a name that puts the first newline past byte 256, and a whole file
// shorter than a binary header.
TEST(stl_scene, ascii_first_line_variants)
{
    const std::string facet = ascii_facet("0 0 1", "0 0 0", "1 0 0", "0 1 0");
    std::string crlf = "\nsolid s\n" + facet + "endsolid s\n";
    for (size_t at = crlf.find('\n'); at != std::string::npos; at = crlf.find('\n', at + 2))
    {
        crlf.insert(at, 1, '\r');
    }
    const std::string tiny = "solid\nfacet normal 0 0 0\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendfacet";
    ASSERT_TRUE(tiny.size() < 80);
    for (const std::string &text : { "\tsolid s\n" + facet + "endsolid s\n", crlf, "SOLID s\n" + facet + "endsolid s\n",
                                     "solid " + std::string(300, 'n') + "\n" + facet + "endsolid\n", tiny })
    {
        TmpFile stl(tmp_path("stl_scene_first_line.stl"), text);
        const scene::Scene scene = import_scene_or_fail(stl.path);
        ASSERT_TRUE(encoding_of(scene) == "ascii");
        ASSERT_EQ(only_primitive(scene).indices.size(), size_t{ 3 });
    }
}
