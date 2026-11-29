#include "tests/test.h"

#include "src/import/formats/assimp_prechecks.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    std::string tmp_path(const char *name)
    {
        return (std::filesystem::temp_directory_path() / name).string();
    }

    struct TmpFile
    {
        std::string path;
        TmpFile(std::string p, const std::string &contents) : path(std::move(p))
        {
            FILE *f = std::fopen(path.c_str(), "wb");
            ASSERT_TRUE(f != nullptr);
            const size_t written = std::fwrite(contents.data(), 1, contents.size(), f);
            // fclose flushes, so a deferred write failure surfaces there, not in the fwrite count.
            const int closed = std::fclose(f);
            ASSERT_EQ(written, contents.size());
            ASSERT_EQ(closed, 0);
        }
        ~TmpFile() { std::remove(path.c_str()); }
        TmpFile(const TmpFile &) = delete;
        TmpFile &operator=(const TmpFile &) = delete;
        TmpFile(TmpFile &&) = delete;
        TmpFile &operator=(TmpFile &&) = delete;
    };

    void expect_reason(std::string_view extension, const std::string &path, const std::string &expected)
    {
        const std::string reason = importer::assimp::precheck(extension, path);
        if (reason != expected)
        {
            ASSERT_FAIL(
                "precheck(\"" + std::string(extension) + "\", \"" + path + "\") returned \"" + reason +
                "\", expected \"" + expected + "\""
            );
        }
    }

    void expect_accepted(std::string_view extension, const std::string &path)
    {
        const std::string reason = importer::assimp::precheck(extension, path);
        if (!reason.empty())
        {
            ASSERT_FAIL("precheck(\"" + std::string(extension) + "\", \"" + path + "\") rejected: " + reason);
        }
    }

    void append_i16_le(std::string &out, int16_t v)
    {
        out.push_back(static_cast<char>(v & 0xFF));
        out.push_back(static_cast<char>((static_cast<uint16_t>(v) >> 8) & 0xFF));
    }

    std::string terragen_hostile_oversized_grid()
    {
        std::string out = "TERRAGENTERRAIN ";
        out += "SIZE";
        append_i16_le(out, static_cast<int16_t>(0xFFFF)); // grid 65536 x 65536
        out.append(2, '\0');
        out += "ALTW";
        append_i16_le(out, 0);
        append_i16_le(out, 0);
        return out;
    }

    constexpr const char *kMd5MeshTriangle = "MD5Version 10\n"
                                             "commandline \"\"\n\n"
                                             "numJoints 1\n"
                                             "numMeshes 1\n\n"
                                             "joints {\n"
                                             "\t\"origin\"\t-1 ( 0 0 0 ) ( 0 0 0 )\n"
                                             "}\n\n"
                                             "mesh {\n"
                                             "\tshader \"rast_assimp_absent_texture\"\n\n"
                                             "\tnumverts 3\n"
                                             "\tvert 0 ( 0.0 0.0 ) 0 1 0\n"
                                             "\tvert 1 ( 1.0 0.0 ) 1 1 0\n"
                                             "\tvert 2 ( 0.0 1.0 ) 2 1 0\n\n"
                                             "\tnumtris 1\n"
                                             "\ttri 0 0 1 2\n\n"
                                             "\tnumweights 3\n"
                                             "\tweight 0 0 1 ( 0 0 0 )\n"
                                             "\tweight 1 0 1 ( 1 0 0 )\n"
                                             "\tweight 2 0 1 ( 0 1 0 )\n"
                                             "}\n";

    constexpr const char *kAmfTexturedTriangle = R"(<?xml version="1.0" encoding="utf-8"?>
<amf unit="millimeter">
  <texture id="rt" width="1" height="1" depth="1" type="grayscale">/w==</texture>
  <texture id="gt" width="1" height="1" depth="1" type="grayscale">gA==</texture>
  <texture id="bt" width="1" height="1" depth="1" type="grayscale">AA==</texture>
  <object id="obj"><mesh>
    <vertices>
      <vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>1</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>0</x><y>1</y><z>0</z></coordinates></vertex>
    </vertices>
    <volume>
      <triangle><v1>0</v1><v2>1</v2><v3>2</v3>
        <texmap rtexid="rt" gtexid="gt" btexid="bt">
          <utex1>0</utex1><utex2>1</utex2><utex3>0</utex3>
          <vtex1>0</vtex1><vtex2>0</vtex2><vtex3>1</vtex3>
        </texmap>
      </triangle>
    </volume>
  </mesh></object>
</amf>)";

    // OpenGEX's up metric. Z is the default.
    constexpr const char *kOgexZupTriangle = R"(Metric (key = "distance") {float {1}}
Metric (key = "angle") {float {1}}
Metric (key = "time") {float {1}}
Metric (key = "up") {string {"z"}}

GeometryNode $node1
{
	Name {string {"Tri"}}
	ObjectRef {ref {$geometry1}}
	MaterialRef {ref {$material1}}

	Transform
	{
		float[16]
		{
			{0x3F800000, 0x00000000, 0x00000000, 0x00000000,
			 0x00000000, 0x3F800000, 0x00000000, 0x00000000,
			 0x00000000, 0x00000000, 0x3F800000, 0x00000000,
			 0xBEF33B00, 0x411804DE, 0x00000000, 0x3F800000}
		}
	}
}

GeometryObject $geometry1
{
	Mesh (primitive = "triangles")
	{
		VertexArray (attrib = "position")
		{
			float[3]
			{
				{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 2.0}
			}
		}

		IndexArray
		{
			unsigned_int32[3]
			{
				{0, 1, 2}
			}
		}
	}
}

Material $material1
{
	Name {string {"mat"}}
	Color (attrib = "diffuse") {float[3] {{1.0, 1.0, 1.0}}}
}
)";
} // namespace

TEST(assimp_prechecks, terragen_oversized_declared_grid_fails_in_the_prescreen)
{
    TmpFile file(tmp_path("rast_precheck_hostile.ter"), terragen_hostile_oversized_grid());
    expect_reason(".ter", file.path, "declared terrain grid exceeds the size of '" + file.path + "'");
}

TEST(assimp_prechecks, terragen_truncated_altw_fails_in_the_prescreen)
{
    std::string out = "TERRAGENTERRAIN SIZE";
    append_i16_le(out, 1);
    out.append(2, '\0');
    out += "ALTW";
    TmpFile file(tmp_path("rast_precheck_truncated_altw.ter"), out);
    expect_reason(".ter", file.path, "declared terrain grid exceeds the size of '" + file.path + "'");
}

TEST(assimp_prechecks, terragen_oversized_grid_after_altw_fails_the_prescreen)
{
    std::string out = "TERRAGENTERRAIN ";
    out += "XPTS";
    append_i16_le(out, 2);
    out.append(2, '\0');
    out += "YPTS";
    append_i16_le(out, 2);
    out.append(2, '\0');
    out += "ALTW";
    append_i16_le(out, 0);
    append_i16_le(out, 0);
    out.append(2ULL * 2 * 2, '\0');
    out += "SIZE";
    append_i16_le(out, static_cast<int16_t>(0xFFFF));
    out.append(2, '\0');
    out += "ALTW";
    append_i16_le(out, 0);
    append_i16_le(out, 0);
    TmpFile file(tmp_path("rast_precheck_rearm.ter"), out);
    expect_reason(".ter", file.path, "declared terrain grid exceeds the size of '" + file.path + "'");
}

TEST(assimp_prechecks, nff_oversized_tessellation_fails_the_prescreen)
{
    TmpFile file(tmp_path("rast_precheck_tess.nff"), "tess 13\ns 0 0 0 1\n");
    expect_reason(".nff", file.path, "tessellation level in '" + file.path + "' exceeds the supported maximum of 8");

    TmpFile sane(tmp_path("rast_precheck_tess_sane.nff"), "tess 3\ns 0 0 0 1\n");
    expect_accepted(".nff", sane.path);
}

TEST(assimp_prechecks, nff_overlong_line_does_not_hide_tessellation)
{
    std::string contents(size_t{ 70 } * 1024, ' ');
    contents += "\ntess 9\ns 0 0 0 1\n";
    TmpFile file(tmp_path("rast_precheck_tess_long.nff"), contents);
    expect_reason(".nff", file.path, "tessellation level in '" + file.path + "' exceeds the supported maximum of 8");
}

TEST(assimp_prechecks, nff_long_irrelevant_line_is_accepted)
{
    std::string contents(size_t{ 70 } * 1024, ' ');
    contents += "\ntess 3\ns 0 0 0 1\n";
    TmpFile file(tmp_path("rast_precheck_tess_long_sane.nff"), contents);
    expect_accepted(".nff", file.path);
}

TEST(assimp_prechecks, nff_cr_line_endings_do_not_hide_tessellation)
{
    TmpFile file(tmp_path("rast_precheck_tess_cr.nff"), "tess 9\rs 0 0 0 1\r");
    expect_reason(".nff", file.path, "tessellation level in '" + file.path + "' exceeds the supported maximum of 8");
}

TEST(assimp_prechecks, nff_importer_chunk_boundary_does_not_hide_tessellation)
{
    std::string contents = "#" + std::string(size_t{ 4094 }, 'x') + "tess 9\ns 0 0 0 1\n";
    TmpFile file(tmp_path("rast_precheck_tess_chunk.nff"), contents);
    expect_reason(".nff", file.path, "tessellation level in '" + file.path + "' exceeds the supported maximum of 8");
}

TEST(assimp_prechecks, unreal_out_of_range_triangle_index_fails_the_prescreen)
{
    std::string d;
    auto append_u16 = [&d](unsigned v)
    {
        d.push_back(static_cast<char>(v & 0xFF));
        d.push_back(static_cast<char>((v >> 8u) & 0xFF));
    };
    append_u16(2); // numTris
    append_u16(4); // numVert
    d.append(44, '\0');
    for (unsigned tri = 0; tri < 2; tri++)
    {
        append_u16(tri == 1 ? 9 : 0); // second triangle: index 9 past numVert
        append_u16(1);
        append_u16(2);
        d.append(10, '\0'); // type, color, texcoords, texnum, flags
    }
    TmpFile file(tmp_path("rast_precheck_u_d.3d"), d);
    expect_reason(".3d", file.path, "triangle vertex index in '" + file.path + "' exceeds the vertex count");
}

TEST(assimp_prechecks, off_oversized_declared_counts_fail_the_prescreen)
{
    TmpFile file(tmp_path("rast_precheck_counts.off"), "OFF\n999999999 1 0\n");
    expect_reason(".off", file.path, "declared vertex or face count in '" + file.path + "' exceeds the file size");

    TmpFile sane(
        tmp_path("rast_precheck_counts_sane.off"),
        "COFF\n3 1 0\n0 0 0 255 0 0 255\n1 0 0 255 0 0 255\n0 1 0 255 0 0 255\n3 0 1 2 0 0 0 255\n"
    );
    expect_accepted(".off", sane.path);
}

TEST(assimp_prechecks, off_comment_does_not_hide_declared_counts)
{
    TmpFile file(tmp_path("rast_precheck_counts_comment.off"), "OFF\n# generated model\n999999999 1 0\n");
    expect_reason(".off", file.path, "declared vertex or face count in '" + file.path + "' exceeds the file size");
}

TEST(assimp_prechecks, amf_oversized_declared_texture_fails_the_prescreen)
{
    TmpFile file(
        tmp_path("rast_precheck_bigtex.amf"),
        "<?xml version=\"1.0\"?>\n<amf unit=\"millimeter\">\n"
        "<texture id=\"t\" type=\"grayscale\" width=\"65536\" height=\"65536\" depth=\"2\">AA==</texture>\n"
        "</amf>\n"
    );
    expect_reason(".amf", file.path, "declared texture size in '" + file.path + "' exceeds the file size");

    TmpFile single_quotes(
        tmp_path("rast_precheck_bigtex_single_quotes.amf"),
        "<amf><texture id='t' type='grayscale' width='65536' height='65536' depth='2'>AA==</texture></amf>"
    );
    expect_reason(
        ".amf", single_quotes.path, "declared texture size in '" + single_quotes.path + "' exceeds the file size"
    );

    TmpFile missing_depth(
        tmp_path("rast_precheck_bigtex_missing_depth.amf"),
        R"(<amf><texture id="t" type="grayscale" width="65536" height="65536">AA==</texture></amf>)"
    );
    expect_reason(
        ".amf", missing_depth.path, "declared texture size in '" + missing_depth.path + "' exceeds the file size"
    );

    TmpFile quoted_close(
        tmp_path("rast_precheck_bigtex_quoted_close.amf"),
        "<amf><texture id=\"x>y\" type=\"grayscale\" width=\"65536\" height=\"65536\" "
        "depth=\"2\">AA==</texture></amf>"
    );
    expect_reason(
        ".amf", quoted_close.path, "declared texture size in '" + quoted_close.path + "' exceeds the file size"
    );

    TmpFile misleading_value(
        tmp_path("rast_precheck_bigtex_misleading_value.amf"),
        "<amf><texture id=\"width='1' height='1' depth='1'\" type=\"grayscale\" width=\"65536\" "
        "height=\"65536\" depth=\"2\">AA==</texture></amf>"
    );
    expect_reason(
        ".amf", misleading_value.path, "declared texture size in '" + misleading_value.path + "' exceeds the file size"
    );

    TmpFile escaped_dimensions(
        tmp_path("rast_precheck_bigtex_escaped_dimensions.amf"),
        "<amf><texture id=\"t\" type=\"grayscale\" width=\"&#54;5536\" height=\"65536\" "
        "depth=\"2\">AA==</texture></amf>"
    );
    expect_reason(
        ".amf", escaped_dimensions.path,
        "declared texture size in '" + escaped_dimensions.path + "' exceeds the file size"
    );

    TmpFile sane(tmp_path("rast_precheck_bigtex_sane.amf"), kAmfTexturedTriangle);
    expect_accepted(".amf", sane.path);
}

TEST(assimp_prechecks, md5mesh_oversized_declared_counts_fail_the_prescreen)
{
    TmpFile file(
        tmp_path("rast_precheck_big.md5mesh"),
        "MD5Version 10\nnumJoints 1\nnumMeshes 1\njoints {\n\"o\" -1 ( 0 0 0 ) ( 0 0 0 )\n}\n"
        "mesh {\nnumverts 2000000000\nnumtris 1\ntri 0 0 1 2\n}\n"
    );
    expect_reason(".md5mesh", file.path, "declared element counts in '" + file.path + "' exceed the file size");

    TmpFile sane(tmp_path("rast_precheck_big_sane.md5mesh"), kMd5MeshTriangle);
    expect_accepted(".md5mesh", sane.path);
}

TEST(assimp_prechecks, ac_oversized_subdivision_fails_the_prescreen)
{
    TmpFile file(tmp_path("rast_precheck_subdiv.ac"), "AC3Db\nsubdiv 13\nOBJECT world\nkids 0\n");
    expect_reason(".ac", file.path, "subdivision level in '" + file.path + "' exceeds the supported maximum of 6");
}

TEST(assimp_prechecks, ogex_declared_yup_stays_put)
{
    std::string yup = kOgexZupTriangle;
    const size_t value = yup.find("\"z\"}}");
    ASSERT_TRUE(value != std::string::npos);
    yup.replace(value, 5, "\"y\"}}");
    TmpFile file(tmp_path("rast_precheck_yup.ogex"), yup);
    ASSERT_TRUE(importer::assimp::ogex_declared_up_axis(file.path) == std::vector<std::string>{ "y" });
}

TEST(assimp_prechecks, ogex_finds_up_axis_after_a_long_comment)
{
    std::string yup = "/*" + std::string(size_t{ 70 } * 1024, 'x') + "*/\n" + kOgexZupTriangle;
    const size_t value = yup.find("\"z\"}}");
    ASSERT_TRUE(value != std::string::npos);
    yup.replace(value, 5, "\"y\"}}");
    TmpFile file(tmp_path("rast_precheck_yup_long_comment.ogex"), yup);
    ASSERT_TRUE(importer::assimp::ogex_declared_up_axis(file.path) == std::vector<std::string>{ "y" });
}

TEST(assimp_prechecks, ogex_ignores_metrics_inside_comments)
{
    std::string yup = kOgexZupTriangle;
    const size_t value = yup.find("\"z\"}}");
    ASSERT_TRUE(value != std::string::npos);
    yup.replace(value, 5, "\"y\"}}");
    yup = "/* Metric (key = \"up\") {string {\"z\"}} */\n" + yup;
    const size_t metric = yup.find("Metric (key", yup.find("*/"));
    ASSERT_TRUE(metric != std::string::npos);
    yup.insert(metric + 6, "/*" + std::string(size_t{ 2 } * 1024, 'x') + "*/");
    TmpFile file(tmp_path("rast_precheck_yup_commented_metric.ogex"), yup);
    ASSERT_TRUE(importer::assimp::ogex_declared_up_axis(file.path) == std::vector<std::string>{ "y" });
}

TEST(assimp_prechecks, motion_and_animation_reasons_need_no_file)
{
    const std::string absent = tmp_path("rast_precheck_absent_motion.bvh");
    std::remove(absent.c_str());
    expect_reason(".bvh", absent, "BVH motion-capture format is unsupported because it provides no model geometry");
    expect_reason(".md5anim", absent, "MD5 animation and camera files hold no model geometry");
}

TEST(assimp_prechecks, unknown_extension_is_accepted)
{
    expect_accepted(".xyz", tmp_path("rast_precheck_absent.xyz"));
}

TEST(assimp_prechecks, missing_off_file_is_accepted)
{
    const std::string absent = tmp_path("rast_precheck_absent.off");
    std::remove(absent.c_str());
    expect_accepted(".off", absent);
}

// An unreadable file is Assimp's own open error to report, not a grid mismatch.
TEST(assimp_prechecks, missing_terragen_file_is_accepted)
{
    const std::string absent = tmp_path("rast_precheck_absent.ter");
    std::remove(absent.c_str());
    expect_accepted(".ter", absent);
}

// A self-closing <unit/> has no attribute after its name; the scan must still move on.
TEST(assimp_prechecks, collada_asset_reads_unit_and_up_axis)
{
    const TmpFile bare(
        tmp_path("rasterminal_collada_bare_unit.dae"),
        "<COLLADA><asset><unit/><up_axis>Z_UP</up_axis></asset><library_geometries/></COLLADA>"
    );
    const importer::assimp::ColladaAsset bare_asset = importer::assimp::collada_declared_asset(bare.path);
    ASSERT_EQ(bare_asset.meters_per_unit, 0.0);
    ASSERT_EQ(bare_asset.up, 'z');

    const TmpFile stated(
        tmp_path("rasterminal_collada_stated_unit.dae"),
        R"(<COLLADA><asset><unit name="centimeter" meter="0.01"/><up_axis>X_UP</up_axis></asset></COLLADA>)"
    );
    const importer::assimp::ColladaAsset stated_asset = importer::assimp::collada_declared_asset(stated.path);
    ASSERT_TRUE(stated_asset.read);
    ASSERT_EQ(stated_asset.meters_per_unit, 0.01);
    ASSERT_EQ(stated_asset.up, 'x');

    // A long number, a character reference and CDATA all read as the XML they are.
    const TmpFile escaped(
        tmp_path("rasterminal_collada_escaped_unit.dae"),
        R"(<COLLADA><asset><unit meter="0.0100000000000000000"/><!-- [ -->)"
        R"(<up_axis><![CDATA[Z_UP]]></up_axis></asset></COLLADA>)"
    );
    const importer::assimp::ColladaAsset escaped_asset = importer::assimp::collada_declared_asset(escaped.path);
    ASSERT_TRUE(escaped_asset.read);
    ASSERT_EQ(escaped_asset.meters_per_unit, 0.01);
    ASSERT_EQ(escaped_asset.up, 'z');

    // Without a readable <asset>, Assimp keeps converting the file itself.
    const TmpFile other(tmp_path("rasterminal_collada_not.dae"), "<X3D><Scene/></X3D>");
    ASSERT_FALSE(importer::assimp::collada_declared_asset(other.path).read);
}
