#include "tests/test.h"

#include "src/import/formats/assimp_prechecks.h"

#include <cstddef>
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

    TmpFile sane(tmp_path("rast_precheck_tess_sane.nff"), "tess 8\ns 0 0 0 1\n");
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
    constexpr unsigned VERTICES = 4;
    // Two triangles, the second with `index` in one corner.
    const auto with_index = [](unsigned corner, unsigned index)
    {
        std::string d;
        const auto append_u16 = [&d](unsigned v)
        {
            d.push_back(static_cast<char>(v & 0xFF));
            d.push_back(static_cast<char>((v >> 8u) & 0xFF));
        };
        append_u16(2); // numTris
        append_u16(VERTICES);
        d.append(44, '\0');
        for (unsigned tri = 0; tri < 2; tri++)
        {
            for (unsigned c = 0; c < 3; c++)
            {
                append_u16(tri == 1 && c == corner ? index : c);
            }
            d.append(10, '\0'); // type, color, texcoords, texnum, flags
        }
        return d;
    };
    for (unsigned corner = 0; corner < 3; corner++)
    {
        TmpFile file(tmp_path("rast_precheck_u_d.3d"), with_index(corner, VERTICES));
        expect_reason(".3d", file.path, "triangle vertex index in '" + file.path + "' exceeds the vertex count");

        TmpFile sane(tmp_path("rast_precheck_u_sane_d.3d"), with_index(corner, VERTICES - 1));
        expect_accepted(".3d", sane.path);
    }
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

// One coordinate per vertex: eight vertices fit in sixteen bytes, below three coordinates' bound.
TEST(assimp_prechecks, noff_low_dimension_counts_fit)
{
    TmpFile file(tmp_path("rast_precheck_noff_dim1.off"), "nOFF\n1\n8 1 0\n0\n1\n2\n3\n4\n5\n6\n7\n3 0 1 2\n");
    expect_accepted(".off", file.path);
}

TEST(assimp_prechecks, off_comment_does_not_hide_declared_counts)
{
    TmpFile file(tmp_path("rast_precheck_counts_comment.off"), "OFF\n# generated model\n999999999 1 0\n");
    expect_reason(".off", file.path, "declared vertex or face count in '" + file.path + "' exceeds the file size");
}

// pugixml reads UTF-16 and UTF-32, with or without a byte order mark, where the texture check
// reads bytes; this texture would make Assimp divide by its 32-bit area, which wraps to 0.
TEST(assimp_prechecks, amf_in_utf16_or_utf32_is_rejected)
{
    const std::string text = "<?xml version=\"1.0\"?><amf><texture id=\"t\" type=\"grayscale\" width=\"65536\" "
                             "height=\"65536\">AQIDBA==</texture></amf>";
    const auto wide = [&](const std::string &bom, size_t width, bool big_endian)
    {
        std::string out = bom;
        for (const char c : text)
        {
            std::string unit(width, '\0');
            unit[big_endian ? width - 1 : 0] = c;
            out += unit;
        }
        return out;
    };
    const std::vector<std::pair<const char *, std::string>> files = {
        { "le_bom", wide("\xFF\xFE", 2, false) },
        { "be_bom", wide("\xFE\xFF", 2, true) },
        { "le", wide("", 2, false) },
        { "be", wide("", 2, true) },
        { "utf32_le", wide(std::string("\xFF\xFE\0\0", 4), 4, false) },
        { "utf32_be", wide("", 4, true) },
    };
    for (const auto &[name, contents] : files)
    {
        TmpFile file(tmp_path((std::string("rast_precheck_wide_") + name + ".amf").c_str()), contents);
        expect_reason(
            ".amf", file.path, "'" + file.path + "' is AMF in UTF-16 or UTF-32, which is unsupported; save it as UTF-8"
        );
    }

    TmpFile bom(tmp_path("rast_precheck_utf8_bom.amf"), "\xEF\xBB\xBF<amf unit=\"mm\"/>\n");
    expect_accepted(".amf", bom.path);
}

// The CDATA text ends in ']', so its "]]>" overlaps a bracket already read; the section still
// ends there and the file is well formed.
TEST(assimp_prechecks, amf_cdata_ending_in_a_bracket_is_read_through)
{
    TmpFile file(
        tmp_path("rast_precheck_cdata_bracket.amf"),
        "<amf><metadata type=\"name\"><![CDATA[x]]]></metadata>"
        "<texture id=\"t\" type=\"grayscale\" width=\"1\" height=\"1\" depth=\"1\">AA==</texture></amf>"
    );
    expect_accepted(".amf", file.path);
}

// The XML parser skips comments and processing instructions in a DOCTYPE's internal subset
// whole, so a bracket or quote inside one neither opens nor closes anything.
TEST(assimp_prechecks, amf_doctype_comments_are_skipped_whole)
{
    for (const char *subset : { "<!-- [ -->", "<!-- don't -->", "<?pi [ ?>", "<!ENTITY e \"]>\">" })
    {
        TmpFile file(
            tmp_path("rast_precheck_doctype.amf"), std::string("<!DOCTYPE amf [") + subset + "]>\n<amf unit=\"mm\"/>\n"
        );
        expect_accepted(".amf", file.path);
    }

    TmpFile hidden(
        tmp_path("rast_precheck_doctype_bigtex.amf"),
        "<!DOCTYPE amf [<!-- ] -->]>\n<amf><texture id=\"t\" type=\"grayscale\" width=\"65536\" "
        "height=\"65536\" depth=\"2\">AA==</texture></amf>"
    );
    expect_reason(".amf", hidden.path, "declared texture size in '" + hidden.path + "' exceeds the file size");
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

    // Both sizes fit 32 bits, so only the comparison with the file size rejects them.
    TmpFile large_plane(
        tmp_path("rast_precheck_bigtex_plane.amf"),
        R"(<amf><texture id="t" type="grayscale" width="1000" height="1000">AA==</texture></amf>)"
    );
    expect_reason(
        ".amf", large_plane.path, "declared texture size in '" + large_plane.path + "' exceeds the file size"
    );
    TmpFile large_depth(
        tmp_path("rast_precheck_bigtex_depth.amf"),
        R"(<amf><texture id="t" type="grayscale" width="1" height="1" depth="1000000">AA==</texture></amf>)"
    );
    expect_reason(
        ".amf", large_depth.path, "declared texture size in '" + large_depth.path + "' exceeds the file size"
    );

    TmpFile sane(tmp_path("rast_precheck_bigtex_sane.amf"), kAmfTexturedTriangle);
    expect_accepted(".amf", sane.path);
}

TEST(assimp_prechecks, md5mesh_oversized_declared_counts_fail_the_prescreen)
{
    for (const std::string keyword : { "numverts", "numtris", "numweights" })
    {
        TmpFile file(
            tmp_path("rast_precheck_big.md5mesh"),
            "MD5Version 10\nnumJoints 1\nnumMeshes 1\njoints {\n\"o\" -1 ( 0 0 0 ) ( 0 0 0 )\n}\n"
            "mesh {\n" +
                keyword + " 2000000000\n}\n"
        );
        expect_reason(".md5mesh", file.path, "declared element counts in '" + file.path + "' exceed the file size");
    }

    TmpFile sane(tmp_path("rast_precheck_big_sane.md5mesh"), kMd5MeshTriangle);
    expect_accepted(".md5mesh", sane.path);
}

TEST(assimp_prechecks, ac_oversized_subdivision_fails_the_prescreen)
{
    TmpFile file(tmp_path("rast_precheck_subdiv.ac"), "AC3Db\nsubdiv 13\nOBJECT world\nkids 0\n");
    expect_reason(".ac", file.path, "subdivision level in '" + file.path + "' exceeds the supported maximum of 6");

    TmpFile largest(tmp_path("rast_precheck_subdiv_largest.ac"), "AC3Db\nsubdiv 6\nOBJECT world\nkids 0\n");
    expect_accepted(".ac", largest.path);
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

TEST(assimp_prechecks, off_cr_comment_does_not_hide_declared_counts)
{
    TmpFile file(tmp_path("rast_precheck_counts_cr_comment.off"), "OFF\r# generated model\r999999999 1 0\r");
    expect_reason(".off", file.path, "declared vertex or face count in '" + file.path + "' exceeds the file size");
}

// nOFF puts the dimension on its own line before the counts.
TEST(assimp_prechecks, noff_dimension_precedes_declared_counts)
{
    TmpFile file(tmp_path("rast_precheck_counts_noff.off"), "nOFF\n3\n3 999999999 0\n");
    expect_reason(".off", file.path, "declared vertex or face count in '" + file.path + "' exceeds the file size");

    TmpFile combined(tmp_path("rast_precheck_counts_cnoff.off"), "CnOFF\n3\n3 999999999 0\n");
    expect_reason(
        ".off", combined.path, "declared vertex or face count in '" + combined.path + "' exceeds the file size"
    );
}

TEST(assimp_prechecks, off_count_arithmetic_cannot_wrap)
{
    TmpFile file(tmp_path("rast_precheck_counts_wrap.off"), "OFF\n3074457345618258603 1 0\n");
    expect_reason(".off", file.path, "declared vertex or face count in '" + file.path + "' exceeds the file size");
}

TEST(assimp_prechecks, amf_scans_texture_after_a_long_prefix)
{
    std::string contents = "<?xml version=\"1.0\"?>\n<amf unit=\"millimeter\">\n<!--";
    contents.append((size_t{ 8 } * 1024 * 1024) + 1, 'x');
    contents += "-->\n<texture id=\"t\" type=\"grayscale\" width=\"65536\" height=\"65536\" "
                "depth=\"2\">AA==</texture>\n</amf>\n";
    TmpFile file(tmp_path("rast_precheck_bigtex_late.amf"), contents);
    expect_reason(".amf", file.path, "declared texture size in '" + file.path + "' exceeds the file size");
}

TEST(assimp_prechecks, md5mesh_overlong_line_does_not_hide_counts)
{
    const std::string contents = "MD5Version 10\ncommandline \"" + std::string(size_t{ 70 } * 1024, 'x') +
                                 "\"\nnumJoints 1\nnumMeshes 1\nnumverts 2000000000\n";
    TmpFile file(tmp_path("rast_precheck_big_long.md5mesh"), contents);
    expect_reason(".md5mesh", file.path, "declared element counts in '" + file.path + "' exceed the file size");
}

TEST(assimp_prechecks, ac_overlong_line_does_not_hide_subdivision)
{
    const std::string contents =
        "AC3Db\ndata \"" + std::string(size_t{ 70 } * 1024, 'x') + "\"\nsubdiv 7\nOBJECT world\nkids 0\n";
    TmpFile file(tmp_path("rast_precheck_subdiv_long.ac"), contents);
    expect_reason(".ac", file.path, "subdivision level in '" + file.path + "' exceeds the supported maximum of 6");
}

namespace
{
    // The deepest Collada node tree the precheck accepts, counting the visual scene as a level.
    constexpr size_t COLLADA_MAX_DEPTH = 2048;

    // A Collada document whose visual scene holds `scene`, with `library` as its <library_nodes>.
    std::string collada_document(const std::string &scene, const std::string &library = "")
    {
        std::string out = "<?xml version=\"1.0\"?>\n<COLLADA version=\"1.4.1\">\n<!-- <node> in a comment -->\n";
        if (!library.empty())
        {
            out += "<library_nodes>" + library + "</library_nodes>\n";
        }
        out += "<library_visual_scenes><visual_scene id=\"s\">" + scene + "</visual_scene></library_visual_scenes>\n";
        out += "<scene><instance_visual_scene url=\"#s\"/></scene>\n</COLLADA>\n";
        return out;
    }

    // `count` nested nodes, the innermost holding `inner`.
    std::string node_chain(size_t count, const std::string &inner = "")
    {
        std::string out;
        for (size_t i = 0; i < count; i++)
        {
            out += "<node id=\"c" + std::to_string(i) + "\">";
        }
        out += inner;
        for (size_t i = 0; i < count; i++)
        {
            out += "</node>";
        }
        return out;
    }

    std::string too_deep(const std::string &path, size_t levels)
    {
        return "Collada node hierarchy in '" + path + "' is " + std::to_string(levels) +
               " levels deep, past the supported maximum of " + std::to_string(COLLADA_MAX_DEPTH);
    }
} // namespace

TEST(assimp_prechecks, collada_nesting_depth)
{
    TmpFile at_limit(tmp_path("rast_precheck_collada_limit.dae"), collada_document(node_chain(COLLADA_MAX_DEPTH - 1)));
    expect_accepted(".dae", at_limit.path);
    TmpFile past(tmp_path("rast_precheck_collada_past.dae"), collada_document(node_chain(COLLADA_MAX_DEPTH)));
    expect_reason(".dae", past.path, too_deep(past.path, COLLADA_MAX_DEPTH + 1));
    // A self-closing node is a level of its own; other elements are none.
    TmpFile wide(
        tmp_path("rast_precheck_collada_wide.dae"),
        collada_document(node_chain(COLLADA_MAX_DEPTH - 2, "<node id=\"leaf\"/><extra><technique/></extra>"))
    );
    expect_accepted(".dae", wide.path);
}

// Each library node instances the next, so the tree Assimp builds is deep though no element is.
TEST(assimp_prechecks, collada_instance_chain_depth)
{
    const auto library = [](size_t count)
    {
        std::string out;
        for (size_t i = 0; i < count; i++)
        {
            out += "<node id=\"l" + std::to_string(i) + "\">";
            if (i + 1 < count)
            {
                out += "<instance_node url=\"#l" + std::to_string(i + 1) + "\"/>";
            }
            out += "</node>";
        }
        return out;
    };
    const std::string scene = R"(<node id="root"><instance_node url="#l0"/></node>)";
    // The visual scene and its node, then each library node.
    TmpFile within(
        tmp_path("rast_precheck_collada_chain.dae"), collada_document(scene, library(COLLADA_MAX_DEPTH - 2))
    );
    expect_accepted(".dae", within.path);
    TmpFile past(tmp_path("rast_precheck_collada_chain_past.dae"), collada_document(scene, library(COLLADA_MAX_DEPTH)));
    expect_reason(".dae", past.path, too_deep(past.path, COLLADA_MAX_DEPTH + 2));
}

TEST(assimp_prechecks, collada_instance_by_name_counts)
{
    // Assimp falls back to a node's name when no node has the url's id.
    const std::string library = R"(<node id="deep" name="named">)" + node_chain(COLLADA_MAX_DEPTH) + "</node>";
    TmpFile file(
        tmp_path("rast_precheck_collada_named.dae"),
        collada_document(R"(<node id="root"><instance_node url="#named"/></node>)", library)
    );
    expect_reason(".dae", file.path, too_deep(file.path, COLLADA_MAX_DEPTH + 3));
}

TEST(assimp_prechecks, collada_instance_cycle)
{
    const std::string cycle = "Collada nodes in '%' instance each other in a cycle";
    const auto expected = [&](const std::string &path)
    {
        std::string out = cycle;
        out.replace(out.find('%'), 1, path);
        return out;
    };
    TmpFile self(
        tmp_path("rast_precheck_collada_self.dae"), collada_document(
                                                        R"(<node id="root"><instance_node url="#loop"/></node>)",
                                                        R"(<node id="loop"><instance_node url="#loop"/></node>)"
                                                    )
    );
    expect_reason(".dae", self.path, expected(self.path));
    // A node that instances its own ancestor, the visual scene.
    TmpFile ancestor(
        tmp_path("rast_precheck_collada_ancestor.dae"),
        collada_document(R"(<node id="a"><node id="b"><instance_node url="#s"/></node></node>)")
    );
    expect_reason(".dae", ancestor.path, expected(ancestor.path));
    // A reference to nothing is no level, and a url that is not a fragment is not followed.
    TmpFile dangling(
        tmp_path("rast_precheck_collada_dangling.dae"),
        collada_document(R"(<node id="a"><instance_node url="#nowhere"/><instance_node url="a"/></node>)")
    );
    expect_accepted(".dae", dangling.path);
}

// Assimp reads Collada from .xml as well, while other XML formats nest as they like.
TEST(assimp_prechecks, collada_depth_in_xml)
{
    TmpFile collada(tmp_path("rast_precheck_collada_deep.xml"), collada_document(node_chain(COLLADA_MAX_DEPTH)));
    expect_reason(".xml", collada.path, too_deep(collada.path, COLLADA_MAX_DEPTH + 1));
    TmpFile other(
        tmp_path("rast_precheck_other_deep.xml"),
        "<?xml version=\"1.0\"?><scene>" + node_chain(COLLADA_MAX_DEPTH) + "</scene>"
    );
    expect_accepted(".xml", other.path);
}

// pugixml, which Assimp reads Collada with, takes UTF-16 too; the check must see its tags.
TEST(assimp_prechecks, collada_depth_in_utf16)
{
    const std::string narrow = collada_document(node_chain(COLLADA_MAX_DEPTH));
    std::string wide = "\xFF\xFE";
    for (const char c : narrow)
    {
        wide += c;
        wide += '\0';
    }
    TmpFile file(tmp_path("rast_precheck_collada_utf16.dae"), wide);
    expect_reason(".dae", file.path, too_deep(file.path, COLLADA_MAX_DEPTH + 1));
}
