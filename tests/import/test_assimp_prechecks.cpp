#include "tests/test.h"
#include "tests/loader_util.h"

#include "src/import/formats/assimp_prechecks.h"
#include "src/import/formats/assimp_scan.h"
#include "tests/import/assimp_models.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    using assimp_models::kAmfTexturedTriangle;
    using assimp_models::kMd5MeshTriangle;

    std::string reason_for(std::string_view extension, const std::string &path)
    {
        std::string error;
        std::optional<importer::assimp::Document> document = importer::assimp::open_document(extension, path, error);
        return document ? importer::assimp::precheck(extension, *document) : error;
    }

    void expect_reason(std::string_view extension, const std::string &path, const std::string &expected)
    {
        const std::string reason = reason_for(extension, path);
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
        const std::string reason = reason_for(extension, path);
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

// An unreadable file is Assimp's own open error to report, not a grid mismatch.
TEST(assimp_prechecks, missing_terragen_file_is_accepted)
{
    const std::string absent = tmp_path("rast_precheck_absent.ter");
    std::remove(absent.c_str());
    expect_accepted(".ter", absent);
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
