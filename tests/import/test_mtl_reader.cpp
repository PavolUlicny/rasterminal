#include "tests/test.h"

#include "src/import/formats/mtl_reader.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace obj = importer::obj;

namespace
{
    obj::MtlLibrary parse_ok(const std::string &text)
    {
        obj::MtlLibrary library;
        std::string error;
        if (!obj::parse_mtl(text, library, error))
        {
            ASSERT_FAIL("parse_mtl failed: " + error);
        }
        return library;
    }

    obj::MapStatement only_map(const std::string &statement)
    {
        obj::MtlLibrary library = parse_ok("newmtl m\n" + statement + "\n");
        ASSERT_EQ(library.materials[0].maps.size(), size_t{ 1 });
        return std::move(library.materials[0].maps[0]);
    }

    void expect_error(const std::string &statement, const std::string &message)
    {
        obj::MtlLibrary library;
        std::string error;
        ASSERT_FALSE(obj::parse_mtl("newmtl m\n" + statement + "\n", library, error));
        if (error.find(message) == std::string::npos)
        {
            ASSERT_FAIL("'" + statement + "' failed with '" + error + "', expected '" + message + "'");
        }
    }

    bool rgb_near(const std::optional<obj::Rgb> &color, float r, float g, float b)
    {
        constexpr float kTolerance = 1e-5f;
        return color && std::fabs((*color)[0] - r) < kTolerance && std::fabs((*color)[1] - g) < kTolerance &&
               std::fabs((*color)[2] - b) < kTolerance;
    }
} // namespace

TEST(mtl_reader, colors)
{
    const obj::MtlLibrary library = parse_ok("\xEF\xBB\xBFnewmtl  my mat \n"
                                             "Ka 0.5\n"
                                             "Kd 0.1 0.2 0.3\n"
                                             "Ks xyz 0.95047 1 1.08883\n"
                                             "Ke spectral glow.rfl 2\n"
                                             "Tf 1 1 1\n"
                                             "Kt 0.5 0.25 0\n");
    ASSERT_EQ(library.materials.size(), size_t{ 1 });
    const obj::MtlMaterial &material = library.materials[0];
    ASSERT_TRUE(material.name == "my mat");
    ASSERT_EQ(material.line, uint64_t{ 1 });
    ASSERT_TRUE(rgb_near(material.ka, 0.5f, 0.5f, 0.5f));
    ASSERT_TRUE(rgb_near(material.kd, 0.1f, 0.2f, 0.3f));
    // D65 white in XYZ is white in linear sRGB, to the matrix's precision.
    ASSERT_TRUE(
        material.ks && std::fabs((*material.ks)[0] - 1.0f) < 1e-3f && std::fabs((*material.ks)[2] - 1.0f) < 1e-3f
    );
    ASSERT_FALSE(material.ke.has_value());
    const std::vector<std::pair<std::string, std::string>> spectral = { { "Ke", "spectral glow.rfl 2" } };
    ASSERT_TRUE(material.spectral == spectral);
    // Kt is Tf's older spelling, and the later statement wins.
    ASSERT_TRUE(rgb_near(material.tf, 0.5f, 0.25f, 0.0f));
}

TEST(mtl_reader, scalars)
{
    const obj::MtlLibrary library = parse_ok("newmtl a\n"
                                             "Ns 96\nNi 1.45\nd 0.75\nTr 0.1\nsharpness 60\nillum 2.0\n"
                                             "Pr 0\nPm 1\nPs 0.2\nPc 0.3\nPcr 0.4\naniso 0.5\n"
                                             "newmtl b\nd -halo 0.25\n");
    const obj::MtlMaterial &a = library.materials[0];
    ASSERT_NEAR(a.ns.value_or(-1.0f), 96.0f, 1e-6f);
    ASSERT_NEAR(a.ni.value_or(-1.0f), 1.45f, 1e-6f);
    ASSERT_NEAR(a.d.value_or(-1.0f), 0.75f, 1e-6f);
    ASSERT_FALSE(a.halo);
    ASSERT_NEAR(a.tr.value_or(-1.0f), 0.1f, 1e-6f);
    const std::vector<std::pair<std::string, std::string>> other = { { "sharpness", "60" } };
    ASSERT_TRUE(a.other == other);
    ASSERT_EQ(a.illum.value_or(-1), 2);
    ASSERT_NEAR(a.pr.value_or(-1.0f), 0.0f, 1e-6f);
    ASSERT_NEAR(a.pm.value_or(-1.0f), 1.0f, 1e-6f);
    ASSERT_NEAR(a.ps.value_or(-1.0f), 0.2f, 1e-6f);
    ASSERT_NEAR(a.pc.value_or(-1.0f), 0.3f, 1e-6f);
    ASSERT_NEAR(a.pcr.value_or(-1.0f), 0.4f, 1e-6f);
    ASSERT_NEAR(a.aniso.value_or(-1.0f), 0.5f, 1e-6f);
    const obj::MtlMaterial &b = library.materials[1];
    ASSERT_TRUE(b.halo);
    ASSERT_NEAR(b.d.value_or(-1.0f), 0.25f, 1e-6f);
    ASSERT_FALSE(b.ns.has_value());
}

TEST(mtl_reader, map_options)
{
    const obj::MapStatement map = only_map("map_Kd -blendu off -blendv on -cc on -clamp on -bm 0.5 -boost 2 "
                                           "-texres 512 -imfchan R -mm 0.1 0.9 -o 1 2 3 -s 4 5 -t 6 "
                                           "-type sphere -colorspace srgb  my file.png ");
    ASSERT_TRUE(map.keyword == "map_Kd");
    ASSERT_TRUE(map.file == "my file.png");
    ASSERT_EQ(map.blendu, obj::Switch::Off);
    ASSERT_EQ(map.blendv, obj::Switch::On);
    ASSERT_EQ(map.cc, obj::Switch::On);
    ASSERT_EQ(map.clamp, obj::Switch::On);
    ASSERT_NEAR(map.bm.value_or(-1.0), 0.5, 1e-12);
    ASSERT_NEAR(map.boost.value_or(-1.0), 2.0, 1e-12);
    ASSERT_NEAR(map.texres.value_or(-1.0), 512.0, 1e-12);
    ASSERT_EQ(map.imfchan, 'r');
    ASSERT_EQ(map.mms, size_t{ 2 });
    ASSERT_NEAR(map.mm[1], 0.9, 1e-12);
    ASSERT_EQ(map.offsets, size_t{ 3 });
    ASSERT_NEAR(map.offset[2], 3.0, 1e-12);
    ASSERT_EQ(map.scales, size_t{ 2 });
    ASSERT_NEAR(map.scale[1], 5.0, 1e-12);
    ASSERT_NEAR(map.scale[2], 1.0, 1e-12);
    ASSERT_EQ(map.turbulences, size_t{ 1 });
    ASSERT_TRUE(map.type == "sphere");
    ASSERT_TRUE(map.colorspace == "srgb");
    ASSERT_TRUE(map.unknown.empty());
}

// Optional numbers never take the last token, which names the file even when it is a number
// or looks like an option; an unknown option takes the tokens up to the next option.
TEST(mtl_reader, map_arguments_leave_the_file)
{
    ASSERT_TRUE(only_map("map_Kd -o 0.5 2.png").file == "2.png");
    ASSERT_EQ(only_map("map_Kd -o 0.5 2.png").offsets, size_t{ 1 });
    ASSERT_TRUE(only_map("map_Kd -s 1 2 3 4").file == "4");
    ASSERT_EQ(only_map("map_Kd -s 1 2 3 4").scales, size_t{ 3 });
    // One number scales u alone.
    ASSERT_NEAR(only_map("map_Kd -s 2 x.png").scale[1], 1.0, 1e-12);
    ASSERT_TRUE(only_map("map_Kd -clamp on -x.png").file == "-x.png");
    const obj::MapStatement unknown = only_map("map_Kd -foo a b -o 1 x.png");
    ASSERT_TRUE(unknown.unknown == std::vector<std::string>({ "foo" }));
    ASSERT_EQ(unknown.offsets, size_t{ 1 });
    ASSERT_TRUE(unknown.file == "x.png");
    ASSERT_TRUE(only_map("map_Kd -foo x.png").file == "x.png");
    ASSERT_TRUE(only_map("map_Kd \"a b.png\"").file == "a b.png");
    ASSERT_TRUE(only_map("bump -bm 2 b.png").keyword == "bump");
    ASSERT_TRUE(only_map("refl -type cube_top t.png").type == "cube_top");
    // A repeated option replaces the earlier one, the components it leaves out included.
    const obj::MapStatement repeated = only_map("map_Kd -o 1 2 3 -o 4 x.png");
    ASSERT_EQ(repeated.offsets, size_t{ 1 });
    ASSERT_NEAR(repeated.offset[0], 4.0, 1e-12);
    ASSERT_NEAR(repeated.offset[1], 0.0, 1e-12);
}

TEST(mtl_reader, statements_without_a_field_and_orphans)
{
    const obj::MtlLibrary library = parse_ok("Kd 1 1 1\nfoo\nnewmtl\nanisor 0.125\nzz 1  2\nmap_aat on\n");
    ASSERT_EQ(library.orphans, uint64_t{ 2 });
    const obj::MtlMaterial &material = library.materials[0];
    ASSERT_TRUE(material.name.empty());
    const std::vector<std::pair<std::string, std::string>> expected = {
        { "anisor", "0.125" },
        { "zz", "1  2" },
        { "map_aat", "on" },
    };
    ASSERT_TRUE(material.other == expected);
    ASSERT_TRUE(material.maps.empty());
}

TEST(mtl_reader, rejects_malformed_statements)
{
    const std::vector<std::pair<std::string, std::string>> cases = {
        { "Kd 1 2", "line 2: Kd takes 1 or 3 numbers, not 2" },
        { "Kd 1 2 3 4", "Kd takes 1 or 3 numbers" },
        { "Kd", "Kd takes 1 or 3 numbers, not 0" },
        { "Kd spectral", "Kd spectral names no curve file" },
        { "Kd x", "Kd value 'x' is not a number" },
        { "Ka 1e99", "Ka value '1e99' is out of range" },
        { "Ns", "Ns takes one number" },
        { "Ns 1 2", "Ns takes one number" },
        { "d -halo", "d takes one number" },
        { "Kd spectral c.rfl x", "Kd value 'x' is not a number" },
        { "Kd spectral c.rfl 1 2", "Kd spectral takes a curve file and a factor" },
        { "Kd xyz 2e38 0 0", "Kd 'xyz 2e38 0 0' is out of range as RGB" },
        { "d 1.5", "d '1.5' is not between 0 and 1" },
        { "d -halo -0.5", "d '-0.5' is not between 0 and 1" },
        { "Tr -1", "Tr '-1' is not between 0 and 1" },
        { "illum 2.5", "illum '2.5' is not an illumination model" },
        { "illum 11", "illum '11' is not an illumination model" },
        { "illum 1e30", "illum '1e30' is not an illumination model" },
        { "anisor x", "anisor value 'x' is not a number" },
        { "sharpness", "sharpness takes one number" },
        { "map_aat yes", "map_aat takes on or off, not 'yes'" },
        { "map_Kd", "map_Kd names no file" },
        { "map_Kd -clamp on", "map_Kd names no file" },
        { "map_Kd -clamp", "map_Kd names no file" },
        { "map_Kd \"\"", "map_Kd names no file" },
        { "map_Kd -clamp maybe x.png", "map_Kd -clamp takes on or off, not 'maybe'" },
        { "map_Kd -bm x y.png", "map_Kd -bm value 'x' is not a number" },
        { "map_Kd -o 1e999 y.png", "map_Kd -o value '1e999' is out of range" },
        { "map_Kd -o 1 1e999 y.png", "map_Kd -o value '1e999' is out of range" },
        { "map_Kd -mm 0 y.png", "map_Kd -mm value 'y.png' is not a number" },
        { "refl -type torus t.png", "refl -type 'torus' is not a projection" },
        { "map_Kd -imfchan q x.png", "map_Kd -imfchan takes r, g, b, m, l or z, not 'q'" },
        { "map_Kd -imfchan rg x.png", "not 'rg'" },
        { "map_Kd -colorspace -clamp on paint.png", "map_Kd -colorspace names no color space before '-clamp'" },
    };
    for (const auto &[statement, message] : cases)
    {
        expect_error(statement, message);
    }
    // A statement before the first newmtl belongs to no material but is still checked.
    obj::MtlLibrary library;
    std::string error;
    ASSERT_FALSE(obj::parse_mtl("Kd x\nnewmtl m\n", library, error));
    ASSERT_TRUE(error == "line 1: Kd value 'x' is not a number");
    // The line is the one the statement starts on.
    ASSERT_FALSE(obj::parse_mtl("newmtl m\n\nKd 1 \\\n 2\n", library, error));
    ASSERT_TRUE(error == "line 3: Kd takes 1 or 3 numbers, not 2");
    // MTL, like OBJ, is ASCII; UTF-16 would read as one unknown statement per line.
    for (const std::string_view bom : { std::string_view("\xFF\xFE", 2), std::string_view("\xFE\xFF", 2) })
    {
        ASSERT_FALSE(obj::parse_mtl(std::string(bom) + "newmtl m\n", library, error));
        ASSERT_TRUE(error == "MTL is UTF-16 text; the format is ASCII");
    }
}

// Material names and map file names keep '#' as text, so a backslash after one still continues
// the line.
TEST(mtl_reader, names_continue_past_a_hash_token)
{
    const obj::MtlLibrary library = parse_ok("newmtl #m\\\n x\nmap_Kd #1\\\n.png\n");
    ASSERT_EQ(library.materials.size(), size_t{ 1 });
    const obj::MtlMaterial &material = library.materials[0];
    ASSERT_TRUE(material.name == "#m  x");
    ASSERT_EQ(material.maps.size(), size_t{ 1 });
    ASSERT_TRUE(material.maps[0].file == "#1 .png");
}

// A token starting with '#' ends a value statement, as in OBJ; a '#' inside a token is text.
TEST(mtl_reader, value_statements_end_at_a_comment)
{
    const obj::MtlLibrary library =
        parse_ok("newmtl m\nKd 1 0.5 0 # orange\nNs 10 #shiny\nillum 2 # lit\nsharpness 60 # note\nfoo a#b c\n"
                 "map_aat on # antialias\n");
    const obj::MtlMaterial &material = library.materials[0];
    ASSERT_TRUE(material.kd.has_value());
    ASSERT_NEAR(material.ns.value_or(-1.0f), 10.0f, 0.0f);
    ASSERT_EQ(material.illum.value_or(-1), 2);
    const std::vector<std::pair<std::string, std::string>> other = { { "sharpness", "60" },
                                                                     { "foo", "a#b c" },
                                                                     { "map_aat", "on" } };
    ASSERT_TRUE(material.other == other);
}

// A spectral curve is a file name, and a file name may start with '#'; a comment after it
// still ends the statement.
TEST(mtl_reader, spectral_curve_file_keeps_its_hash)
{
    const obj::MtlLibrary library = parse_ok("newmtl m\nKd spectral #curve.rfl 1 # note\nKs spectral #2.rfl\n");
    const std::vector<std::pair<std::string, std::string>> spectral = { { "Kd", "spectral #curve.rfl 1" },
                                                                        { "Ks", "spectral #2.rfl" } };
    ASSERT_TRUE(library.materials[0].spectral == spectral);
}
