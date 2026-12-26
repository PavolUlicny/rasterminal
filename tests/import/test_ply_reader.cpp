#include "tests/loader_util.h"
#include "tests/test.h"

#include "src/import/formats/ply_reader.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace ply = importer::ply;

namespace
{
    class BinaryWriter
    {
      public:
        explicit BinaryWriter(bool big_endian) : big_(big_endian) {}

        void u8(uint8_t value) { emit(value, 1); }
        void s8(int8_t value) { emit(static_cast<uint8_t>(value), 1); }
        void u16(uint16_t value) { emit(value, 2); }
        void s16(int16_t value) { emit(static_cast<uint16_t>(value), 2); }
        void u32(uint32_t value) { emit(value, 4); }
        void s32(int32_t value) { emit(static_cast<uint32_t>(value), 4); }
        void f32(float value)
        {
            uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            emit(bits, 4);
        }
        void f64(double value)
        {
            uint64_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            emit(bits, 8);
        }

        [[nodiscard]] const std::string &bytes() const noexcept { return bytes_; }

      private:
        void emit(uint64_t bits, size_t width)
        {
            for (size_t i = 0; i < width; i++)
            {
                const size_t shift = big_ ? 8 * (width - 1 - i) : 8 * i;
                bytes_.push_back(static_cast<char>((bits >> shift) & 0xFFU));
            }
        }

        bool big_ = false;
        std::string bytes_;
    };

    ply::File read_ok(const std::string &path)
    {
        ply::File file;
        std::string error;
        if (!ply::read_file(path, file, error))
        {
            ASSERT_FAIL("read_file(\"" + path + "\") failed: " + error);
        }
        return file;
    }

    void expect_failure(const std::string &contents, const char *name, const std::string &needle = std::string())
    {
        const TmpFile file(tmp_path(name), contents);
        ply::File out;
        out.header.version = "sentinel";
        out.columns.resize(1);
        std::string error;
        ASSERT_FALSE(ply::read_file(file.path, out, error));
        ASSERT_FALSE(error.empty());
        ASSERT_TRUE(out.header.version.empty());
        ASSERT_TRUE(out.header.elements.empty());
        ASSERT_TRUE(out.columns.empty());
        if (!needle.empty())
        {
            ASSERT_TRUE(error.find(needle) != std::string::npos);
        }
    }

    std::string ascii_single(const char *type, const char *value)
    {
        return std::string("ply\nformat ascii 1.0\nelement vertex 1\nproperty ") + type + " x\nend_header\n" + value;
    }
} // namespace

TEST(ply_reader, header_fields)
{
    const std::string header = "ply\n"
                               "format ascii 1.0\n"
                               "comment made by the test\n"
                               "comment second comment\n"
                               "obj_info object record\n"
                               "element vertex 3\n"
                               "property float x\n"
                               "property float y\n"
                               "property float z\n"
                               "element face 1\n"
                               "property list uchar int vertex_indices\n"
                               "end_header\n";
    const std::string body = "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";

    const auto check = [](const ply::File &file)
    {
        ASSERT_EQ(file.header.format, ply::Format::Ascii);
        ASSERT_TRUE(file.header.version == "1.0");
        ASSERT_EQ(file.header.comments.size(), 2U);
        ASSERT_TRUE(file.header.comments[0] == "made by the test");
        ASSERT_TRUE(file.header.comments[1] == "second comment");
        ASSERT_EQ(file.header.obj_info.size(), 1U);
        ASSERT_TRUE(file.header.obj_info[0] == "object record");

        ASSERT_EQ(file.header.elements.size(), 2U);
        const ply::Element &vertex = file.header.elements[0];
        ASSERT_TRUE(vertex.name == "vertex");
        ASSERT_EQ(vertex.count, 3U);
        ASSERT_EQ(vertex.properties.size(), 3U);
        ASSERT_TRUE(vertex.properties[0].name == "x");
        ASSERT_EQ(vertex.properties[0].type, ply::Type::Float32);
        ASSERT_FALSE(vertex.properties[0].is_list);
        ASSERT_TRUE(vertex.properties[1].name == "y");
        ASSERT_EQ(vertex.properties[1].type, ply::Type::Float32);
        ASSERT_TRUE(vertex.properties[2].name == "z");
        ASSERT_EQ(vertex.properties[2].type, ply::Type::Float32);

        const ply::Element &face = file.header.elements[1];
        ASSERT_TRUE(face.name == "face");
        ASSERT_EQ(face.count, 1U);
        ASSERT_EQ(face.properties.size(), 1U);
        ASSERT_TRUE(face.properties[0].name == "vertex_indices");
        ASSERT_TRUE(face.properties[0].is_list);
        ASSERT_EQ(face.properties[0].type, ply::Type::Int32);
        ASSERT_EQ(face.properties[0].count_type, ply::Type::UInt8);

        ASSERT_EQ(file.columns.size(), 2U);
        ASSERT_EQ(file.columns[0].size(), 3U);
        ASSERT_EQ(file.columns[0][0].size(), 3U);
        ASSERT_TRUE(file.columns[0][0].offsets.empty());
        ASSERT_EQ(file.columns[0][2].size(), 3U);
        ASSERT_EQ(file.columns[0][1].value(2), 1.0);

        const ply::Column &indices = file.columns[1][0];
        ASSERT_EQ(indices.size(), 3U);
        ASSERT_EQ(indices.offsets.size(), 2U);
        ASSERT_EQ(indices.offsets[0], 0U);
        ASSERT_EQ(indices.offsets[1], 3U);
        ASSERT_EQ(indices.value(0), 0.0);
        ASSERT_EQ(indices.value(1), 1.0);
        ASSERT_EQ(indices.value(2), 2.0);
    };

    {
        const TmpFile file(tmp_path("ply_header.ply"), header + body);
        check(read_ok(file.path));
    }

    std::string crlf;
    for (const char c : header + body)
    {
        if (c == '\n')
        {
            crlf += "\r\n";
        }
        else
        {
            crlf += c;
        }
    }
    {
        const TmpFile file(tmp_path("ply_header_crlf.ply"), crlf);
        check(read_ok(file.path));
    }
}

TEST(ply_reader, header_errors)
{
    expect_failure("notply\n", "ply_bad_first_line.ply");
    expect_failure(
        "ply\nformat ascii 1.0\nformat ascii 1.0\nelement vertex 0\nend_header\n", "ply_bad_format_twice.ply"
    );
    expect_failure("ply\nformat ascii 2.0\nelement vertex 0\nend_header\n", "ply_bad_version.ply");
    expect_failure(
        "ply\nformat ascii 1.0\nproperty float x\nelement vertex 0\nend_header\n", "ply_bad_property_early.ply"
    );
    expect_failure(
        "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float x\nend_header\n",
        "ply_bad_duplicate_property.ply"
    );
    expect_failure(
        "ply\nformat ascii 1.0\nelement face 0\nproperty list float int vertex_indices\nend_header\n",
        "ply_bad_list_count_type.ply"
    );
    expect_failure(
        "ply\nformat ascii 1.0\nelement vertex 0\nproperty quadruple x\nend_header\n", "ply_bad_property_type.ply",
        "unknown property type"
    );
    expect_failure("ply\nformat ascii 1.0\nelement vertex 0\n", "ply_bad_missing_end_header.ply");
    expect_failure(
        "ply\nformat ascii 1.0\ncomment " + std::string(70000, 'a') + "\nelement vertex 0\nend_header\n",
        "ply_bad_long_line.ply"
    );
}

TEST(ply_reader, elements_may_share_property_names)
{
    const TmpFile file(
        tmp_path("ply_shared_property_name.ply"),
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty uchar red\nelement face 1\nproperty uchar red\n"
        "end_header\n1\n2\n"
    );
    ASSERT_EQ(read_ok(file.path).header.elements.size(), size_t{ 2 });
}

TEST(ply_reader, unknown_header_lines_are_ignored_and_recorded)
{
    // Unknown header lines are skipped rather than rejected; the reader keeps the whole line.
    const std::string contents = "ply\nformat ascii 1.0\ncolour red\nelement vertex 1\n"
                                 "property float x\nend_header\n2.5\n";
    const TmpFile file(tmp_path("ply_ignored_line.ply"), contents);
    const ply::File parsed = read_ok(file.path);
    ASSERT_EQ(parsed.header.ignored_lines.size(), 1U);
    ASSERT_TRUE(parsed.header.ignored_lines[0] == "colour red");
    ASSERT_EQ(parsed.columns[0][0].value(0), 2.5);
}

TEST(ply_reader, unknown_format_spelling_leaves_no_format)
{
    // `FORMAT ascii 1.0` is an unknown line, so the file has no format at all.
    expect_failure(
        "ply\nFORMAT ascii 1.0\nelement vertex 0\nproperty float x\nend_header\n", "ply_ignored_format.ply",
        "header has no format"
    );
}

TEST(ply_reader, format_line_after_element_lines)
{
    // The format line may appear anywhere before end_header, also after element lines.
    const std::string contents = "ply\nelement vertex 1\nproperty float x\nformat ascii 1.0\nend_header\n3.5\n";
    const TmpFile file(tmp_path("ply_format_after_elements.ply"), contents);
    const ply::File parsed = read_ok(file.path);
    ASSERT_EQ(parsed.header.format, ply::Format::Ascii);
    ASSERT_EQ(parsed.columns[0][0].value(0), 3.5);
}

TEST(ply_reader, byte_order_mark_and_uppercase_magic)
{
    const std::string contents = "\xEF\xBB\xBF"
                                 "PLY\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n1.5\n";
    const TmpFile file(tmp_path("ply_bom_uppercase.ply"), contents);
    const ply::File parsed = read_ok(file.path);
    ASSERT_EQ(parsed.header.format, ply::Format::Ascii);
    ASSERT_EQ(parsed.columns[0][0].value(0), 1.5);
}

TEST(ply_reader, empty_header_lines_are_ignored)
{
    const std::string contents = "ply\n\nformat ascii 1.0\n\nelement vertex 1\nproperty float x\nend_header\n2.5\n";
    const TmpFile file(tmp_path("ply_empty_line.ply"), contents);
    const ply::File parsed = read_ok(file.path);
    ASSERT_TRUE(parsed.header.ignored_lines.empty());
    ASSERT_EQ(parsed.columns[0][0].value(0), 2.5);
}

TEST(ply_reader, indented_header_lines)
{
    const TmpFile file(
        tmp_path("ply_indented.ply"),
        "ply\n format ascii 1.0\n \t \n\telement vertex 1\n  property float x\n\tend_header\n2.5\n"
    );
    const ply::File parsed = read_ok(file.path);
    ASSERT_TRUE(parsed.header.ignored_lines.empty());
    ASSERT_EQ(parsed.columns[0][0].value(0), 2.5);
}

// Rhino ends header lines with a lone CR. The first body byte is an LF, which belongs to the
// value and not to the line end before it.
TEST(ply_reader, carriage_returns_end_header_lines)
{
    const std::string header = "ply\rformat binary_little_endian 1.0\rcomment by Rhino\relement vertex 2\r"
                               "property uchar x\rend_header\r";
    const TmpFile file(tmp_path("ply_cr.ply"), header + "\n\r");
    const ply::File parsed = read_ok(file.path);
    ASSERT_EQ(parsed.header.comments.size(), 1U);
    ASSERT_EQ(parsed.columns[0][0].value(0), 10.0);
    ASSERT_EQ(parsed.columns[0][0].value(1), 13.0);

    // After a CR LF line a lone CR is part of the text, and a binary body may start with one.
    const TmpFile mixed(
        tmp_path("ply_crlf_body_cr.ply"), "ply\r\nformat binary_little_endian 1.0\r\ncomment a\rb\r\n"
                                          "element vertex 2\r\nproperty uchar x\r\nend_header\r\n\r\n"
    );
    const ply::File kept = read_ok(mixed.path);
    ASSERT_TRUE(kept.header.comments == (std::vector<std::string>{ "a\rb" }));
    ASSERT_EQ(kept.columns[0][0].value(0), 13.0);
    ASSERT_EQ(kept.columns[0][0].value(1), 10.0);
}

TEST(ply_reader, type_names)
{
    const char *const properties[] = {
        "char", "int8",  "uchar", "uint8",  "short", "int16",   "ushort", "uint16",
        "int",  "int32", "uint",  "uint32", "float", "float32", "double", "float64",
    };
    const ply::Type types[] = {
        ply::Type::Int8,    ply::Type::Int8,    ply::Type::UInt8,   ply::Type::UInt8,
        ply::Type::Int16,   ply::Type::Int16,   ply::Type::UInt16,  ply::Type::UInt16,
        ply::Type::Int32,   ply::Type::Int32,   ply::Type::UInt32,  ply::Type::UInt32,
        ply::Type::Float32, ply::Type::Float32, ply::Type::Float64, ply::Type::Float64,
    };

    std::string header = "ply\nformat ascii 1.0\nelement vertex 0\n";
    for (size_t i = 0; i < sizeof(properties) / sizeof(properties[0]); i++)
    {
        header += std::string("property ") + properties[i] + " p" + std::to_string(i) + "\n";
    }
    header += "end_header\n";

    const TmpFile file(tmp_path("ply_type_names.ply"), header);
    const ply::File parsed = read_ok(file.path);
    ASSERT_EQ(parsed.header.elements.size(), 1U);
    ASSERT_EQ(parsed.header.elements[0].properties.size(), 16U);
    for (size_t i = 0; i < parsed.header.elements[0].properties.size(); i++)
    {
        ASSERT_EQ(parsed.header.elements[0].properties[i].type, types[i]);
    }
}

TEST(ply_reader, declared_counts_beyond_the_file_fail_before_allocation)
{
    const std::string binary = "ply\nformat binary_little_endian 1.0\nelement vertex 4000000000\n"
                               "property float x\nproperty float y\nproperty float z\nend_header\n" +
                               std::string(12, '\0');
    expect_failure(binary, "ply_count_binary.ply", "more than the file holds");

    const std::string ascii = "ply\nformat ascii 1.0\nelement vertex 4000000000\n"
                              "property float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n";
    expect_failure(ascii, "ply_count_ascii.ply", "more than the file holds");
}

TEST(ply_reader, element_rows_come_out_of_one_budget)
{
    // Every element declares 131072 double rows, 1 MiB, so each fits the 1 MiB body alone;
    // together they claim 8000 MiB of columns from a 1.3 MB file.
    std::string header = "ply\nformat binary_little_endian 1.0\n";
    for (int i = 0; i < 8000; i++)
    {
        header += "element e" + std::to_string(i) + " 131072\nproperty double x\n";
    }
    header += "end_header\n";
    expect_failure(
        header + std::string(size_t{ 131072 } * 8, '\0'), "ply_element_budget.ply", "more than the file holds"
    );
}

TEST(ply_reader, binary_little_and_big_endian_agree)
{
    const std::string header = "ply\nformat %s 1.0\nelement vertex 2\n"
                               "property int8 i8\nproperty uint8 u8\n"
                               "property int16 i16\nproperty uint16 u16\n"
                               "property int32 i32\nproperty uint32 u32\n"
                               "property float32 f32\nproperty float64 f64\nend_header\n";

    struct Row
    {
        int8_t i8;
        uint8_t u8;
        int16_t i16;
        uint16_t u16;
        int32_t i32;
        uint32_t u32;
        float f32;
        double f64;
    };
    const Row rows[] = {
        { -5, 200, -30000, 60000, -2000000000, 4000000000U, 1.5F, 1.0000000001 },
        { -128, 0, 32767, 65535, 2147483647, 4294967295U, -0.25F, -12345.6789 },
    };

    std::string little_header = header;
    little_header.replace(little_header.find("%s"), 2, "binary_little_endian");
    BinaryWriter little(false);
    for (const Row &row : rows)
    {
        little.s8(row.i8);
        little.u8(row.u8);
        little.s16(row.i16);
        little.u16(row.u16);
        little.s32(row.i32);
        little.u32(row.u32);
        little.f32(row.f32);
        little.f64(row.f64);
    }

    std::string big_header = header;
    big_header.replace(big_header.find("%s"), 2, "binary_big_endian");
    BinaryWriter big(true);
    for (const Row &row : rows)
    {
        big.s8(row.i8);
        big.u8(row.u8);
        big.s16(row.i16);
        big.u16(row.u16);
        big.s32(row.i32);
        big.u32(row.u32);
        big.f32(row.f32);
        big.f64(row.f64);
    }

    const TmpFile little_file(tmp_path("ply_binary_le.ply"), little_header + little.bytes());
    const TmpFile big_file(tmp_path("ply_binary_be.ply"), big_header + big.bytes());
    const ply::File le = read_ok(little_file.path);
    const ply::File be = read_ok(big_file.path);

    ASSERT_EQ(le.columns.size(), 1U);
    ASSERT_EQ(le.columns[0].size(), 8U);
    for (size_t p = 0; p < 8; p++)
    {
        ASSERT_EQ(le.columns[0][p].size(), 2U);
        for (size_t r = 0; r < 2; r++)
        {
            ASSERT_EQ(le.columns[0][p].value(r), be.columns[0][p].value(r));
        }
    }
    ASSERT_EQ(le.columns[0][0].value(0), -5.0);
    ASSERT_EQ(le.columns[0][1].value(0), 200.0);
    ASSERT_EQ(le.columns[0][2].value(0), -30000.0);
    ASSERT_EQ(le.columns[0][3].value(0), 60000.0);
    ASSERT_EQ(le.columns[0][4].value(0), -2000000000.0);
    ASSERT_EQ(le.columns[0][5].value(0), 4000000000.0);
    ASSERT_EQ(le.columns[0][6].value(0), 1.5);
    ASSERT_EQ(le.columns[0][7].value(0), 1.0000000001);
    ASSERT_EQ(le.columns[0][7].value(1), -12345.6789);
}

TEST(ply_reader, binary_lists)
{
    const std::string header = "ply\nformat binary_little_endian 1.0\nelement face 3\n"
                               "property list uchar int vertex_indices\nend_header\n";
    const int values[] = { 0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 9 };
    const uint8_t counts[] = { 3, 4, 5 };

    BinaryWriter writer(false);
    size_t next = 0;
    for (const uint8_t count : counts)
    {
        writer.u8(count);
        for (uint8_t i = 0; i < count; i++)
        {
            writer.s32(values[next]);
            next++;
        }
    }

    {
        const TmpFile file(tmp_path("ply_binary_lists.ply"), header + writer.bytes());
        const ply::File parsed = read_ok(file.path);
        const ply::Column &indices = parsed.columns[0][0];
        ASSERT_EQ(indices.size(), 12U);
        ASSERT_EQ(indices.offsets.size(), 4U);
        ASSERT_EQ(indices.offsets[0], 0U);
        ASSERT_EQ(indices.offsets[1], 3U);
        ASSERT_EQ(indices.offsets[2], 7U);
        ASSERT_EQ(indices.offsets[3], 12U);
        for (size_t i = 0; i < 12; i++)
        {
            ASSERT_EQ(indices.value(i), static_cast<double>(values[i]));
        }
    }

    const std::string ushort_header = "ply\nformat binary_little_endian 1.0\nelement face 1\n"
                                      "property list ushort int vertex_indices\nend_header\n";
    BinaryWriter ushort_writer(false);
    ushort_writer.u16(2);
    ushort_writer.s32(7);
    ushort_writer.s32(8);
    {
        const TmpFile file(tmp_path("ply_binary_list_ushort.ply"), ushort_header + ushort_writer.bytes());
        const ply::File parsed = read_ok(file.path);
        ASSERT_EQ(parsed.columns[0][0].offsets.size(), 2U);
        ASSERT_EQ(parsed.columns[0][0].offsets[1], 2U);
        ASSERT_EQ(parsed.columns[0][0].value(0), 7.0);
        ASSERT_EQ(parsed.columns[0][0].value(1), 8.0);
    }

    const std::string short_header = "ply\nformat binary_little_endian 1.0\nelement face 1\n"
                                     "property list short int vertex_indices\nend_header\n";
    BinaryWriter short_writer(false);
    short_writer.s16(3);
    short_writer.s32(4);
    short_writer.s32(5);
    short_writer.s32(6);
    {
        const TmpFile file(tmp_path("ply_binary_list_short.ply"), short_header + short_writer.bytes());
        const ply::File parsed = read_ok(file.path);
        ASSERT_EQ(parsed.columns[0][0].offsets.size(), 2U);
        ASSERT_EQ(parsed.columns[0][0].offsets[1], 3U);
        ASSERT_EQ(parsed.columns[0][0].value(2), 6.0);
    }

    const std::string signed_header = "ply\nformat binary_little_endian 1.0\nelement face 1\n"
                                      "property list char int vertex_indices\nend_header\n";
    BinaryWriter signed_writer(false);
    signed_writer.s8(-1);
    expect_failure(signed_header + signed_writer.bytes(), "ply_binary_list_negative.ply", "negative list count");
}

TEST(ply_reader, binary_list_count_is_bounded_by_the_bytes_left)
{
    // The count is read before any value exists, so a 4-byte count of doubles claims 32 GiB
    // from a file holding a handful of bytes; the bytes left must reject the row before
    // the column grows.
    const std::string header = "ply\nformat binary_little_endian 1.0\nelement face 1\n"
                               "property list uint double vertex_indices\nend_header\n";
    BinaryWriter writer(false);
    writer.u32(0xFFFFFFFEU);
    writer.f64(1.0);
    writer.f64(2.0);
    expect_failure(header + writer.bytes(), "ply_binary_list_huge_count.ply", "truncated in element face row 0");
}

TEST(ply_reader, binary_rows_straddle_buffer_boundaries)
{
    constexpr size_t kRows = 100000;
    const std::string header = "ply\nformat binary_little_endian 1.0\nelement vertex " + std::to_string(kRows) +
                               "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar label\n"
                               "end_header\n";

    // 13 bytes per row, which never divides the 256 KB read buffer, so rows cross it.
    BinaryWriter writer(false);
    for (size_t i = 0; i < kRows; i++)
    {
        writer.f32(static_cast<float>(i));
        writer.f32(static_cast<float>(-static_cast<double>(i)));
        writer.f32(static_cast<float>(i) * 0.5F);
        writer.u8(static_cast<uint8_t>(i & 0xFFU));
    }

    const TmpFile file(tmp_path("ply_binary_straddle.ply"), header + writer.bytes());
    const ply::File parsed = read_ok(file.path);
    ASSERT_EQ(parsed.columns[0].size(), 4U);
    for (size_t r = 0; r < kRows; r++)
    {
        ASSERT_EQ(parsed.columns[0][0].value(r), static_cast<double>(static_cast<float>(r)));
        ASSERT_EQ(parsed.columns[0][1].value(r), -static_cast<double>(r));
        ASSERT_EQ(parsed.columns[0][2].value(r), static_cast<double>(r) * 0.5);
        ASSERT_EQ(parsed.columns[0][3].value(r), static_cast<double>(r & 0xFFU));
    }
}

TEST(ply_reader, binary_truncation)
{
    const std::string header = "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
                               "property float x\nproperty float y\nproperty float z\nend_header\n";
    BinaryWriter writer(false);
    for (const float value : { 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F })
    {
        writer.f32(value);
    }
    const std::string full = writer.bytes();

    {
        const TmpFile file(tmp_path("ply_binary_truncated.ply"), header + full.substr(0, full.size() - 5));
        ply::File parsed;
        std::string error;
        ASSERT_FALSE(ply::read_file(file.path, parsed, error));
        ASSERT_TRUE(error.find("vertex") != std::string::npos);
    }

    {
        const TmpFile file(tmp_path("ply_binary_trailing.ply"), header + full + std::string(64, '\xAA'));
        const ply::File parsed = read_ok(file.path);
        ASSERT_EQ(parsed.columns[0][0].size(), 2U);
        ASSERT_EQ(parsed.columns[0][0].value(1), 4.0);
        ASSERT_EQ(parsed.columns[0][1].value(1), 5.0);
        ASSERT_EQ(parsed.columns[0][2].value(1), 6.0);
    }
}

TEST(ply_reader, ascii_values)
{
    const std::string header = "ply\nformat ascii 1.0\nelement vertex 2\n"
                               "property char a\nproperty uchar b\nproperty short c\nproperty ushort d\n"
                               "property int e\nproperty uint f\nproperty float g\nproperty double h\nend_header\n";
    const std::string plain = "-128 255 -32768 65535 -2147483648 4294967295 1e-3 0.5\n"
                              "127 0 32767 0 2147483647 0 -0 0.25\n";
    const std::string wrapped = "  -128\n255\t-32768 65535\n"
                                "-2147483648\r\n4294967295\t1e-3\n"
                                "0.5\n"
                                "127 0\n32767 0 2147483647\n0 -0\n0.25\n";

    const auto check = [](const ply::File &file)
    {
        ASSERT_EQ(file.columns[0].size(), 8U);
        ASSERT_EQ(file.columns[0][0].value(0), -128.0);
        ASSERT_EQ(file.columns[0][1].value(0), 255.0);
        ASSERT_EQ(file.columns[0][2].value(0), -32768.0);
        ASSERT_EQ(file.columns[0][3].value(0), 65535.0);
        ASSERT_EQ(file.columns[0][4].value(0), -2147483648.0);
        ASSERT_EQ(file.columns[0][5].value(0), 4294967295.0);
        ASSERT_EQ(file.columns[0][6].value(0), static_cast<double>(1e-3F));
        ASSERT_EQ(file.columns[0][7].value(0), 0.5);
        ASSERT_EQ(file.columns[0][0].value(1), 127.0);
        ASSERT_EQ(file.columns[0][4].value(1), 2147483647.0);
        ASSERT_EQ(file.columns[0][7].value(1), 0.25);
        // Release test builds use -ffast-math, which does not keep the sign of zero.
        ASSERT_EQ(file.columns[0][6].value(1), 0.0);
    };

    {
        const TmpFile file(tmp_path("ply_ascii_values.ply"), header + plain);
        check(read_ok(file.path));
    }
    {
        const TmpFile file(tmp_path("ply_ascii_values_wrapped.ply"), header + wrapped);
        check(read_ok(file.path));
    }
}

TEST(ply_reader, ascii_strict_numbers)
{
    expect_failure(ascii_single("int", "1.5\n"), "ply_ascii_int_fraction.ply");
    expect_failure(ascii_single("uchar", "-1\n"), "ply_ascii_uchar_negative.ply");
    expect_failure(ascii_single("uchar", "256\n"), "ply_ascii_uchar_overflow.ply");
    expect_failure(ascii_single("int", "abc\n"), "ply_ascii_int_text.ply");
    expect_failure(ascii_single("float", "1e40\n"), "ply_ascii_float_overflow.ply");
}

TEST(ply_reader, ascii_lists)
{
    const std::string header = "ply\nformat ascii 1.0\nelement face 4\n"
                               "property list uchar int vertex_indices\nend_header\n";
    const std::string body = "3 10 11 12\n0\n4 20 21 22 23\n1 30\n";

    {
        const TmpFile file(tmp_path("ply_ascii_lists.ply"), header + body);
        const ply::File parsed = read_ok(file.path);
        const ply::Column &indices = parsed.columns[0][0];
        ASSERT_EQ(indices.offsets.size(), 5U);
        ASSERT_EQ(indices.offsets[0], 0U);
        ASSERT_EQ(indices.offsets[1], 3U);
        ASSERT_EQ(indices.offsets[2], 3U);
        ASSERT_EQ(indices.offsets[3], 7U);
        ASSERT_EQ(indices.offsets[4], 8U);
        ASSERT_EQ(indices.size(), 8U);
        ASSERT_EQ(indices.value(0), 10.0);
        ASSERT_EQ(indices.value(2), 12.0);
        ASSERT_EQ(indices.value(3), 20.0);
        ASSERT_EQ(indices.value(6), 23.0);
        ASSERT_EQ(indices.value(7), 30.0);
    }

    expect_failure(
        "ply\nformat ascii 1.0\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n5 0 1 2\n",
        "ply_ascii_list_short.ply"
    );
}

TEST(ply_reader, ascii_list_count_is_bounded_by_the_bytes_left)
{
    const std::string contents = "ply\nformat ascii 1.0\nelement face 1\nproperty list uint double vertex_indices\n"
                                 "end_header\n4294967294 1 2\n";
    expect_failure(contents, "ply_ascii_list_huge_count.ply", "truncated in element face row 0");
}

TEST(ply_reader, ascii_body_may_end_without_a_newline)
{
    // One-character values with no newline after the last one are the smallest legal body.
    const std::string header = "ply\nformat ascii 1.0\nelement vertex 1\nproperty uchar x\nproperty uchar y\n"
                               "property uchar z\nend_header\n";
    const TmpFile file(tmp_path("ply_ascii_no_newline.ply"), header + "1 2 3");
    const ply::File out = read_ok(file.path);
    ASSERT_EQ(out.columns[0].size(), 3U);
    ASSERT_EQ(out.columns[0][2].value(0), 3.0);
}

TEST(ply_reader, ascii_tokens_straddle_buffer_boundaries)
{
    // Six-digit numbers fill all but one byte in seven, so the ends of the read buffer fall inside
    // tokens.
    constexpr size_t kRows = 40000;
    const std::string header = "ply\nformat ascii 1.0\nelement vertex " + std::to_string(kRows) +
                               "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
    std::string body;
    for (size_t r = 0; r < kRows; r++)
    {
        body += std::to_string(100000 + r) + ' ' + std::to_string(200000 + r) + ' ' + std::to_string(300000 + r) + '\n';
    }
    ASSERT_TRUE(body.size() > size_t{ 600 } * 1024);

    const TmpFile file(tmp_path("ply_ascii_straddle.ply"), header + body);
    const ply::File parsed = read_ok(file.path);
    ASSERT_EQ(parsed.columns[0].size(), 3U);
    for (size_t r = 0; r < kRows; r++)
    {
        ASSERT_EQ(parsed.columns[0][0].value(r), static_cast<double>(100000 + r));
        ASSERT_EQ(parsed.columns[0][1].value(r), static_cast<double>(200000 + r));
        ASSERT_EQ(parsed.columns[0][2].value(r), static_cast<double>(300000 + r));
    }
}
