#include "tests/loader_util.h"
#include "tests/test.h"

#include "src/import/formats/obj_reader.h"
#include "src/import/formats/obj_text.h"
#include "src/platform/thread_pool.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace obj = importer::obj;

namespace
{
    // One piece per pool slot, so `pieces` sets how the text is split.
    obj::Document parse_ok(const std::string &text, size_t pieces = 1)
    {
        platform::ThreadPool pool(pieces);
        obj::Document document;
        std::string error;
        if (!obj::parse_obj(text, &pool, document, error))
        {
            ASSERT_FAIL("parse_obj failed: " + error);
        }
        return document;
    }

    void expect_error(const std::string &text, const std::string &message)
    {
        obj::Document document;
        std::string error;
        ASSERT_FALSE(obj::parse_obj(text, nullptr, document, error));
        if (error.find(message) == std::string::npos)
        {
            ASSERT_FAIL("'" + text + "' failed with '" + error + "', expected '" + message + "'");
        }
    }

    template <typename... Parts> void append(std::string &out, const Parts &...parts)
    {
        (out += ... += parts);
    }

    std::vector<std::pair<uint64_t, std::string>> statements(const std::string &text)
    {
        std::vector<std::pair<uint64_t, std::string>> out;
        obj::Statements reader(text, 1, nullptr);
        std::string_view statement;
        uint64_t line = 0;
        while (reader.next(statement, line))
        {
            out.emplace_back(line, std::string(statement));
        }
        return out;
    }

    void assert_same(const obj::Document &a, const obj::Document &b)
    {
        ASSERT_TRUE(a.positions == b.positions);
        ASSERT_TRUE(a.colors == b.colors);
        ASSERT_TRUE(a.colored == b.colored);
        ASSERT_TRUE(a.texcoords == b.texcoords);
        ASSERT_TRUE(a.normals == b.normals);
        ASSERT_EQ(a.corners.size(), b.corners.size());
        for (size_t i = 0; i < a.corners.size(); i++)
        {
            ASSERT_EQ(a.corners[i].position, b.corners[i].position);
            ASSERT_EQ(a.corners[i].texcoord, b.corners[i].texcoord);
            ASSERT_EQ(a.corners[i].normal, b.corners[i].normal);
        }
        ASSERT_EQ(a.elements.size(), b.elements.size());
        for (size_t i = 0; i < a.elements.size(); i++)
        {
            ASSERT_EQ(a.elements[i].corners, b.elements[i].corners);
            ASSERT_EQ(a.elements[i].smoothing, b.elements[i].smoothing);
            ASSERT_TRUE(a.states[a.elements[i].state] == b.states[b.elements[i].state]);
        }
        ASSERT_TRUE(a.objects == b.objects);
        ASSERT_TRUE(a.group_names == b.group_names);
        ASSERT_TRUE(a.material_names == b.material_names);
        ASSERT_TRUE(a.libraries == b.libraries);
        ASSERT_EQ(a.skipped.size(), b.skipped.size());
        for (size_t i = 0; i < a.skipped.size(); i++)
        {
            ASSERT_TRUE(a.skipped[i].keyword == b.skipped[i].keyword);
            ASSERT_EQ(a.skipped[i].count, b.skipped[i].count);
        }
        ASSERT_EQ(a.smoothing, b.smoothing);
        ASSERT_EQ(a.weights, b.weights);
        ASSERT_EQ(a.depths, b.depths);
    }

    // A file of every statement kind, with relative indices that reach back across any piece
    // boundary, colors that start late, continuations, comments and all three line ends.
    std::string varied_file(size_t vertices)
    {
        std::string text = "mtllib a.mtl\n# header\n";
        const char *ends[] = { "\n", "\r\n", "\r" };
        for (size_t i = 0; i < vertices; i++)
        {
            const std::string end = ends[i % 3];
            const std::string n = std::to_string(i);
            append(text, "v ", n, ".5 -", n, " 0.", n);
            if (i > vertices / 2 && i % 5 == 0)
            {
                text += " 0.25 0.5 1";
            }
            append(text, end, "vt 0.", n, " 0.75", end, "vn 0 0 1", end);
            if (i % 97 == 0)
            {
                append(text, "o object ", std::to_string(i % 3), end, "g g", n, " shared", end);
            }
            if (i % 61 == 0)
            {
                append(text, "usemtl m", std::to_string(i % 4), end, "s ", std::to_string(i % 3), end);
            }
            if (i % 89 == 0)
            {
                append(text, "cstype bezier", end, "unknown ", n, end, "# comment \\", end);
            }
            if (i >= 3)
            {
                append(text, "f -1/-1/-1 -2/-2/-2 \\", end, " -3/-3/-3", end);
                append(text, "f ", std::to_string(i), " ", std::to_string(i - 1), " ", std::to_string(i - 2), end);
            }
            if (i >= 1000 && i % 113 == 0)
            {
                append(text, "l -1000/-1000 -1/-1", end, "p -999 -998", end);
            }
        }
        return text;
    }
} // namespace

TEST(obj_text, statements_join_continuations_and_skip_comments)
{
    const auto list = statements("v 1\\\n2 3\r\n"
                                 "# note \\\n"
                                 "f 1 2 3\r"
                                 "\t g a  b \n"
                                 "\n"
                                 "l 1 \\  \n"
                                 "2\n"
                                 "p 1\\");
    ASSERT_EQ(list.size(), size_t{ 5 });
    ASSERT_EQ(list[0].first, uint64_t{ 1 });
    ASSERT_TRUE(list[0].second == "v 1 2 3");
    // A comment ending in a backslash does not continue, so the face starts its own statement.
    ASSERT_EQ(list[1].first, uint64_t{ 4 });
    ASSERT_TRUE(list[1].second == "f 1 2 3");
    ASSERT_EQ(list[2].first, uint64_t{ 5 });
    ASSERT_TRUE(list[2].second == "g a  b");
    ASSERT_EQ(list[3].first, uint64_t{ 7 });
    ASSERT_TRUE(list[3].second == "l 1  2");
    ASSERT_EQ(list[4].first, uint64_t{ 9 });
    ASSERT_TRUE(list[4].second == "p 1");
}

TEST(obj_text, statement_boundary_skips_continued_lines)
{
    const std::string text = "a\\\nb\nc\r\n";
    ASSERT_EQ(obj::statement_boundary(text, 0, true), size_t{ 5 });
    ASSERT_EQ(obj::statement_boundary(text, 2, true), size_t{ 5 });
    ASSERT_EQ(obj::statement_boundary(text, 5, true), size_t{ 8 });
    ASSERT_EQ(obj::statement_boundary(text, 8, true), std::string_view::npos);
    // A CR at the end of a partial text may be the first half of a CR LF.
    ASSERT_EQ(obj::statement_boundary("x\r", 0, false), std::string_view::npos);
    ASSERT_EQ(obj::statement_boundary("x\r", 0, true), size_t{ 2 });
    // A search starting on the LF of a continued line's CR LF must not cut the statement there.
    ASSERT_EQ(obj::statement_boundary("f 1 2 3 \\\r\n 4\n", 10, true), size_t{ 14 });
}

// A backslash after an inline comment belongs to the comment, so the next line is a statement
// of its own rather than text the comment swallows.
TEST(obj_text, comment_backslash_continues_nothing)
{
    const auto list = statements("f 1 2 3 # note \\\nf 4 5 6\ng a#b\\\nc\n");
    ASSERT_EQ(list.size(), size_t{ 3 });
    ASSERT_TRUE(list[0].second == "f 1 2 3 # note \\");
    ASSERT_TRUE(list[1].second == "f 4 5 6");
    ASSERT_TRUE(list[2].second == "g a#b c");
}

// Names keep '#' as text, so a backslash after one still continues the name, while in a
// face it ends a comment. A cut between pieces never falls after a line ending in a
// backslash, so it cannot split either kind.
TEST(obj_reader, name_statements_continue_past_a_hash_token)
{
    const std::string text = "v 0 0 0\nusemtl #mat\\\n stone\nf 1 1 1 # note \\\nf 1 1 1\n";
    const obj::Document document = parse_ok(text);
    ASSERT_TRUE(document.material_names == std::vector<std::string>({ "#mat  stone" }));
    ASSERT_EQ(document.elements.size(), size_t{ 2 });
    ASSERT_EQ(obj::statement_boundary(text, 8, true), text.find("f 1 1 1 #"));
    ASSERT_EQ(obj::statement_boundary(text, text.find("f 1 1 1 #"), true), text.size());
}

TEST(obj_reader, vertex_forms)
{
    const obj::Document document = parse_ok("v 1 2 3\n"
                                            "v 4 5 6 0.5\n"
                                            "v 7 8 9 0.1 0.2 0.3\n"
                                            "vt 0.5\n"
                                            "vt 0.1 0.2 0.3\n"
                                            "vn 0 0 1\n"
                                            "p 1\n");
    ASSERT_TRUE(document.positions == obj::Array<double>({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }));
    ASSERT_TRUE(document.colored == obj::Array<uint8_t>({ 0, 0, 1 }));
    ASSERT_TRUE(document.colors == obj::Array<float>({ 1, 1, 1, 1, 1, 1, 0.1f, 0.2f, 0.3f }));
    ASSERT_TRUE(document.texcoords == obj::Array<float>({ 0.5f, 0.0f, 0.1f, 0.2f }));
    ASSERT_TRUE(document.normals == obj::Array<float>({ 0, 0, 1 }));
    ASSERT_TRUE(document.weights);
    ASSERT_TRUE(document.depths);
}

TEST(obj_reader, corners_resolve_relative_and_forward_indices)
{
    const obj::Document document = parse_ok("f 1 2 3\n"
                                            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
                                            "vt 0 0\nvt 1 1\nvn 0 0 1\n"
                                            "f -3/-2/-1 -2/-1/-1 4/2/1\n"
                                            "l 1/1 -1/-1\n");
    ASSERT_EQ(document.corners.size(), size_t{ 8 });
    ASSERT_EQ(document.corners[0].position, uint32_t{ 0 });
    ASSERT_EQ(document.corners[0].texcoord, obj::kAbsent);
    ASSERT_EQ(document.corners[3].position, uint32_t{ 1 });
    ASSERT_EQ(document.corners[3].texcoord, uint32_t{ 0 });
    ASSERT_EQ(document.corners[3].normal, uint32_t{ 0 });
    ASSERT_EQ(document.corners[4].position, uint32_t{ 2 });
    ASSERT_EQ(document.corners[5].position, uint32_t{ 3 });
    ASSERT_EQ(document.corners[5].texcoord, uint32_t{ 1 });
    ASSERT_EQ(document.corners[7].position, uint32_t{ 3 });
    ASSERT_EQ(document.corners[7].texcoord, uint32_t{ 1 });
    ASSERT_EQ(document.elements.size(), size_t{ 3 });
    ASSERT_EQ(document.states.size(), size_t{ 3 });
    ASSERT_TRUE(document.states[document.elements[1].state].normals);
    ASSERT_EQ(document.states[document.elements[2].state].kind, obj::Kind::Line);
}

TEST(obj_reader, rejects_malformed_statements)
{
    const std::vector<std::pair<std::string, std::string>> cases = {
        { "v 1 2\n", "OBJ line 1: v takes 3, 4 or 6 numbers, not 2" },
        { "v 1 2 3 4 5\n", "v takes 3, 4 or 6 numbers, not 5" },
        { "v 1 2 3 4 5 6 7 8\n", "v has more than 7 numbers" },
        { "\nv 1 2 x\n", "OBJ line 2: v value 'x' is not a number" },
        { "v 1 2 1e999\n", "v value '1e999' is out of range" },
        { "v 1 2 nan\n", "is not a number" },
        { "vn 1 2\n", "vn takes 3 numbers, not 2" },
        { "vt\n", "vt takes 1 to 3 numbers, not 0" },
        { "v 0 0 0\nf 1 1\n", "OBJ line 2: f needs at least 3 corners, not 2" },
        { "v 0 0 0\nl 1\n", "l needs at least 2 corners, not 1" },
        { "p\n", "p needs at least 1 corners, not 0" },
        { "f 1/1 1 1\n", "f corners name different kinds of vertex data, as in '1'" },
        { "f 1/ 2/ 3/\n", "corner '1/' is malformed" },
        { "f 1/1/1/1 1 1\n", "corner '1/1/1/1' is malformed" },
        { "f 1x 2 3\n", "corner '1x' is malformed" },
        { "f 0 1 2\n", "'0' is not a vertex index" },
        { "f 99999999999 1 2\n", "index '99999999999' is out of range" },
        { "l 1//1 2//1\n", "l corners take a vertex and a texture vertex only" },
        { "p 1/1\n", "p takes vertex numbers only" },
        { "s\n", "s takes one group number or 'off'" },
        { "s 1 2\n", "s takes one group number or 'off'" },
        { "s on\n", "s group 'on' is not a number" },
        { "mtllib\n", "mtllib names no material library" },
        { "\xFF\xFEv", "OBJ is UTF-16 text" },
        { "v 0 0 0\n", "no faces, lines or points" },
        { "v 0 0 0\nv 0 0 0\nf 1 2 3\n", "OBJ face 1 refers to a vertex the file does not have" },
        { "v 0 0 0\nf 1 1 1\nl 1 -2\n", "OBJ line 1 refers to a vertex the file does not have" },
        { "v 0 0 0\nf 1/1 1/1 1/1\n", "OBJ face 1 refers to a texture vertex the file does not have" },
        { "v 0 0 0\nf 1//1 1//1 1//1\n", "OBJ face 1 refers to a normal the file does not have" },
    };
    for (const auto &[text, message] : cases)
    {
        expect_error(text, message);
    }
}

TEST(obj_reader, names_and_comments)
{
    const obj::Document document = parse_ok("\xEF\xBB\xBFv 0 0 0 # trailing\n"
                                            "o a#b\n"
                                            "g x  y\n"
                                            "usemtl #m\n"
                                            "mtllib my lib.mtl\n"
                                            "f 1 1 1 # comment\n"
                                            "g\n"
                                            "usemtl\n"
                                            "s off # comment\n"
                                            "p 1\n");
    ASSERT_TRUE(document.objects == std::vector<std::string>({ "a#b" }));
    ASSERT_TRUE(document.group_names == std::vector<std::string>({ "x  y", "" }));
    ASSERT_TRUE(document.material_names == std::vector<std::string>({ "#m", "" }));
    ASSERT_TRUE(document.libraries == std::vector<std::string>({ "my lib.mtl" }));
    ASSERT_EQ(document.states.size(), size_t{ 2 });
    const obj::ElementState &first = document.states[document.elements[0].state];
    ASSERT_EQ(first.object, uint32_t{ 0 });
    ASSERT_EQ(first.groups, uint32_t{ 0 });
    ASSERT_EQ(first.material, uint32_t{ 0 });
    const obj::ElementState &second = document.states[document.elements[1].state];
    ASSERT_EQ(second.object, uint32_t{ 0 });
    ASSERT_EQ(second.groups, uint32_t{ 1 });
    ASSERT_EQ(second.material, uint32_t{ 1 });
}

TEST(obj_reader, smoothing_and_skipped_statements)
{
    const obj::Document document = parse_ok("v 0 0 0\n"
                                            "f 1 1 1\n"
                                            "s 4\nf 1 1 1\n"
                                            "cstype bezier\nfoo 1\nfoo 2\ncsh -x\n"
                                            "s off\nf 1 1 1\n");
    ASSERT_TRUE(document.smoothing);
    ASSERT_EQ(document.elements[0].smoothing, uint32_t{ 0 });
    ASSERT_EQ(document.elements[1].smoothing, uint32_t{ 4 });
    ASSERT_EQ(document.elements[2].smoothing, uint32_t{ 0 });
    ASSERT_EQ(document.skipped.size(), size_t{ 3 });
    ASSERT_TRUE(document.skipped[0].keyword == "cstype" && document.skipped[0].known);
    ASSERT_TRUE(document.skipped[1].keyword == "foo" && !document.skipped[1].known);
    ASSERT_EQ(document.skipped[1].count, uint64_t{ 2 });
    ASSERT_TRUE(document.skipped[2].keyword == "csh" && document.skipped[2].known);
    ASSERT_FALSE(parse_ok("v 0 0 0\np 1\n").smoothing);
}

namespace
{
    void assert_streams_as_parsed(const std::string &text, const char *name, size_t block, size_t threads)
    {
        TmpFile file(tmp_path(name), "\xEF\xBB\xBF" + text);
        platform::ThreadPool pool(threads);
        obj::ReadOptions options;
        options.pool = &pool;
        options.block_bytes = block;
        obj::Document streamed;
        std::string error;
        ASSERT_TRUE(obj::read_obj(file.path, options, streamed, error));
        assert_same(parse_ok(text, 1), streamed);
    }
} // namespace

// Pieces are at least 256 KiB, so the file must be over 2 MiB to split eight ways.
TEST(obj_reader, pieces_read_as_one)
{
    const std::string text = varied_file(60000);
    ASSERT_TRUE(text.size() > (size_t{ 2 } << 20U));
    const obj::Document serial = parse_ok(text, 1);
    ASSERT_TRUE(serial.colored.size() == serial.positions.size() / 3);
    ASSERT_EQ(serial.colored[0], uint8_t{ 0 });
    assert_same(serial, parse_ok(text, 8));
    assert_streams_as_parsed(text, "obj_reader_pieces.obj", 0, 8);
    assert_streams_as_parsed(text, "obj_reader_pieces.obj", size_t{ 1 } << 20U, 4);
}

// Tiny blocks end at every kind of place, a CR LF split between two among them.
TEST(obj_reader, tiny_blocks_read_as_one)
{
    const std::string text = varied_file(1500);
    for (const size_t block : { size_t{ 1 }, size_t{ 7 }, size_t{ 13 } })
    {
        assert_streams_as_parsed(text, "obj_reader_blocks.obj", block, 1);
    }
}

TEST(obj_reader, error_lines_count_across_pieces)
{
    const std::string text = varied_file(60000);
    uint64_t lines = 0;
    for (size_t i = 0; i < text.size(); i++)
    {
        const bool crlf = text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n';
        lines += (text[i] == '\n' || (text[i] == '\r' && !crlf)) ? 1U : 0U;
    }
    const std::string bad = text + "v 1 2\n";
    obj::Document document;
    std::string serial;
    std::string pieces;
    platform::ThreadPool pool(8);
    ASSERT_FALSE(obj::parse_obj(bad, nullptr, document, serial));
    ASSERT_FALSE(obj::parse_obj(bad, &pool, document, pieces));
    ASSERT_TRUE(serial == pieces);
    ASSERT_TRUE(serial == "OBJ line " + std::to_string(lines + 1) + ": v takes 3, 4 or 6 numbers, not 2");

    TmpFile file(tmp_path("obj_reader_error_line.obj"), bad);
    obj::ReadOptions options;
    options.block_bytes = 1000;
    std::string streamed;
    ASSERT_FALSE(obj::read_obj(file.path, options, document, streamed));
    ASSERT_TRUE(serial == streamed);
}
