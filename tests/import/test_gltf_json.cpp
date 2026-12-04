#include "tests/test.h"

#include "src/import/formats/gltf_json.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    importer::gltf::JsonValue parse_ok(std::string_view text)
    {
        importer::gltf::JsonValue value;
        std::string error;
        if (!value.parse(text, error))
        {
            ASSERT_FAIL("JSON did not parse: " + error);
        }
        return value;
    }

    double read_number(const importer::gltf::JsonValue &json, int token)
    {
        double value = 0.0;
        if (!json.number(token, value))
        {
            ASSERT_FAIL("token " + std::to_string(token) + " is not a number");
        }
        return value;
    }

    int64_t read_integer(const importer::gltf::JsonValue &json, int token)
    {
        int64_t value = 0;
        if (!json.integer(token, value))
        {
            ASSERT_FAIL("token " + std::to_string(token) + " is not an integer");
        }
        return value;
    }

    std::string read_string(const importer::gltf::JsonValue &json, int token)
    {
        std::string value;
        if (!json.string(token, value))
        {
            ASSERT_FAIL("token " + std::to_string(token) + " is not a string");
        }
        return value;
    }

    bool read_boolean(const importer::gltf::JsonValue &json, int token)
    {
        bool value = false;
        if (!json.boolean(token, value))
        {
            ASSERT_FAIL("token " + std::to_string(token) + " is not a boolean");
        }
        return value;
    }
} // namespace

TEST(gltf_json, nested_objects_and_arrays)
{
    const importer::gltf::JsonValue json = parse_ok(R"({"a":{"b":[1,{"c":2},[3,4]]},"d":5,"e":{}})");

    const int a = json.member(0, "a");
    ASSERT_TRUE(a >= 0);
    const int b = json.member(a, "b");
    ASSERT_TRUE(b >= 0);
    ASSERT_EQ(json.size(b), size_t{ 3 });
    ASSERT_EQ(read_number(json, json.element(b, 0)), 1.0);

    const int object = json.element(b, 1);
    ASSERT_TRUE(object >= 0);
    ASSERT_EQ(json.size(object), size_t{ 1 });
    ASSERT_EQ(read_number(json, json.member(object, "c")), 2.0);

    const int array = json.element(b, 2);
    ASSERT_TRUE(array >= 0);
    ASSERT_EQ(json.size(array), size_t{ 2 });
    ASSERT_EQ(read_number(json, json.element(array, 1)), 4.0);
    ASSERT_EQ(json.element(array, 2), -1);

    double value = 0.0;
    ASSERT_FALSE(json.number(json.element(array, 2), value));
    ASSERT_EQ(read_number(json, json.member(0, "d")), 5.0);
    ASSERT_EQ(json.size(json.member(0, "e")), size_t{ 0 });
    ASSERT_EQ(json.member(0, "missing"), -1);
}

TEST(gltf_json, duplicate_keys_take_the_last)
{
    const importer::gltf::JsonValue json =
        parse_ok(R"({"a":1,"b":2,"a":3,"nested":{"x":"first","x":"last"},"list":[{"y":1},{"y":2,"y":3}]})");

    ASSERT_EQ(read_number(json, json.member(0, "b")), 2.0);
    ASSERT_EQ(read_number(json, json.member(0, "a")), 3.0);
    ASSERT_TRUE(read_string(json, json.member(json.member(0, "nested"), "x")) == "last");
    const int list = json.member(0, "list");
    ASSERT_EQ(json.size(list), size_t{ 2 });
    ASSERT_EQ(read_number(json, json.member(json.element(list, 1), "y")), 3.0);
    ASSERT_EQ(json.member(0, "missing"), -1);
}

// Only object values a later same-named member replaces: not the last one, not scalars, and
// not equal keys in different objects.
TEST(gltf_json, shadowed_objects_are_the_replaced_object_values)
{
    const std::string text = R"({"o":{"k":1},"s":1,"o":{"k":2},"s":2,)"
                             R"("list":[{"o":{"a":1}},{"o":{"b":1}}],"n":{"o":{"x":0},"o":{"y":0}}})";
    const importer::gltf::JsonValue json = parse_ok(text);
    std::vector<std::string> shadowed;
    for (const int token : json.shadowed_objects())
    {
        const auto [first, last] = json.span(token);
        shadowed.push_back(text.substr(first, last - first));
    }
    std::sort(shadowed.begin(), shadowed.end());
    ASSERT_TRUE(shadowed == (std::vector<std::string>{ R"({"k":1})", R"({"x":0})" }));
}

TEST(gltf_json, escaped_keys_and_strings)
{
    const importer::gltf::JsonValue json =
        parse_ok(R"({"caf\u00e9":"Caf\u00e9","a\/b":"x\/y","quote":"say \"hi\"","tab":"a\tb"})");

    ASSERT_TRUE(json.member(0, "caf\xc3\xa9") >= 0);
    ASSERT_TRUE(read_string(json, json.member(0, "caf\xc3\xa9")) == std::string("Caf\xc3\xa9"));
    ASSERT_TRUE(json.member(0, "a/b") >= 0);
    ASSERT_TRUE(read_string(json, json.member(0, "a/b")) == std::string("x/y"));
    ASSERT_TRUE(read_string(json, json.member(0, "quote")) == std::string("say \"hi\""));
    ASSERT_TRUE(read_string(json, json.member(0, "tab")) == std::string("a\tb"));
    ASSERT_EQ(json.member(0, "caf\\u00e9"), -1);
}

TEST(gltf_json, numbers)
{
    const importer::gltf::JsonValue json =
        parse_ok(R"({"integer":42,"fraction":-1.5,"exponent":1.5e3,"negative":-0.25,"tiny":1e-3})");

    ASSERT_EQ(read_number(json, json.member(0, "integer")), 42.0);
    ASSERT_EQ(read_number(json, json.member(0, "fraction")), -1.5);
    ASSERT_EQ(read_number(json, json.member(0, "exponent")), 1500.0);
    ASSERT_EQ(read_number(json, json.member(0, "negative")), -0.25);
    ASSERT_NEAR(read_number(json, json.member(0, "tiny")), 0.001, 1e-12);

    const importer::gltf::JsonValue root = parse_ok(" -7 ");
    ASSERT_EQ(read_integer(root, 0), int64_t{ -7 });

    // A value that is not a finite number of the right kind fails the accessor.
    double value = 0.0;
    ASSERT_FALSE(json.number(json.member(0, "missing"), value));
    ASSERT_FALSE(json.number(json.element(json.member(0, "integer"), 0), value));
    const importer::gltf::JsonValue overflow = parse_ok(R"({"value":1e999})");
    ASSERT_FALSE(overflow.number(overflow.member(0, "value"), value));
}

TEST(gltf_json, integer_range)
{
    const importer::gltf::JsonValue json = parse_ok(R"({"max":9223372036854775807,"min":-9223372036854775808,)"
                                                    R"("above":9223372036854775808,"below":-9223372036854775809,)"
                                                    R"("fraction":2.5,"whole":3.0,"exponent":1e2,"huge":1e300})");

    ASSERT_EQ(read_integer(json, json.member(0, "max")), int64_t{ 9223372036854775807 });
    ASSERT_EQ(read_integer(json, json.member(0, "min")), int64_t{ -9223372036854775807 - 1 });
    ASSERT_EQ(read_integer(json, json.member(0, "whole")), int64_t{ 3 });
    ASSERT_EQ(read_integer(json, json.member(0, "exponent")), int64_t{ 100 });

    int64_t value = 0;
    ASSERT_FALSE(json.integer(json.member(0, "above"), value));
    ASSERT_FALSE(json.integer(json.member(0, "below"), value));
    ASSERT_FALSE(json.integer(json.member(0, "fraction"), value));
    ASSERT_FALSE(json.integer(json.member(0, "huge"), value));
}

TEST(gltf_json, booleans)
{
    const importer::gltf::JsonValue json = parse_ok(R"({"yes":true,"no":false,"number":1,"text":"true"})");

    ASSERT_TRUE(read_boolean(json, json.member(0, "yes")));
    ASSERT_FALSE(read_boolean(json, json.member(0, "no")));

    bool value = false;
    ASSERT_FALSE(json.boolean(json.member(0, "number"), value));
    ASSERT_FALSE(json.boolean(json.member(0, "text"), value));
    ASSERT_FALSE(json.boolean(json.member(0, "missing"), value));

    const importer::gltf::JsonValue root = parse_ok("true");
    ASSERT_TRUE(read_boolean(root, 0));
}

TEST(gltf_json, wrong_kind_access)
{
    const importer::gltf::JsonValue json =
        parse_ok(R"({"object":{"x":1},"array":[1],"number":7,"text":"s","boolean":true})");

    ASSERT_EQ(json.member(json.member(0, "array"), "x"), -1);
    ASSERT_EQ(json.element(json.member(0, "object"), 0), -1);
    ASSERT_EQ(json.size(json.member(0, "number")), size_t{ 0 });

    double number = 0.0;
    int64_t integer = 0;
    bool boolean = false;
    std::string string;
    ASSERT_FALSE(json.number(json.member(0, "text"), number));
    ASSERT_FALSE(json.number(json.member(0, "boolean"), number));
    ASSERT_FALSE(json.integer(json.member(0, "boolean"), integer));
    ASSERT_FALSE(json.boolean(json.member(0, "number"), boolean));
    ASSERT_FALSE(json.string(json.member(0, "number"), string));

    ASSERT_EQ(json.member(0, "missing"), -1);
    ASSERT_EQ(json.element(json.member(0, "array"), 1), -1);

    ASSERT_EQ(json.member(-1, "x"), -1);
    ASSERT_EQ(json.element(-1, 0), -1);
    ASSERT_EQ(json.size(-1), size_t{ 0 });
    ASSERT_FALSE(json.number(-1, number));
    ASSERT_FALSE(json.integer(-1, integer));
    ASSERT_FALSE(json.boolean(-1, boolean));
    ASSERT_FALSE(json.string(-1, string));
}

TEST(gltf_json, malformed_input_fails)
{
    const std::string_view cases[] = {
        "", "   ", "{", "[1,2", R"({"a" 1})", R"({"a":1} extra)", R"({"a":1}{})", R"("unterminated)",
    };
    for (const std::string_view text : cases)
    {
        importer::gltf::JsonValue json;
        std::string error;
        ASSERT_FALSE(json.parse(text, error));
        ASSERT_FALSE(error.empty());
    }
}

TEST(gltf_json, large_array_has_no_token_limit)
{
    std::string text = "[";
    for (int i = 0; i < 100000; ++i)
    {
        if (i != 0)
        {
            text += ',';
        }
        text += std::to_string(i);
    }
    text += ']';

    const importer::gltf::JsonValue json = parse_ok(text);
    ASSERT_EQ(json.size(0), size_t{ 100000 });
    ASSERT_EQ(read_integer(json, json.element(0, 0)), int64_t{ 0 });
    ASSERT_EQ(read_integer(json, json.element(0, 99999)), int64_t{ 99999 });
    ASSERT_EQ(json.element(0, 100000), -1);
}

// A file name outside the basic plane is written as a surrogate pair; it must come out as the
// one 4-byte UTF-8 sequence the file system stores.
TEST(gltf_json, string_escapes_decode_to_utf8)
{
    using importer::gltf::decode_json_string;
    ASSERT_TRUE(decode_json_string(R"(a\"b\\c\/d\n)") == "a\"b\\c/d\n");
    ASSERT_TRUE(decode_json_string(R"(café)") == "caf\xc3\xa9");
    ASSERT_TRUE(decode_json_string(R"(shape-😀.bin)") == "shape-\xf0\x9f\x98\x80.bin");
    ASSERT_TRUE(decode_json_string(R"(\ud83d)") == "\xef\xbf\xbd");
    ASSERT_TRUE(decode_json_string(R"(\ude00x)") == "\xef\xbf\xbdx");
    ASSERT_TRUE(decode_json_string(R"(\u12)") == R"(\u12)");
}
