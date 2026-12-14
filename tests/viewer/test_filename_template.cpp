#include "tests/test.h"
#include "src/viewer/filename_template.h"

#include <ctime>
#include <set>
#include <string>

namespace
{
    std::string expand(const std::string &text, const viewer::TemplateFields &fields)
    {
        const auto parsed = viewer::FilenameTemplate::parse(text);
        if (!parsed)
        {
            ASSERT_FAIL(text + ": " + parsed.error());
        }
        return parsed->expand(fields);
    }

    void expect_text(const std::string &actual, const std::string &expected)
    {
        if (actual != expected)
        {
            ASSERT_FAIL("got '" + actual + "', expected '" + expected + "'");
        }
    }

    const viewer::TemplateFields FIELDS{ .model = "Fox", .n = 3, .frame = 42, .date = "20261214" };
} // namespace

TEST(filename_template, expands_every_field)
{
    expect_text(expand("{model}_{n}.png", FIELDS), "Fox_3.png");
    expect_text(expand("out/{model}-{date}-{frame}.png", FIELDS), "out/Fox-20261214-42.png");
    expect_text(expand("{frame:4}.png", FIELDS), "0042.png");
    // A width narrower than the number does not cut it.
    expect_text(expand("{frame:1}.png", FIELDS), "42.png");
    expect_text(expand("{{model}}_{{{n}}}.png", FIELDS), "{model}_{3}.png");
    expect_text(expand("plain.png", FIELDS), "plain.png");
    expect_text(expand("-", FIELDS), "-");
}

TEST(filename_template, reports_what_it_uses)
{
    const auto plain = viewer::FilenameTemplate::parse("a_{n}.png");
    ASSERT_TRUE(plain.has_value());
    ASSERT_TRUE(plain->has_counter());
    ASSERT_FALSE(plain->has_frame());
    const auto sequence = viewer::FilenameTemplate::parse("a_{frame:3}.png");
    ASSERT_TRUE(sequence.has_value());
    ASSERT_TRUE(sequence->has_frame());
    ASSERT_FALSE(sequence->has_counter());
}

// Errors name the problem, so a typo in a script fails before anything renders.
TEST(filename_template, rejects_malformed_names)
{
    for (const char *text : { "{frames}.png", "{frame:0}.png", "{frame:10}.png", "{frame:x}.png", "a{.png", "a}.png",
                              "{}.png", "{Model}.png" })
    {
        if (viewer::FilenameTemplate::parse(text).has_value())
        {
            ASSERT_FAIL(std::string(text) + " parsed");
        }
    }
    const auto unknown = viewer::FilenameTemplate::parse("{size}.png");
    ASSERT_FALSE(unknown.has_value());
    if (unknown.error().find("{size}") == std::string::npos)
    {
        ASSERT_FAIL("the error does not name the field: " + unknown.error());
    }
}

// {n} takes the smallest number whose names are all free, across every frame of a sequence.
TEST(filename_template, first_unused_skips_taken_names)
{
    const std::set<std::string> taken = { "Fox_1.png", "Fox_2.png", "Fox_4.png", "s_1_0001.png", "s_2_0000.png" };
    const auto exists = [&taken](const std::string &name) { return taken.contains(name); };
    const auto shot = viewer::FilenameTemplate::parse("{model}_{n}.png");
    ASSERT_TRUE(shot.has_value());
    ASSERT_EQ(shot->first_unused(FIELDS, 1, exists), 3U);
    const auto sequence = viewer::FilenameTemplate::parse("s_{n}_{frame:4}.png");
    ASSERT_TRUE(sequence.has_value());
    ASSERT_EQ(sequence->first_unused(FIELDS, 2, exists), 3U);
    ASSERT_EQ(sequence->first_unused(FIELDS, 1, exists), 1U);
    // Without {n} the names never change, so the search stops at once.
    const auto fixed = viewer::FilenameTemplate::parse("Fox_1.png");
    ASSERT_TRUE(fixed.has_value());
    ASSERT_EQ(fixed->first_unused(FIELDS, 1, exists), 1U);
}

// A name the file system cannot check counts as free, so {n} stops at 1 and the write reports
// the error instead of the search running forever.
TEST(filename_template, an_unchecked_name_is_free)
{
    const std::string too_long = std::string(300, 'x') + "/{n}.png";
    const auto name = viewer::FilenameTemplate::parse(too_long);
    ASSERT_TRUE(name.has_value());
    ASSERT_FALSE(viewer::name_taken(std::string(300, 'x') + "/1.png"));
    ASSERT_EQ(name->first_unused(FIELDS, 1, viewer::name_taken), 1U);
    ASSERT_TRUE(viewer::name_taken("."));
}

TEST(filename_template, date_and_model)
{
    std::tm noon{};
    noon.tm_year = 2026 - 1900;
    noon.tm_mon = 11;
    noon.tm_mday = 14;
    noon.tm_hour = 12;
    noon.tm_isdst = -1;
    expect_text(viewer::template_date(std::mktime(&noon)), "20261214");
    expect_text(viewer::model_name("models/Fox.glb"), "Fox");
    expect_text(viewer::model_name("scene.tar.gz"), "scene.tar");
}
