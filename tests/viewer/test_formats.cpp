#include "tests/test.h"
#include "src/viewer/formats.h"

#include <cstddef>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    // ASSERT_EQ prints through std::to_string, which takes no strings.
    void expect_text(const std::string &actual, const std::string &expected)
    {
        if (actual != expected)
        {
            ASSERT_FAIL("got:\n" + actual + "\nexpected:\n" + expected);
        }
    }

    std::vector<std::string> lines_of(const std::string &text)
    {
        std::vector<std::string> lines;
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line))
        {
            lines.push_back(line);
        }
        return lines;
    }

    // The words of the row whose name is `name`, continuation lines included.
    std::vector<std::string> row_words(const std::vector<std::string> &lines, const std::string &name)
    {
        std::vector<std::string> words;
        bool in_row = false;
        for (const std::string &line : lines)
        {
            const bool continuation = line.starts_with("    ") && in_row;
            if (line.starts_with("  " + name + "  "))
            {
                in_row = true;
                std::istringstream rest(line.substr(2 + name.size()));
                for (std::string word; rest >> word;)
                {
                    words.push_back(word);
                }
            }
            else if (continuation)
            {
                std::istringstream rest(line);
                for (std::string word; rest >> word;)
                {
                    words.push_back(word);
                }
            }
            else
            {
                in_row = false;
            }
        }
        return words;
    }
} // namespace

TEST(viewer_formats, lists_gltf_and_assimp)
{
    const std::vector<std::string> lines = lines_of(viewer::formats_text());
    expect_text(lines.front(), std::string("Models:"));
    ASSERT_TRUE(row_words(lines, "glTF") == (std::vector<std::string>{ ".glb", ".gltf" }));
    const std::vector<std::string> assimp = row_words(lines, "Assimp");
    const std::set<std::string> assimp_set(assimp.begin(), assimp.end());
    // Assimp reads these; the native handlers claim the last two.
    ASSERT_TRUE(assimp_set.contains(".dae"));
    ASSERT_TRUE(assimp_set.contains(".3ds"));
    ASSERT_FALSE(assimp_set.contains(".gltf"));
    ASSERT_FALSE(assimp_set.contains(".obj"));
}

TEST(viewer_formats, lists_each_extension_once)
{
    const std::string text = viewer::formats_text();
    std::istringstream in(text);
    std::set<std::string> seen;
    size_t extensions = 0;
    for (std::string word; in >> word;)
    {
        if (!word.starts_with('.'))
        {
            continue;
        }
        ++extensions;
        if (!seen.insert(word).second)
        {
            ASSERT_FAIL(word + " is listed twice");
        }
    }
    ASSERT_TRUE(extensions > 20);
}

TEST(viewer_formats, fits_80_columns_and_lists_environment_images)
{
    const std::vector<std::string> lines = lines_of(viewer::formats_text());
    bool environment = false;
    for (const std::string &line : lines)
    {
        ASSERT_TRUE(line.size() <= 80);
        environment = environment || line == "Environment images:";
    }
    ASSERT_TRUE(environment);
    ASSERT_TRUE(row_words(lines, "Radiance HDR") == (std::vector<std::string>{ ".hdr" }));
    ASSERT_TRUE(row_words(lines, "OpenEXR") == (std::vector<std::string>{ ".exr" }));
    ASSERT_TRUE(row_words(lines, "PNG") == (std::vector<std::string>{ ".png" }));
    // The environment loader decodes through the texture decoder, so its GPU containers are listed too.
    ASSERT_TRUE(row_words(lines, "KTX2") == (std::vector<std::string>{ ".ktx2" }));
}
