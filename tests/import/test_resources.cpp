#include "tests/test.h"
#include "src/import/resources.h"
#include "src/platform/path.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ranges>
#include <string>
#include <system_error>
#include <vector>

namespace
{
    // Fixtures live under one directory per test so a leftover tree never reaches another case.
    struct TempDir
    {
        std::filesystem::path root;
        std::vector<std::filesystem::path> files;
        std::vector<std::filesystem::path> dirs;

        explicit TempDir(const std::string &test_name)
            : root(std::filesystem::temp_directory_path() / platform::utf8_path("rasterminal_resources_" + test_name))
        {
            std::error_code ec;
            std::filesystem::remove_all(root, ec);
            std::filesystem::create_directories(root, ec);
            ASSERT_TRUE(!ec);
        }
        ~TempDir()
        {
            std::error_code ec;
            for (const std::filesystem::path &file : files)
            {
                std::filesystem::remove(file, ec);
            }
            for (const auto &dir : std::views::reverse(dirs))
            {
                std::filesystem::remove(dir, ec);
            }
            std::filesystem::remove(root, ec);
        }
        TempDir(const TempDir &) = delete;
        TempDir &operator=(const TempDir &) = delete;
        TempDir(TempDir &&) = delete;
        TempDir &operator=(TempDir &&) = delete;

        void make_directories(const std::filesystem::path &parent)
        {
            std::vector<std::filesystem::path> chain;
            for (std::filesystem::path p = parent; p != root; p = p.parent_path())
            {
                chain.push_back(p);
            }
            std::error_code ec;
            std::filesystem::create_directories(parent, ec);
            ASSERT_TRUE(!ec);
            for (const auto &dir : std::views::reverse(chain))
            {
                dirs.push_back(dir);
            }
        }

        void write(const std::string &name, const void *data, size_t n)
        {
            const std::filesystem::path full = root / platform::utf8_path(name);
            make_directories(full.parent_path());
            files.push_back(full);
            std::ofstream out(full, std::ios::binary);
            out.write(static_cast<const char *>(data), static_cast<std::streamsize>(n));
            out.close();
            ASSERT_TRUE(!out.fail());
        }

        void write(const std::string &name, const std::string &text) { write(name, text.data(), text.size()); }

        void mkdir(const std::string &name) { make_directories(root / platform::utf8_path(name)); }

        [[nodiscard]] std::string path(const std::string &name) const
        {
            return platform::path_utf8(root / platform::utf8_path(name));
        }

        [[nodiscard]] bool exists(const std::string &name) const
        {
            std::error_code ec;
            const bool found = std::filesystem::exists(root / platform::utf8_path(name), ec);
            return !ec && found;
        }

        [[nodiscard]] static bool exists_at(const std::string &path)
        {
            std::error_code ec;
            const bool found = std::filesystem::is_regular_file(platform::utf8_path(path), ec);
            return !ec && found;
        }

        [[nodiscard]] size_t entry_count() const
        {
            std::error_code ec;
            size_t count = 0;
            for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec))
            {
                count++;
            }
            return count;
        }
    };
} // namespace

TEST(resources, diagnostics_cap_and_count)
{
    importer::Diagnostics diagnostics;
    ASSERT_TRUE(diagnostics.empty());

    for (size_t i = 0; i < 70; ++i)
    {
        diagnostics.note("message " + std::to_string(i));
    }

    ASSERT_FALSE(diagnostics.empty());
    ASSERT_EQ(diagnostics.messages().size(), importer::Diagnostics::MAX_MESSAGES);
    ASSERT_TRUE(diagnostics.messages().front() == "message 0");
    ASSERT_TRUE(diagnostics.messages().back() == "message 63");
    ASSERT_EQ(diagnostics.dropped(), size_t{ 6 });
}

TEST(resources, diagnostics_append_keeps_order_and_counts)
{
    importer::Diagnostics kept;
    for (size_t i = 0; i < 63; ++i)
    {
        kept.note("a" + std::to_string(i));
    }
    importer::Diagnostics appended;
    for (size_t i = 0; i < 3; ++i)
    {
        appended.note("b" + std::to_string(i));
    }

    kept.append(appended);

    ASSERT_EQ(kept.messages().size(), size_t{ 64 });
    ASSERT_TRUE(kept.messages().back() == "b0");
    ASSERT_EQ(kept.dropped(), size_t{ 2 });

    importer::Diagnostics full;
    for (size_t i = 0; i < 70; ++i)
    {
        full.note("x");
    }
    importer::Diagnostics one;
    one.note("y");
    full.append(one);
    ASSERT_EQ(full.dropped(), size_t{ 7 });
}

TEST(resources, read_file_reads_bytes_exactly)
{
    TempDir dir("read_file_reads_bytes_exactly");
    const uint8_t bytes[] = { 0x00, 0xFF, 0x0D, 0x0A, 0x1A };
    dir.write("bytes.bin", bytes, sizeof(bytes));
    dir.write("empty.bin", "", 0);

    std::vector<uint8_t> out;
    ASSERT_TRUE(importer::read_file(dir.path("bytes.bin"), out));
    ASSERT_TRUE(out == (std::vector<uint8_t>(bytes, bytes + sizeof(bytes))));

    ASSERT_TRUE(importer::read_file(dir.path("empty.bin"), out));
    ASSERT_TRUE(out.empty());

    out = { 1, 2, 3 };
    ASSERT_FALSE(importer::read_file(dir.path("missing.bin"), out));
    ASSERT_TRUE(out.empty());
}

TEST(resources, percent_decode_cases)
{
    ASSERT_TRUE(importer::percent_decode("a%20b") == "a b");
    ASSERT_TRUE(importer::percent_decode("%E7%BA%B9") == "\xe7\xba\xb9");
    ASSERT_TRUE(importer::percent_decode("%41%61") == "Aa");
    ASSERT_TRUE(importer::percent_decode("%4a") == "J");
    ASSERT_TRUE(importer::percent_decode("%4A") == "J");
    ASSERT_TRUE(importer::percent_decode("%%41") == "%A");
    ASSERT_TRUE(importer::percent_decode("a+b") == "a+b");

    const char *unchanged[] = { "%zz", "%4", "%", "100%" };
    for (const char *text : unchanged)
    {
        ASSERT_TRUE(importer::percent_decode(text) == text);
    }

    const std::string nul = importer::percent_decode("%00");
    ASSERT_EQ(nul.size(), size_t{ 1 });
    ASSERT_EQ(static_cast<uint8_t>(nul[0]), uint8_t{ 0 });
}

TEST(resources, data_uri_detection)
{
    ASSERT_TRUE(importer::is_data_uri("data:x"));
    ASSERT_TRUE(importer::is_data_uri("DATA:x"));
    ASSERT_TRUE(importer::is_data_uri("Data:"));

    ASSERT_FALSE(importer::is_data_uri("dat"));
    ASSERT_FALSE(importer::is_data_uri(""));
    ASSERT_FALSE(importer::is_data_uri("file:data:x"));
    ASSERT_FALSE(importer::is_data_uri(" data:x"));
}

TEST(resources, data_uri_base64)
{
    importer::DataUri uri;

    ASSERT_TRUE(importer::decode_data_uri("data:image/png;base64,AAEC", uri));
    ASSERT_TRUE(uri.mime_type == "image/png");
    ASSERT_TRUE(uri.bytes == (std::vector<uint8_t>{ 0x00, 0x01, 0x02 }));

    ASSERT_TRUE(importer::decode_data_uri("data:;base64,AA==", uri));
    ASSERT_TRUE(uri.bytes == (std::vector<uint8_t>{ 0x00 }));

    ASSERT_TRUE(importer::decode_data_uri("data:;base64,AAE=", uri));
    ASSERT_TRUE(uri.bytes == (std::vector<uint8_t>{ 0x00, 0x01 }));

    ASSERT_TRUE(importer::decode_data_uri("data:;base64,AA", uri));
    ASSERT_TRUE(uri.bytes == (std::vector<uint8_t>{ 0x00 }));

    ASSERT_TRUE(importer::decode_data_uri("data:;base64,AAE", uri));
    ASSERT_TRUE(uri.bytes == (std::vector<uint8_t>{ 0x00, 0x01 }));

    ASSERT_TRUE(importer::decode_data_uri("data:;base64,aGk=", uri));
    ASSERT_TRUE(uri.bytes == (std::vector<uint8_t>{ 0x68, 0x69 }));

    ASSERT_TRUE(importer::decode_data_uri("data:;base64,", uri));
    ASSERT_TRUE(uri.mime_type.empty());
    ASSERT_TRUE(uri.bytes.empty());

    ASSERT_TRUE(importer::decode_data_uri("data:;base64,AA%3D%3D", uri));
    ASSERT_TRUE(uri.bytes == (std::vector<uint8_t>{ 0x00 }));

    ASSERT_TRUE(importer::decode_data_uri("data:text/plain;charset=utf-8;BASE64,aGk=", uri));
    ASSERT_TRUE(uri.mime_type == "text/plain");
    ASSERT_TRUE(uri.bytes == (std::vector<uint8_t>{ 0x68, 0x69 }));
}

TEST(resources, data_uri_rejects_malformed)
{
    const char *malformed[] = { "data:image/png;base64", "data:;base64,AAAAA", "data:;base64,AA=",  "data:;base64,A===",
                                "data:;base64,AA==AA",   "data:;base64,AA AA", "data:;base64,AA-_", "file:x,y" };

    for (const char *text : malformed)
    {
        importer::DataUri out;
        out.mime_type = "junk";
        out.bytes = { 1, 2, 3 };
        ASSERT_FALSE(importer::decode_data_uri(text, out));
        ASSERT_TRUE(out.mime_type.empty());
        ASSERT_TRUE(out.bytes.empty());
    }

    importer::DataUri out;
    ASSERT_TRUE(importer::decode_data_uri("data:,a%20b", out));
    ASSERT_TRUE(out.mime_type.empty());
    ASSERT_TRUE(out.bytes == (std::vector<uint8_t>{ 0x61, 0x20, 0x62 }));

    ASSERT_TRUE(importer::decode_data_uri("data:text/plain,%41", out));
    ASSERT_TRUE(out.bytes == (std::vector<uint8_t>{ 0x41 }));

    ASSERT_TRUE(importer::decode_data_uri("data:base64,aGk=", out));
    ASSERT_TRUE(out.mime_type == "base64");
    ASSERT_TRUE(out.bytes == (std::vector<uint8_t>{ 0x61, 0x47, 0x6B, 0x3D }));
}

TEST(resources, directory_of_cases)
{
    ASSERT_TRUE(importer::directory_of("a/b/c.obj") == "a/b/");
    ASSERT_TRUE(importer::directory_of("a\\b.obj") == "a\\");
    ASSERT_TRUE(importer::directory_of("c.obj").empty());
    ASSERT_TRUE(importer::directory_of("/x.obj") == "/");
    ASSERT_TRUE(importer::directory_of("").empty());
}

TEST(resources, absolute_path_cases)
{
    const char *absolute[] = { "/x", "\\x", "C:/x", "c:\\x", R"(\\server\x)", "//server/x" };
    for (const char *path : absolute)
    {
        ASSERT_TRUE(importer::is_absolute_path(path));
    }

    const char *relative[] = { "x", "./x", "C:x", "C:", "", "1:/x" };
    for (const char *path : relative)
    {
        ASSERT_FALSE(importer::is_absolute_path(path));
    }
}

TEST(resources, resolve_relative_path_as_authored)
{
    TempDir dir("resolve_relative_path_as_authored");
    dir.write("tex/wood.png", "x");
    importer::Resources resources(dir.path("m.obj"));
    importer::Diagnostics diagnostics;

    const std::string expected = dir.path("tex/wood.png");
    ASSERT_TRUE(resources.resolve("tex/wood.png", diagnostics) == expected);
    ASSERT_TRUE(diagnostics.empty());
    ASSERT_TRUE(resources.resolve("tex\\wood.png", diagnostics) == expected);
    ASSERT_TRUE(diagnostics.empty());

    const std::string dotted = resources.resolve("./tex/wood.png", diagnostics);
    ASSERT_FALSE(dotted.empty());
    ASSERT_TRUE(dir.exists_at(dotted));
    ASSERT_TRUE(diagnostics.empty());
}

TEST(resources, resolve_absolute_path)
{
    TempDir dir("resolve_absolute_path");
    dir.write("abs/tex.png", "x");
    const std::string absolute = dir.path("abs/tex.png");

    importer::Resources resources(dir.path("elsewhere/m.obj"));
    importer::Diagnostics diagnostics;
    // resolve() writes '/' separators, so on Windows the spelling differs from the input.
    const std::string resolved = resources.resolve(absolute, diagnostics);
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::equivalent(platform::utf8_path(resolved), platform::utf8_path(absolute), ec));
    ASSERT_TRUE(diagnostics.empty());
}

TEST(resources, resolve_case_insensitive_components)
{
    TempDir dir("resolve_case_insensitive_components");
    dir.write("Tex/Wood.PNG", "x");
    importer::Resources resources(dir.path("m.obj"));
    importer::Diagnostics diagnostics;

    const std::string found = resources.resolve("tex/wood.png", diagnostics);
    ASSERT_FALSE(found.empty());
    // A case-insensitive filesystem already matches at step 1.
    if (!dir.exists("tex/wood.png"))
    {
        ASSERT_TRUE(found == dir.path("Tex/Wood.PNG"));
        ASSERT_EQ(diagnostics.messages().size(), size_t{ 1 });
        ASSERT_TRUE(diagnostics.messages().front().find("tex/wood.png") != std::string::npos);
        ASSERT_TRUE(diagnostics.messages().front().find("Tex/Wood.PNG") != std::string::npos);
    }
}

TEST(resources, resolve_basename_next_to_model)
{
    TempDir dir("resolve_basename_next_to_model");
    dir.write("wood.png", "x");
    importer::Resources resources(dir.path("m.obj"));
    const std::string expected = dir.path("wood.png");

    const char *authored[] = { R"(C:\Users\artist\maps\wood.png)", "/home/artist/maps/wood.png", "maps/wood.png" };
    for (const char *text : authored)
    {
        importer::Diagnostics diagnostics;
        ASSERT_TRUE(resources.resolve(text, diagnostics) == expected);
        ASSERT_EQ(diagnostics.messages().size(), size_t{ 1 });
        ASSERT_TRUE(diagnostics.messages().front().find(text) != std::string::npos);
    }
}

TEST(resources, resolve_basename_case_insensitive)
{
    TempDir dir("resolve_basename_case_insensitive");
    dir.write("wood.png", "x");
    importer::Resources resources(dir.path("m.obj"));
    importer::Diagnostics diagnostics;

    const std::string found = resources.resolve("D:\\maps\\WOOD.PNG", diagnostics);
    ASSERT_FALSE(found.empty());
    ASSERT_EQ(diagnostics.messages().size(), size_t{ 1 });
    if (!dir.exists("WOOD.PNG"))
    {
        ASSERT_TRUE(found == dir.path("wood.png"));
    }
}

TEST(resources, resolve_not_found)
{
    TempDir dir("resolve_not_found");
    dir.write("other.png", "x");
    importer::Resources resources(dir.path("m.obj"));
    importer::Diagnostics diagnostics;

    ASSERT_TRUE(resources.resolve("missing.png", diagnostics).empty());
    ASSERT_TRUE(resources.resolve("sub/missing.png", diagnostics).empty());
    ASSERT_TRUE(resources.resolve("", diagnostics).empty());
    ASSERT_TRUE(resources.resolve("tex/", diagnostics).empty());
    ASSERT_TRUE(diagnostics.empty());
}

TEST(resources, resolve_parent_components)
{
    TempDir dir("resolve_parent_components");
    dir.write("wood.png", "x");
    dir.mkdir("sub");
    importer::Resources resources(dir.path("sub/m.obj"));
    importer::Diagnostics diagnostics;

    const std::string parent = resources.resolve("../wood.png", diagnostics);
    ASSERT_TRUE(parent == resources.directory() + "../wood.png");
    ASSERT_TRUE(dir.exists_at(parent));
    ASSERT_TRUE(diagnostics.empty());

    // Steps 3 and 4 look only in the model's directory, so a case-different parent path is not found.
    const std::string upper = resources.resolve("../WOOD.png", diagnostics);
    if (!dir.exists("WOOD.png"))
    {
        ASSERT_TRUE(upper.empty());
    }
    ASSERT_TRUE(diagnostics.empty());
}

TEST(resources, resolve_utf8_names)
{
    TempDir dir("resolve_utf8_names");
    const std::string name = "\xe7\xba\xb9\xe7\x90\x86\xc3\xa9.png";
    dir.write(name, "x");
    importer::Resources resources(dir.path("m.obj"));
    importer::Diagnostics diagnostics;

    ASSERT_TRUE(resources.resolve(name, diagnostics) == dir.path(name));
    ASSERT_TRUE(diagnostics.empty());
}

// A directory spelled as authored wins over a sibling differing only in case, even when the
// folded listing would pick the sibling.
TEST(resources, resolve_prefers_the_authored_spelling_per_component)
{
    TempDir dir("resolve_prefers_the_authored_spelling");
    dir.write("Tex/wood.png", "wrong");
    dir.write("tex/Wood.PNG", "right");
    if (dir.entry_count() < 2)
    {
        SKIP("the file system folds case");
    }

    importer::Resources resources(dir.path("m.obj"));
    importer::Diagnostics diagnostics;
    ASSERT_TRUE(resources.resolve("tex/wood.png", diagnostics) == dir.path("tex/Wood.PNG"));
}

TEST(resources, resolve_collision_is_deterministic)
{
    TempDir dir("resolve_collision_is_deterministic");
    dir.write("a.PNG", "x");
    dir.write("A.png", "x");
    if (dir.entry_count() < 2)
    {
        SKIP("the file system folds case");
    }

    importer::Resources resources(dir.path("m.obj"));
    importer::Diagnostics diagnostics;
    // 'A' sorts before 'a', so the collision keeps A.png.
    ASSERT_TRUE(resources.resolve("X:\\a.png", diagnostics) == dir.path("A.png"));
    ASSERT_EQ(diagnostics.messages().size(), size_t{ 1 });
}

// Among spellings that differ only in case, the fallback takes a directory for an inner
// component and a file for the last, so a file Tex cannot hide directory tex and a directory
// MAP.PNG cannot hide file map.png, though each sorts first.
TEST(resources, resolve_fallback_takes_the_entry_kind_it_needs)
{
    TempDir dir("resolve_fallback_takes_the_entry_kind");
    // A file and a directory differing only in case cannot coexist where case folds.
    dir.write("case_probe", "x");
    if (dir.exists("CASE_PROBE"))
    {
        SKIP("the file system folds case");
    }
    dir.write("Tex", "file");
    dir.write("tex/wood.png", "x");
    dir.write("MAP.PNG/inner", "x");
    dir.write("map.png", "x");

    importer::Resources resources(dir.path("m.obj"));
    importer::Diagnostics diagnostics;
    ASSERT_TRUE(resources.resolve("TEX/wood.png", diagnostics) == dir.path("tex/wood.png"));
    ASSERT_TRUE(resources.resolve("X:\\Map.png", diagnostics) == dir.path("map.png"));
}
