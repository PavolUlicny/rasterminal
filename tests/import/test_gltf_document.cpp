#include "tests/test.h"
#include "src/import/formats/gltf_document.h"
#include "src/platform/path.h"
#include "tests/import/gltf_fixture.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#include "cgltf.h"

namespace
{
    using gltf_test::put_u32_le;
    using gltf_test::text_bytes;

    constexpr uint32_t chunk_json = 0x4E4F534Au; // "JSON"
    constexpr uint32_t chunk_bin = 0x004E4942u;  // "BIN" followed by a zero byte

    // One GLB chunk. `declared` overrides the chunk length written to the header (0 keeps
    // data.size()), which is how a chunk can overrun the container length.
    struct GlbChunk
    {
        uint32_t type = 0;
        std::vector<uint8_t> data;
        uint32_t declared = 0;
    };

    // A GLB with explicit little-endian fields. `length` 0 writes the size the chunks add up
    // to; any other value lands in the header as written, even when the file disagrees.
    std::vector<uint8_t> make_glb(uint32_t version, uint32_t length, const std::vector<GlbChunk> &chunks)
    {
        uint32_t total = 12;
        for (const GlbChunk &chunk : chunks)
        {
            total += 8 + (chunk.declared != 0 ? chunk.declared : static_cast<uint32_t>(chunk.data.size()));
        }
        if (length == 0)
        {
            length = total;
        }
        std::vector<uint8_t> out;
        put_u32_le(out, 0x46546C67u);
        put_u32_le(out, version);
        put_u32_le(out, length);
        for (const GlbChunk &chunk : chunks)
        {
            put_u32_le(out, chunk.declared != 0 ? chunk.declared : static_cast<uint32_t>(chunk.data.size()));
            put_u32_le(out, chunk.type);
            out.insert(out.end(), chunk.data.begin(), chunk.data.end());
        }
        return out;
    }

    // One directory per test, removed on exit, so fixture files never leak between cases.
    class TempDir
    {
      public:
        explicit TempDir(const std::string &test)
            : root_(platform::path_utf8(std::filesystem::temp_directory_path() / ("rasterminal_gltf_document_" + test)))
        {
            std::error_code ec;
            std::filesystem::remove_all(root_, ec);
            std::filesystem::create_directories(root_, ec);
            ASSERT_TRUE(!ec);
        }
        ~TempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(root_, ec);
        }
        TempDir(const TempDir &) = delete;
        TempDir &operator=(const TempDir &) = delete;
        TempDir(TempDir &&) = delete;
        TempDir &operator=(TempDir &&) = delete;

        void write(const std::string &name, const void *data, size_t size)
        {
            const std::filesystem::path full = platform::utf8_path(root_) / platform::utf8_path(name);
            std::error_code ec;
            std::filesystem::create_directories(full.parent_path(), ec);
            std::ofstream out(full, std::ios::binary);
            out.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
            out.close();
            ASSERT_TRUE(!out.fail());
        }
        void write(const std::string &name, const std::vector<uint8_t> &bytes)
        {
            write(name, bytes.data(), bytes.size());
        }
        void write(const std::string &name, const std::string &text) { write(name, text.data(), text.size()); }

        [[nodiscard]] std::string path(const std::string &name) const
        {
            return platform::path_utf8(platform::utf8_path(root_) / platform::utf8_path(name));
        }

      private:
        std::string root_;
    };

    importer::ImportContext make_context(const std::string &path)
    {
        importer::ImportContext ctx;
        ctx.path = path;
        ctx.resources = importer::Resources(path);
        return ctx;
    }
} // namespace

TEST(gltf_document, glb_with_bin_chunk)
{
    TempDir dir("glb_with_bin_chunk");
    const std::string json = R"({"asset":{"version":"2.0"},"buffers":[{"byteLength":8}]})";
    const std::vector<uint8_t> bin = { 1, 2, 3, 4, 5, 6, 7, 8 };
    dir.write("model.glb", make_glb(2, 0, { { chunk_json, text_bytes(json) }, { chunk_bin, bin } }));

    importer::ImportContext ctx = make_context(dir.path("model.glb"));
    importer::gltf::Document document;
    ASSERT_TRUE(document.load(ctx));
    ASSERT_TRUE(ctx.error.empty());

    const cgltf_data *data = document.data();
    ASSERT_TRUE(data != nullptr);
    ASSERT_EQ(data->buffers_count, 1u);
    const cgltf_buffer &buffer = data->buffers[0];
    ASSERT_EQ(buffer.size, 8u);
    ASSERT_TRUE(buffer.data != nullptr);
    ASSERT_EQ(buffer.data_free_method, cgltf_data_free_method_none);
    ASSERT_EQ(std::memcmp(buffer.data, bin.data(), bin.size()), 0);
}

TEST(gltf_document, glb_header_errors)
{
    TempDir dir("glb_header_errors");
    const std::string json = R"({"asset":{"version":"2.0"},"buffers":[{"byteLength":4}]})";
    const std::string too_big = R"({"buffers":[{"byteLength":5}]})";
    const std::vector<uint8_t> bin = { 9, 8, 7, 6 };
    const std::vector<uint8_t> json_head = text_bytes(json.substr(0, 10));
    const std::vector<uint8_t> whole = make_glb(2, 0, { { chunk_json, text_bytes(json) }, { chunk_bin, bin } });
    const auto fits = static_cast<uint32_t>(whole.size());

    struct Case
    {
        const char *name;
        std::vector<uint8_t> file;
    };
    const std::vector<Case> cases = {
        { "wrong_version.glb", make_glb(1, 0, { { chunk_json, text_bytes(json) }, { chunk_bin, bin } }) },
        { "length_past_file.glb", make_glb(2, fits + 100u, { { chunk_json, text_bytes(json) }, { chunk_bin, bin } }) },
        { "first_chunk_bin.glb", make_glb(2, 0, { { chunk_bin, bin }, { chunk_json, text_bytes(json) } }) },
        { "chunk_past_length.glb", make_glb(2, 12u + 8u + 10u, { { chunk_json, json_head, 50u } }) },
        { "two_bin_chunks.glb",
          make_glb(2, 0, { { chunk_json, text_bytes(json) }, { chunk_bin, bin }, { chunk_bin, bin } }) },
        { "two_json_chunks.glb",
          make_glb(2, 0, { { chunk_json, text_bytes(json) }, { chunk_json, text_bytes(json) }, { chunk_bin, bin } }) },
        { "buffer_larger_than_bin.glb", make_glb(2, 0, { { chunk_json, text_bytes(too_big) }, { chunk_bin, bin } }) },
    };

    for (const Case &entry : cases)
    {
        dir.write(entry.name, entry.file);
        importer::ImportContext ctx = make_context(dir.path(entry.name));
        importer::gltf::Document document;
        if (document.load(ctx))
        {
            ASSERT_FAIL(std::string("this GLB should have failed: ") + entry.name);
        }
        ASSERT_TRUE(!ctx.error.empty());
    }
}

// A 2.x file loads unless it says a 2.0 reader is not enough.
TEST(gltf_document, asset_versions)
{
    TempDir dir("asset_versions");
    const struct
    {
        const char *asset;
        const char *error; // empty: loads
    } cases[] = {
        { R"({"version":"2.0"})", "" },
        { R"({"version":"2.1"})", "" },
        { R"({"version":"2.1","minVersion":"2.0"})", "" },
        { R"({"version":"2.1","minVersion":"2.1"})", "glTF minVersion 2.1 is not supported" },
        { R"({"version":"3.0"})", "glTF version 3.0 is not supported" },
        { R"({"version":"2.x"})", "glTF version 2.x is not supported" },
        // glTF lists leading zeros as invalid, though they would parse as 2.0 and 2.1.
        { R"({"version":"2.00"})", "glTF version 2.00 is not supported" },
        { R"({"version":"02.1"})", "glTF version 02.1 is not supported" },
        { R"({"version":"2.10"})", "" },
    };
    for (const auto &entry : cases)
    {
        dir.write("model.gltf", text_bytes(std::string(R"({"asset":)") + entry.asset + "}"));
        importer::ImportContext ctx = make_context(dir.path("model.gltf"));
        importer::gltf::Document document;
        ASSERT_EQ(document.load(ctx), entry.error[0] == '\0');
        ASSERT_TRUE(ctx.error == entry.error);
    }
}

TEST(gltf_document, glb_unknown_chunks_are_skipped)
{
    TempDir dir("glb_unknown_chunks_are_skipped");
    const std::string json = R"({"buffers":[{"byteLength":4}]})";
    const std::vector<uint8_t> bin = { 4, 3, 2, 1 };
    const std::vector<uint8_t> mystery = { 0xDE, 0xAD, 0xBE, 0xEF };
    dir.write(
        "model.glb", make_glb(2, 0, { { chunk_json, text_bytes(json) }, { 0x12345678u, mystery }, { chunk_bin, bin } })
    );

    importer::ImportContext ctx = make_context(dir.path("model.glb"));
    importer::gltf::Document document;
    ASSERT_TRUE(document.load(ctx));
    ASSERT_TRUE(ctx.diagnostics.empty());

    const cgltf_data *data = document.data();
    ASSERT_TRUE(data != nullptr);
    ASSERT_EQ(data->buffers_count, 1u);
    const cgltf_buffer &buffer = data->buffers[0];
    ASSERT_TRUE(buffer.data != nullptr);
    ASSERT_EQ(std::memcmp(buffer.data, bin.data(), bin.size()), 0);
}

TEST(gltf_document, json_gltf_with_external_buffer)
{
    TempDir dir("json_gltf_with_external_buffer");
    const std::string json = R"({"buffers":[{"byteLength":4,"uri":"data.bin"}]})";
    const std::vector<uint8_t> bin = { 10, 20, 30, 40 };
    dir.write("model.gltf", json);
    dir.write("data.bin", bin);

    importer::ImportContext ctx = make_context(dir.path("model.gltf"));
    importer::gltf::Document document;
    ASSERT_TRUE(document.load(ctx));
    ASSERT_TRUE(ctx.diagnostics.empty());

    const cgltf_data *data = document.data();
    ASSERT_EQ(data->buffers_count, 1u);
    const cgltf_buffer &buffer = data->buffers[0];
    ASSERT_EQ(buffer.size, 4u);
    ASSERT_EQ(buffer.data_free_method, cgltf_data_free_method_none);
    ASSERT_EQ(std::memcmp(buffer.data, bin.data(), bin.size()), 0);
}

TEST(gltf_document, external_buffer_uses_path_fallbacks)
{
    TempDir dir("external_buffer_uses_path_fallbacks");

    // Only the file name of an absolute Windows path can exist next to the model, so the
    // fallback fires and leaves its note behind.
    const std::vector<uint8_t> beside = { 1, 2, 3, 4 };
    dir.write("data.bin", beside);
    const std::string windows_json = R"({"buffers":[{"byteLength":4,"uri":"C:\\models\\data.bin"}]})";
    dir.write("windows.gltf", windows_json);
    importer::ImportContext windows_ctx = make_context(dir.path("windows.gltf"));
    importer::gltf::Document windows;
    ASSERT_TRUE(windows.load(windows_ctx));
    ASSERT_EQ(std::memcmp(windows.data()->buffers[0].data, beside.data(), beside.size()), 0);
    ASSERT_EQ(windows_ctx.diagnostics.messages().size(), 1u);
    ASSERT_TRUE(windows_ctx.diagnostics.messages()[0].find("not found as written") != std::string::npos);

    // A percent-encoded name matches directly after decoding, without any fallback note.
    const std::vector<uint8_t> spaced = { 5, 6, 7, 8 };
    dir.write("my data.bin", spaced);
    const std::string encoded_json = R"({"buffers":[{"byteLength":4,"uri":"my%20data.bin"}]})";
    dir.write("encoded.gltf", encoded_json);
    importer::ImportContext encoded_ctx = make_context(dir.path("encoded.gltf"));
    importer::gltf::Document encoded;
    ASSERT_TRUE(encoded.load(encoded_ctx));
    ASSERT_EQ(std::memcmp(encoded.data()->buffers[0].data, spaced.data(), spaced.size()), 0);
    ASSERT_TRUE(encoded_ctx.diagnostics.empty());

    // JSON may escape '/' as "\/"; the URI is unescaped before it names a file.
    const std::vector<uint8_t> nested = { 9, 10, 11, 12 };
    dir.write("sub/data.bin", nested);
    const std::string escaped_json = R"({"buffers":[{"byteLength":4,"uri":"sub\/data.bin"}]})";
    dir.write("escaped.gltf", escaped_json);
    importer::ImportContext escaped_ctx = make_context(dir.path("escaped.gltf"));
    importer::gltf::Document escaped;
    ASSERT_TRUE(escaped.load(escaped_ctx));
    ASSERT_EQ(std::memcmp(escaped.data()->buffers[0].data, nested.data(), nested.size()), 0);
    ASSERT_TRUE(escaped_ctx.diagnostics.empty());
}

TEST(gltf_document, data_uri_buffer)
{
    TempDir dir("data_uri_buffer");

    const std::string decodes_json =
        R"({"buffers":[{"byteLength":4,"uri":"data:application/octet-stream;base64,AQIDBA=="}]})";
    dir.write("decodes.gltf", decodes_json);
    importer::ImportContext decodes_ctx = make_context(dir.path("decodes.gltf"));
    importer::gltf::Document decoded;
    ASSERT_TRUE(decoded.load(decodes_ctx));
    const cgltf_buffer &buffer = decoded.data()->buffers[0];
    const uint8_t expected[] = { 1, 2, 3, 4 };
    ASSERT_EQ(buffer.size, 4u);
    ASSERT_EQ(std::memcmp(buffer.data, expected, sizeof(expected)), 0);

    const std::string short_json =
        R"({"buffers":[{"byteLength":5,"uri":"data:application/octet-stream;base64,AQIDBA=="}]})";
    dir.write("short.gltf", short_json);
    importer::ImportContext short_ctx = make_context(dir.path("short.gltf"));
    importer::gltf::Document short_buffer;
    ASSERT_FALSE(short_buffer.load(short_ctx));
    ASSERT_TRUE(!short_ctx.error.empty());
}

TEST(gltf_document, missing_buffer_fails)
{
    TempDir dir("missing_buffer_fails");
    const std::string json = R"({"buffers":[{"byteLength":4,"uri":"missing.bin"}]})";
    dir.write("model.gltf", json);

    importer::ImportContext ctx = make_context(dir.path("model.gltf"));
    importer::gltf::Document document;
    ASSERT_FALSE(document.load(ctx));
    ASSERT_TRUE(ctx.error == "buffer 0 'missing.bin' not found");
}

// The original text is searched for exact transforms, and an object of three or four members is as
// long as a translation or a rotation.
TEST(gltf_document, transform_of_the_wrong_type_fails)
{
    TempDir dir("transform_of_the_wrong_type_fails");
    for (const char *node : { R"("translation":{"a":1,"b":2,"c":3})", R"("scale":{"a":1,"b":2,"c":3})",
                              R"("rotation":{"a":0,"b":0,"c":0,"d":1})", R"("translation":3)", R"("rotation":"0001")" })
    {
        dir.write("model.gltf", std::string(R"({"asset":{"version":"2.0"},"nodes":[{)") + node + "}]}");
        importer::ImportContext ctx = make_context(dir.path("model.gltf"));
        importer::gltf::Document document;
        ASSERT_FALSE(document.load(ctx));
        ASSERT_TRUE(ctx.error == "the glTF JSON did not parse: the JSON is not a glTF document");
    }
}
