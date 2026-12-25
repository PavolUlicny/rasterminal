#include "tests/test.h"
#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_document.h"
#include "src/platform/path.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include "cgltf.h"

namespace
{
    // -ffast-math in Release turns the normalizing division into a reciprocal multiply, which
    // can land one ulp (about 6e-8 near 1) from the divided constant.
    constexpr float normalized_tolerance = 1e-6f;

    void put_u32_le(std::vector<uint8_t> &out, uint32_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFu));
    }

    void put_u16_le(std::vector<uint8_t> &out, uint16_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFu));
    }

    void put_u8(std::vector<uint8_t> &out, uint8_t v)
    {
        out.push_back(v);
    }

    // Floats go through an integer, never memcpy'd as host bytes, so the fixture holds on
    // big-endian hosts too.
    void put_f32_le(std::vector<uint8_t> &out, float v)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        put_u32_le(out, bits);
    }

    void put_s16_le(std::vector<uint8_t> &out, int16_t v)
    {
        put_u16_le(out, static_cast<uint16_t>(v));
    }

    void put_junk(std::vector<uint8_t> &out, size_t count)
    {
        out.insert(out.end(), count, 0xEEu);
    }

    // A GLB whose single buffer is `bin`, written with explicit little-endian fields.
    std::vector<uint8_t> make_glb(const std::string &json, const std::vector<uint8_t> &bin)
    {
        std::vector<uint8_t> out;
        put_u32_le(out, 0x46546C67u);
        put_u32_le(out, 2u);
        put_u32_le(out, 12u + 8u + static_cast<uint32_t>(json.size()) + 8u + static_cast<uint32_t>(bin.size()));
        put_u32_le(out, static_cast<uint32_t>(json.size()));
        put_u32_le(out, 0x4E4F534Au);
        out.insert(out.end(), json.begin(), json.end());
        put_u32_le(out, static_cast<uint32_t>(bin.size()));
        put_u32_le(out, 0x004E4942u);
        out.insert(out.end(), bin.begin(), bin.end());
        return out;
    }

    // Writes a GLB fixture to a temp file and loads it through Document, so the accessors come
    // from a real parse with real bounds.
    class GltfFixture
    {
      public:
        GltfFixture(const std::string &name, const std::string &json, const std::vector<uint8_t> &bin)
            : path_(platform::path_utf8(
                  std::filesystem::temp_directory_path() / ("rasterminal_gltf_accessors_" + name + ".glb")
              ))
        {
            const std::vector<uint8_t> file = make_glb(json, bin);
            std::FILE *out = std::fopen(path_.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(file.data(), 1, file.size(), out);
            const int closed = std::fclose(out);
            if (written != file.size() || closed != 0)
            {
                std::remove(path_.c_str());
                ASSERT_FAIL("short write while building a GLB fixture");
            }
            ctx_.path = path_;
            ctx_.resources = importer::Resources(path_);
            loaded_ = document_.load(ctx_);
            if (loaded_)
            {
                budget_.emplace(*document_.data(), importer::gltf::zero_fill_limit(0));
            }
        }
        ~GltfFixture()
        {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
        GltfFixture(const GltfFixture &) = delete;
        GltfFixture &operator=(const GltfFixture &) = delete;
        GltfFixture(GltfFixture &&) = delete;
        GltfFixture &operator=(GltfFixture &&) = delete;

        [[nodiscard]] bool loaded() const noexcept { return loaded_; }
        [[nodiscard]] const importer::ImportContext &context() const noexcept { return ctx_; }
        [[nodiscard]] cgltf_data &data() const noexcept { return *document_.data(); }
        [[nodiscard]] cgltf_accessor &accessor(size_t index) const noexcept
        {
            return document_.data()->accessors[index];
        }
        [[nodiscard]] importer::gltf::ZeroFillBudget &budget() const
        {
            if (!budget_)
            {
                ASSERT_FAIL("the document did not load");
            }
            return *budget_;
        }

      private:
        std::string path_;
        importer::ImportContext ctx_;
        importer::gltf::Document document_;
        bool loaded_ = false;
        mutable std::optional<importer::gltf::ZeroFillBudget> budget_;
    };
} // namespace

TEST(gltf_accessors, float_vec3_tight_and_strided)
{
    std::vector<uint8_t> bin;
    // Accessor 0: three tight VEC3s in view 0 (stride 12).
    put_f32_le(bin, 1.0f);
    put_f32_le(bin, 2.0f);
    put_f32_le(bin, 3.0f);
    put_f32_le(bin, 4.0f);
    put_f32_le(bin, 5.0f);
    put_f32_le(bin, 6.0f);
    put_f32_le(bin, 7.0f);
    put_f32_le(bin, 8.0f);
    put_f32_le(bin, 9.0f);
    // Accessor 1 starts 4 bytes into view 1, and every element is followed by 4 junk bytes.
    put_junk(bin, 4);
    put_f32_le(bin, 11.0f);
    put_f32_le(bin, 12.0f);
    put_f32_le(bin, 13.0f);
    put_junk(bin, 4);
    put_f32_le(bin, 14.0f);
    put_f32_le(bin, 15.0f);
    put_f32_le(bin, 16.0f);
    put_junk(bin, 4);
    put_f32_le(bin, 17.0f);
    put_f32_le(bin, 18.0f);
    put_f32_le(bin, 19.0f);

    const std::string json = R"({"accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":1,"byteOffset":4,"componentType":5126,"count":3,"type":"VEC3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":36,"byteLength":48,"byteStride":16}],)"
                             R"("buffers":[{"byteLength":84}]})";
    const GltfFixture fixture("float_vec3", json, bin);
    ASSERT_TRUE(fixture.loaded());

    const float tight[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const float strided[] = { 11, 12, 13, 14, 15, 16, 17, 18, 19 };
    std::vector<float> values;
    std::string error;
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(0), values, fixture.budget(), error));
    ASSERT_TRUE(error.empty());
    ASSERT_EQ(values.size(), 9u);
    for (size_t i = 0; i < 9; ++i)
    {
        ASSERT_EQ(values[i], tight[i]);
    }
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(1), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 9u);
    for (size_t i = 0; i < 9; ++i)
    {
        ASSERT_EQ(values[i], strided[i]);
    }
}

TEST(gltf_accessors, normalized_integer_types)
{
    std::vector<uint8_t> bin;
    put_u8(bin, 0x80u); // BYTE -128 clamps to -1
    put_u8(bin, 0x81u); // BYTE -127 is exactly -1
    put_u8(bin, 0x00u);
    put_u8(bin, 0x7Fu);
    put_u8(bin, 0x00u);
    put_u8(bin, 0x80u);
    put_u8(bin, 0xFEu);
    put_u8(bin, 0xFFu);
    put_s16_le(bin, -32768); // clamps to -1
    put_s16_le(bin, -32767); // exactly -1
    put_s16_le(bin, 1);
    put_s16_le(bin, 32767);
    put_u16_le(bin, 0x0000u);
    put_u16_le(bin, 0x8000u);
    put_u16_le(bin, 0xFFFEu);
    put_u16_le(bin, 0xFFFFu);

    const std::string json = R"({"accessors":[)"
                             R"({"bufferView":0,"componentType":5120,"count":4,"type":"SCALAR","normalized":true},)"
                             R"({"bufferView":1,"componentType":5121,"count":4,"type":"SCALAR","normalized":true},)"
                             R"({"bufferView":2,"componentType":5122,"count":4,"type":"SCALAR","normalized":true},)"
                             R"({"bufferView":3,"componentType":5123,"count":4,"type":"SCALAR","normalized":true}],)"
                             R"("bufferViews":[{"buffer":0,"byteLength":4},)"
                             R"({"buffer":0,"byteOffset":4,"byteLength":4},)"
                             R"({"buffer":0,"byteOffset":8,"byteLength":8},)"
                             R"({"buffer":0,"byteOffset":16,"byteLength":8}],)"
                             R"("buffers":[{"byteLength":24}]})";
    const GltfFixture fixture("normalized_integer_types", json, bin);
    ASSERT_TRUE(fixture.loaded());

    struct Case
    {
        size_t accessor;
        float expected[4];
    };
    const Case cases[] = {
        { 0, { -1.0f, -1.0f, 0.0f, 1.0f } },
        { 1, { 0.0f, 128.0f / 255.0f, 254.0f / 255.0f, 1.0f } },
        { 2, { -1.0f, -1.0f, 1.0f / 32767.0f, 1.0f } },
        { 3, { 0.0f, 32768.0f / 65535.0f, 65534.0f / 65535.0f, 1.0f } },
    };
    std::vector<float> values;
    std::string error;
    for (const Case &entry : cases)
    {
        ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(entry.accessor), values, fixture.budget(), error));
        ASSERT_EQ(values.size(), 4u);
        for (size_t i = 0; i < 4; ++i)
        {
            ASSERT_NEAR(values[i], entry.expected[i], normalized_tolerance);
        }
    }
}

TEST(gltf_accessors, integer_types_unnormalized)
{
    std::vector<uint8_t> bin;
    put_u8(bin, 0x80u);
    put_u8(bin, 0x7Fu);
    put_u8(bin, 0x00u);
    put_u8(bin, 0xFFu);
    put_s16_le(bin, -32768);
    put_s16_le(bin, 32767);
    put_u16_le(bin, 0x0000u);
    put_u16_le(bin, 0xFFFFu);
    put_u32_le(bin, 1000000u);
    put_u32_le(bin, 4000000000u);

    const std::string json = R"({"accessors":[)"
                             R"({"bufferView":0,"componentType":5120,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":1,"componentType":5121,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":2,"componentType":5122,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":3,"componentType":5123,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":4,"componentType":5125,"count":2,"type":"SCALAR"}],)"
                             R"("bufferViews":[{"buffer":0,"byteLength":2},)"
                             R"({"buffer":0,"byteOffset":2,"byteLength":2},)"
                             R"({"buffer":0,"byteOffset":4,"byteLength":4},)"
                             R"({"buffer":0,"byteOffset":8,"byteLength":4},)"
                             R"({"buffer":0,"byteOffset":12,"byteLength":8}],)"
                             R"("buffers":[{"byteLength":20}]})";
    const GltfFixture fixture("integer_types_unnormalized", json, bin);
    ASSERT_TRUE(fixture.loaded());

    const float expected[] = { -128, 127, 0, 255, -32768, 32767, 0, 65535, 1000000, 4000000000.0f };
    std::vector<float> values;
    std::string error;
    for (size_t a = 0; a < 5; ++a)
    {
        ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(a), values, fixture.budget(), error));
        ASSERT_EQ(values.size(), 2u);
        ASSERT_EQ(values[0], expected[a * 2]);
        ASSERT_EQ(values[1], expected[(a * 2) + 1]);
    }
}

TEST(gltf_accessors, matrices_with_column_padding)
{
    std::vector<uint8_t> bin;
    // MAT2 of normalized UNSIGNED_BYTE: each 2-byte column padded to 4.
    put_u8(bin, 255u);
    put_u8(bin, 128u);
    put_junk(bin, 2);
    put_u8(bin, 0u);
    put_u8(bin, 1u);
    put_junk(bin, 2);
    // MAT3 of SHORT: each 6-byte column padded to 8.
    put_s16_le(bin, -3);
    put_s16_le(bin, -2);
    put_s16_le(bin, -1);
    put_junk(bin, 2);
    put_s16_le(bin, 0);
    put_s16_le(bin, 1);
    put_s16_le(bin, 2);
    put_junk(bin, 2);
    put_s16_le(bin, 3);
    put_s16_le(bin, 4);
    put_s16_le(bin, 5);
    put_junk(bin, 2);

    const std::string json = R"({"accessors":[)"
                             R"({"bufferView":0,"componentType":5121,"count":1,"type":"MAT2","normalized":true},)"
                             R"({"bufferView":1,"componentType":5122,"count":1,"type":"MAT3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteLength":8},)"
                             R"({"buffer":0,"byteOffset":8,"byteLength":24}],)"
                             R"("buffers":[{"byteLength":32}]})";
    const GltfFixture fixture("matrices_with_column_padding", json, bin);
    ASSERT_TRUE(fixture.loaded());

    std::vector<float> values;
    std::string error;
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(0), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 4u);
    // Column-major: components 0 and 1 are column 0, components 2 and 3 are column 1.
    ASSERT_NEAR(values[0], 1.0f, normalized_tolerance);
    ASSERT_NEAR(values[1], 128.0f / 255.0f, normalized_tolerance);
    ASSERT_NEAR(values[2], 0.0f, normalized_tolerance);
    ASSERT_NEAR(values[3], 1.0f / 255.0f, normalized_tolerance);

    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(1), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 9u);
    const float mat3[] = { -3, -2, -1, 0, 1, 2, 3, 4, 5 };
    for (size_t i = 0; i < 9; ++i)
    {
        ASSERT_EQ(values[i], mat3[i]);
    }
}

TEST(gltf_accessors, zero_fill_limit_is_generous_but_bounded)
{
    constexpr uint64_t mib = uint64_t{ 1024 } * 1024;
    ASSERT_EQ(importer::gltf::zero_fill_limit(0), 64 * mib);
    ASSERT_EQ(importer::gltf::zero_fill_limit(4 * mib), 64 * mib);
    ASSERT_EQ(importer::gltf::zero_fill_limit(8 * mib), 128 * mib);
    // No file reaches it, but the limit saturates instead of wrapping to the minimum.
    ASSERT_EQ(importer::gltf::zero_fill_limit(UINT64_MAX / 8), UINT64_MAX);
}

TEST(gltf_accessors, no_buffer_view_is_zero_and_sparse_applies)
{
    std::vector<uint8_t> bin;
    put_u8(bin, 1u); // sparse indices: elements 1 and 3
    put_u8(bin, 3u);
    put_f32_le(bin, 10.0f);
    put_f32_le(bin, 11.0f);
    put_f32_le(bin, 30.0f);
    put_f32_le(bin, 31.0f);

    const std::string json = R"({"accessors":[{"componentType":5126,"count":4,"type":"VEC2",)"
                             R"("sparse":{"count":2,"indices":{"bufferView":0,"componentType":5121},)"
                             R"("values":{"bufferView":1}}}],)"
                             R"("bufferViews":[{"buffer":0,"byteLength":2},)"
                             R"({"buffer":0,"byteOffset":2,"byteLength":16}],)"
                             R"("buffers":[{"byteLength":18}]})";
    const GltfFixture fixture("no_buffer_view_sparse", json, bin);
    ASSERT_TRUE(fixture.loaded());

    std::vector<float> values;
    std::string error;
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(0), values, fixture.budget(), error));
    ASSERT_TRUE(error.empty());
    ASSERT_EQ(values.size(), 8u);
    const float expected[] = { 0, 0, 10, 11, 0, 0, 30, 31 };
    for (size_t i = 0; i < 8; ++i)
    {
        ASSERT_EQ(values[i], expected[i]);
    }
}

TEST(gltf_accessors, sparse_errors)
{
    std::vector<uint8_t> bin;
    put_u8(bin, 2u); // index 2: past a 2-element accessor, in range for a 4-element one
    put_u8(bin, 2u); // repeats it, so the index list is not strictly increasing
    put_u8(bin, 1u); // filler, so the shortest fixture's values view has two bytes
    put_f32_le(bin, 1.5f);
    put_f32_le(bin, 2.5f);

    const std::string index_past_count =
        R"({"accessors":[{"componentType":5126,"count":2,"type":"SCALAR",)"
        R"("sparse":{"count":1,"indices":{"bufferView":0,"componentType":5121},)"
        R"("values":{"bufferView":1}}}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":1},{"buffer":0,"byteOffset":1,"byteLength":4}],)"
        R"("buffers":[{"byteLength":5}]})";
    const GltfFixture past_count("sparse_index_past_count", index_past_count, bin);
    ASSERT_TRUE(past_count.loaded());
    std::vector<float> values;
    std::string error;
    ASSERT_FALSE(importer::gltf::read_floats(past_count.accessor(0), values, past_count.budget(), error));
    ASSERT_TRUE(error.find("sparse index is out of range") != std::string::npos);

    const std::string not_increasing =
        R"({"accessors":[{"componentType":5126,"count":4,"type":"SCALAR",)"
        R"("sparse":{"count":2,"indices":{"bufferView":0,"componentType":5121},)"
        R"("values":{"bufferView":1}}}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":2},{"buffer":0,"byteOffset":2,"byteLength":8}],)"
        R"("buffers":[{"byteLength":10}]})";
    const GltfFixture decreasing("sparse_not_increasing", not_increasing, bin);
    ASSERT_TRUE(decreasing.loaded());
    error.clear();
    ASSERT_FALSE(importer::gltf::read_floats(decreasing.accessor(0), values, decreasing.budget(), error));
    ASSERT_TRUE(error.find("sparse indices are not strictly increasing") != std::string::npos);

    // One FLOAT value needs 4 bytes; the values view holds 2.
    const std::string values_past_view =
        R"({"accessors":[{"componentType":5126,"count":4,"type":"SCALAR",)"
        R"("sparse":{"count":1,"indices":{"bufferView":0,"componentType":5121},)"
        R"("values":{"bufferView":1}}}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":1},{"buffer":0,"byteOffset":1,"byteLength":2}],)"
        R"("buffers":[{"byteLength":3}]})";
    const GltfFixture short_view("sparse_values_past_view", values_past_view, bin);
    ASSERT_TRUE(short_view.loaded());
    error.clear();
    ASSERT_FALSE(importer::gltf::read_floats(short_view.accessor(0), values, short_view.budget(), error));
    ASSERT_TRUE(error.find("sparse values do not fit in their buffer view") != std::string::npos);
}

TEST(gltf_accessors, bounds_errors)
{
    std::vector<uint8_t> bin;
    put_junk(bin, 24);

    // The last of two VEC3s starts at 16 and would end at 28, past the 24-byte view.
    const std::string offset_past_view =
        R"({"accessors":[{"bufferView":0,"byteOffset":4,"componentType":5126,"count":2,"type":"VEC3"}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":24}],)"
        R"("buffers":[{"byteLength":24}]})";
    const GltfFixture past_view("accessor_offset_past_view", offset_past_view, bin);
    ASSERT_TRUE(past_view.loaded());
    std::vector<float> values;
    std::string error;
    ASSERT_FALSE(importer::gltf::read_floats(past_view.accessor(0), values, past_view.budget(), error));
    ASSERT_TRUE(!error.empty());

    // The view reaches byte 12 of an 8-byte buffer.
    const std::string view_past_buffer =
        R"({"accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"SCALAR"}],)"
        R"("bufferViews":[{"buffer":0,"byteOffset":4,"byteLength":8}],)"
        R"("buffers":[{"byteLength":8}]})";
    const GltfFixture past_buffer("view_past_buffer", view_past_buffer, std::vector<uint8_t>(8, 0xEEu));
    ASSERT_TRUE(past_buffer.loaded());
    error.clear();
    ASSERT_FALSE(importer::gltf::read_floats(past_buffer.accessor(0), values, past_buffer.budget(), error));
    ASSERT_TRUE(!error.empty());

    // stride * (count - 1) = 2^32 wraps to 0 in a 32-bit size_t, which would fit; on a 64-bit host
    // the same range check fails against the 16-byte view.
    const std::string stride_overflow =
        R"({"accessors":[{"bufferView":0,"componentType":5126,"count":5,"type":"SCALAR"}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":16,"byteStride":1073741824}],)"
        R"("buffers":[{"byteLength":16}]})";
    const GltfFixture overflow("stride_overflow", stride_overflow, std::vector<uint8_t>(16, 0xEEu));
    ASSERT_TRUE(overflow.loaded());
    error.clear();
    ASSERT_FALSE(importer::gltf::read_floats(overflow.accessor(0), values, overflow.budget(), error));
    ASSERT_TRUE(!error.empty());
}

TEST(gltf_accessors, read_uints_rules)
{
    std::vector<uint8_t> bin;
    put_u8(bin, 0x00u);
    put_u8(bin, 0x01u);
    put_u8(bin, 0xFFu);
    put_u16_le(bin, 0x0100u);
    put_u16_le(bin, 0xFFFFu);
    put_u32_le(bin, 1000000u);
    put_u32_le(bin, 4000000000u);
    put_f32_le(bin, 1.5f);
    put_f32_le(bin, 2.5f);
    put_u8(bin, 200u);
    put_u8(bin, 255u);

    const std::string json = R"({"accessors":[)"
                             R"({"bufferView":0,"componentType":5121,"count":3,"type":"SCALAR"},)"
                             R"({"bufferView":1,"componentType":5123,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":2,"componentType":5125,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":3,"componentType":5126,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":4,"componentType":5121,"count":2,"type":"SCALAR","normalized":true}],)"
                             R"("bufferViews":[{"buffer":0,"byteLength":3},)"
                             R"({"buffer":0,"byteOffset":3,"byteLength":4},)"
                             R"({"buffer":0,"byteOffset":7,"byteLength":8},)"
                             R"({"buffer":0,"byteOffset":15,"byteLength":8},)"
                             R"({"buffer":0,"byteOffset":23,"byteLength":2}],)"
                             R"("buffers":[{"byteLength":25}]})";
    const GltfFixture fixture("read_uints_rules", json, bin);
    ASSERT_TRUE(fixture.loaded());

    std::vector<uint32_t> values;
    std::string error;
    ASSERT_TRUE(importer::gltf::read_uints(fixture.accessor(0), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 3u);
    ASSERT_EQ(values[0], 0u);
    ASSERT_EQ(values[1], 1u);
    ASSERT_EQ(values[2], 255u);

    ASSERT_TRUE(importer::gltf::read_uints(fixture.accessor(1), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 2u);
    ASSERT_EQ(values[0], 256u);
    ASSERT_EQ(values[1], 65535u);

    ASSERT_TRUE(importer::gltf::read_uints(fixture.accessor(2), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 2u);
    ASSERT_EQ(values[0], 1000000u);
    ASSERT_EQ(values[1], 4000000000u);

    error.clear();
    ASSERT_FALSE(importer::gltf::read_uints(fixture.accessor(3), values, fixture.budget(), error));
    ASSERT_TRUE(!error.empty());
    error.clear();
    ASSERT_FALSE(importer::gltf::read_uints(fixture.accessor(4), values, fixture.budget(), error));
    ASSERT_TRUE(!error.empty());
}
