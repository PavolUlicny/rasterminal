#include "tests/test.h"
#include "src/import/byte_reader.h"
#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_meshopt.h"
#include "src/platform/path.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numbers>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include "cgltf.h"
#include "meshoptimizer.h"

namespace
{
    void put_u32_le(std::vector<uint8_t> &out, uint32_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFu));
    }

    // Floats go through an integer, never memcpy'd as host bytes, so the fixture holds on
    // big-endian hosts too.
    void put_f32_le(std::vector<uint8_t> &out, float v)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        put_u32_le(out, bits);
    }

    std::vector<uint8_t> text_bytes(const std::string &text)
    {
        return { text.begin(), text.end() };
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

    // Writes a glTF fixture file (GLB or JSON) to a temp path and loads it through Document,
    // so the buffer views come from a real parse.
    class GltfFixture
    {
      public:
        GltfFixture(const std::string &file_name, const std::vector<uint8_t> &file)
            : path_(platform::path_utf8(
                  std::filesystem::temp_directory_path() / ("rasterminal_gltf_meshopt_" + file_name)
              ))
        {
            std::FILE *out = std::fopen(path_.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(file.data(), 1, file.size(), out);
            const int closed = std::fclose(out);
            if (written != file.size() || closed != 0)
            {
                std::remove(path_.c_str());
                ASSERT_FAIL("short write while building a glTF fixture");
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

    // The index and filter encoders take host-typed input, so the fixtures are encoded on the
    // host the test runs on: the filter encoders write host-order integers, and this helper
    // stores them in the little-endian layout a real glTF file carries. That round trip is
    // what makes decode_meshopt's big-endian swaps observable here: without them the filters
    // would read byte-reversed components and the decoded indices would load swapped.
    void store_little_endian(void *buffer, size_t count, size_t stride, size_t width)
    {
        if (importer::HOST_ORDER != importer::ByteOrder::Big)
        {
            return;
        }
        auto *element = static_cast<uint8_t *>(buffer);
        for (size_t i = 0; i < count; ++i)
        {
            for (size_t off = 0; off + width <= stride; off += width)
            {
                if (width == 2)
                {
                    uint16_t v = 0;
                    std::memcpy(&v, element + off, sizeof(v));
                    v = importer::byteswap(v);
                    std::memcpy(element + off, &v, sizeof(v));
                }
                else if (width == 4)
                {
                    uint32_t v = 0;
                    std::memcpy(&v, element + off, sizeof(v));
                    v = importer::byteswap(v);
                    std::memcpy(element + off, &v, sizeof(v));
                }
            }
            element += stride;
        }
    }

    std::vector<uint8_t> encode_vertex_buffer(const uint8_t *data, size_t count, size_t stride)
    {
        std::vector<uint8_t> buf(meshopt_encodeVertexBufferBound(count, stride));
        const size_t n = meshopt_encodeVertexBuffer(buf.data(), buf.size(), data, count, stride);
        ASSERT_TRUE(n > 0);
        buf.resize(n);
        return buf;
    }

    std::vector<uint8_t> encode_index_triangles(const unsigned int *indices, size_t count, size_t vertex_count)
    {
        std::vector<uint8_t> buf(meshopt_encodeIndexBufferBound(count, vertex_count));
        const size_t n = meshopt_encodeIndexBuffer(buf.data(), buf.size(), indices, count);
        ASSERT_TRUE(n > 0);
        buf.resize(n);
        return buf;
    }

    std::vector<uint8_t> encode_index_sequence(const unsigned int *indices, size_t count, size_t vertex_count)
    {
        std::vector<uint8_t> buf(meshopt_encodeIndexSequenceBound(count, vertex_count));
        const size_t n = meshopt_encodeIndexSequence(buf.data(), buf.size(), indices, count);
        ASSERT_TRUE(n > 0);
        buf.resize(n);
        return buf;
    }

    // One meshopt buffer view: its compressed stream plus the declared layout.
    struct MeshoptView
    {
        std::vector<uint8_t> stream;
        size_t stride = 0;
        size_t count = 0;
        const char *mode = "ATTRIBUTES";
        const char *filter = "NONE";
        bool with_byte_stride = true; // attribute views declare byteStride, index views do not
        const char *extension = "EXT_meshopt_compression";
    };

    // A GLB whose BIN holds each view's zero fallback region followed by its compressed
    // stream; view i's extension block points at that stream.
    std::vector<uint8_t> make_meshopt_glb(const std::vector<MeshoptView> &views, const std::string &accessors)
    {
        std::vector<uint8_t> bin;
        std::vector<size_t> fallback_off(views.size());
        std::vector<size_t> stream_off(views.size());
        for (size_t i = 0; i < views.size(); ++i)
        {
            fallback_off[i] = bin.size();
            bin.insert(bin.end(), views[i].stride * views[i].count, 0);
            while (bin.size() % 4 != 0)
            {
                bin.push_back(0);
            }
            stream_off[i] = bin.size();
            bin.insert(bin.end(), views[i].stream.begin(), views[i].stream.end());
            while (bin.size() % 4 != 0)
            {
                bin.push_back(0);
            }
        }

        std::string buffer_views;
        for (size_t i = 0; i < views.size(); ++i)
        {
            const MeshoptView &v = views[i];
            buffer_views += R"({"buffer":0,"byteOffset":)" + std::to_string(fallback_off[i]) + R"(,"byteLength":)" +
                            std::to_string(v.stride * v.count);
            if (v.with_byte_stride)
            {
                buffer_views += R"(,"byteStride":)" + std::to_string(v.stride);
            }
            buffer_views += R"(,"extensions":{")" + std::string(v.extension) + R"(":{"buffer":0,"byteOffset":)" +
                            std::to_string(stream_off[i]) + R"(,"byteLength":)" + std::to_string(v.stream.size()) +
                            R"(,"byteStride":)" + std::to_string(v.stride) + R"(,"count":)" + std::to_string(v.count) +
                            R"(,"mode":")" + v.mode + R"(","filter":")" + v.filter + R"("}}})";
            if (i + 1 < views.size())
            {
                buffer_views += ",";
            }
        }

        const std::string json = R"({"asset":{"version":"2.0"},)"
                                 R"("extensionsUsed":["EXT_meshopt_compression","KHR_meshopt_compression"],)"
                                 R"("extensionsRequired":["EXT_meshopt_compression"],)"
                                 R"("accessors":[)" +
                                 accessors + R"(],"bufferViews":[)" + buffer_views + R"(],"buffers":[{"byteLength":)" +
                                 std::to_string(bin.size()) + R"(}]})";
        return make_glb(json, bin);
    }

    std::string b64_encode(const std::vector<uint8_t> &bytes)
    {
        static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((bytes.size() + 2) / 3) * 4);
        size_t i = 0;
        for (; i + 3 <= bytes.size(); i += 3)
        {
            const uint32_t v = (static_cast<uint32_t>(bytes[i]) << 16) | (static_cast<uint32_t>(bytes[i + 1]) << 8) |
                               static_cast<uint32_t>(bytes[i + 2]);
            out.push_back(alphabet[(v >> 18) & 0x3Fu]);
            out.push_back(alphabet[(v >> 12) & 0x3Fu]);
            out.push_back(alphabet[(v >> 6) & 0x3Fu]);
            out.push_back(alphabet[v & 0x3Fu]);
        }
        const size_t remaining = bytes.size() - i;
        if (remaining == 1)
        {
            const uint32_t v = static_cast<uint32_t>(bytes[i]) << 16;
            out.push_back(alphabet[(v >> 18) & 0x3Fu]);
            out.push_back(alphabet[(v >> 12) & 0x3Fu]);
            out += "==";
        }
        else if (remaining == 2)
        {
            const uint32_t v = (static_cast<uint32_t>(bytes[i]) << 16) | (static_cast<uint32_t>(bytes[i + 1]) << 8);
            out.push_back(alphabet[(v >> 18) & 0x3Fu]);
            out.push_back(alphabet[(v >> 12) & 0x3Fu]);
            out.push_back(alphabet[(v >> 6) & 0x3Fu]);
            out += "=";
        }
        return out;
    }

    // A unit quad in the z=0 plane, used as the vertex data of most fixtures.
    const float quad_positions[12] = {
        -1.0f, -1.0f, 0.0f, // 0
        1.0f,  -1.0f, 0.0f, // 1
        1.0f,  1.0f,  0.0f, // 2
        -1.0f, 1.0f,  0.0f, // 3
    };
} // namespace

TEST(gltf_meshopt_decode, vertex_attributes_round_trip)
{
    // Interleaved positions and normals, built byte by byte in glTF little-endian order.
    std::vector<uint8_t> vertices;
    const float source[24] = {
        -1.0f, -1.0f, 0.0f, 0.0f, 0.0f,  1.0f, // position 0, normal 0
        1.0f,  -1.0f, 0.0f, 0.0f, 0.5f,  1.0f, // position 1, normal 1
        1.0f,  1.0f,  0.0f, 0.0f, -0.5f, 1.0f, // position 2, normal 2
        -1.0f, 1.0f,  0.0f, 0.0f, 0.0f,  1.0f, // position 3, normal 3
    };
    for (const float v : source)
    {
        put_f32_le(vertices, v);
    }
    const std::vector<uint8_t> stream = encode_vertex_buffer(vertices.data(), 4, 24);

    const std::string accessors = R"({"bufferView":0,"byteOffset":0,"componentType":5126,"count":4,"type":"VEC3"},)"
                                  R"({"bufferView":0,"byteOffset":12,"componentType":5126,"count":4,"type":"VEC3"})";
    const GltfFixture fixture("vertex_attributes.glb", make_meshopt_glb({ { stream, 24, 4 } }, accessors));
    ASSERT_TRUE(fixture.loaded());

    std::string error;
    ASSERT_TRUE(importer::gltf::decode_meshopt(fixture.data(), error));
    ASSERT_TRUE(error.empty());

    std::vector<float> values;
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(0), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 12u);
    for (size_t i = 0; i < 4; ++i)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            ASSERT_EQ(values[(i * 3) + c], source[(i * 6) + c]);
        }
    }
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(1), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 12u);
    for (size_t i = 0; i < 4; ++i)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            ASSERT_EQ(values[(i * 3) + c], source[(i * 6) + 3 + c]);
        }
    }
}

TEST(gltf_meshopt_decode, triangle_indices_16_and_32_bit)
{
    // The index encoders read host values; the decoded elements come back host-order from
    // the decoder, so decode_meshopt must hand little-endian bytes to read_uints.
    const unsigned int triangles[6] = { 0, 1, 2, 0, 2, 3 };
    const std::vector<uint8_t> stream = encode_index_triangles(triangles, 6, 4);

    const std::string accessors = R"({"bufferView":0,"componentType":5123,"count":6,"type":"SCALAR"},)"
                                  R"({"bufferView":1,"componentType":5125,"count":6,"type":"SCALAR"})";
    const GltfFixture fixture(
        "triangle_indices.glb",
        make_meshopt_glb(
            { { stream, 2, 6, "TRIANGLES", "NONE", false }, { stream, 4, 6, "TRIANGLES", "NONE", false } }, accessors
        )
    );
    ASSERT_TRUE(fixture.loaded());

    std::string error;
    ASSERT_TRUE(importer::gltf::decode_meshopt(fixture.data(), error));

    std::vector<uint32_t> values;
    ASSERT_TRUE(importer::gltf::read_uints(fixture.accessor(0), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 6u);
    for (size_t i = 0; i < 6; ++i)
    {
        ASSERT_EQ(values[i], triangles[i]);
    }
    ASSERT_TRUE(importer::gltf::read_uints(fixture.accessor(1), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 6u);
    for (size_t i = 0; i < 6; ++i)
    {
        ASSERT_EQ(values[i], triangles[i]);
    }
}

TEST(gltf_meshopt_decode, index_sequence)
{
    const unsigned int sequence[7] = { 3, 1, 4, 1, 5, 9, 2 };
    const std::vector<uint8_t> stream = encode_index_sequence(sequence, 7, 10);

    const std::string accessors = R"({"bufferView":0,"componentType":5125,"count":7,"type":"SCALAR"})";
    const GltfFixture fixture(
        "index_sequence.glb", make_meshopt_glb({ { stream, 4, 7, "INDICES", "NONE", false } }, accessors)
    );
    ASSERT_TRUE(fixture.loaded());

    std::string error;
    ASSERT_TRUE(importer::gltf::decode_meshopt(fixture.data(), error));

    std::vector<uint32_t> values;
    ASSERT_TRUE(importer::gltf::read_uints(fixture.accessor(0), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 7u);
    for (size_t i = 0; i < 7; ++i)
    {
        ASSERT_EQ(values[i], sequence[i]);
    }
}

TEST(gltf_meshopt_decode, filters)
{
    constexpr size_t normal_count = 4;
    constexpr size_t small_count = 3;
    // Octahedral normals at 16-bit (stride 8) and 8-bit (stride 4).
    const float oct_normals[16] = {
        0.0f,
        0.0f,
        1.0f,
        0.0f,
        1.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        0.0f,
        0.0f,
        std::numbers::inv_sqrt3_v<float>,
        std::numbers::inv_sqrt3_v<float>,
        std::numbers::inv_sqrt3_v<float>,
        0.0f,
    };
    std::vector<uint8_t> oct16(normal_count * 8);
    meshopt_encodeFilterOct(oct16.data(), normal_count, 8, 16, oct_normals);
    store_little_endian(oct16.data(), normal_count, 8, 2);
    std::vector<uint8_t> oct8(normal_count * 4);
    meshopt_encodeFilterOct(oct8.data(), normal_count, 4, 8, oct_normals);
    store_little_endian(oct8.data(), normal_count, 4, 1);

    // Unit quaternions at 16-bit (stride 8).
    const float quaternions[12] = {
        0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f, 0.70710678f, 0.0f, 0.70710678f,
    };
    std::vector<uint8_t> quat(small_count * 8);
    meshopt_encodeFilterQuat(quat.data(), small_count, 8, 16, quaternions);
    store_little_endian(quat.data(), small_count, 8, 2);

    // Positions through the exponential filter with a 24-bit mantissa (stride 12).
    const float exp_vectors[9] = {
        1.0f, 2.0f, 4.0f, 0.5f, -1.5f, 3.75f, 0.001f, 100.0f, -0.25f,
    };
    std::vector<uint8_t> exps(small_count * 12);
    meshopt_encodeFilterExp(exps.data(), small_count, 12, 24, exp_vectors, meshopt_EncodeExpSeparate);
    store_little_endian(exps.data(), small_count, 12, 4);

    // Colors at 16-bit (stride 8) and 8-bit (stride 4).
    const float colors[12] = {
        1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.25f, 0.5f, 0.75f, 0.5f,
    };
    std::vector<uint8_t> color16(small_count * 8);
    meshopt_encodeFilterColor(color16.data(), small_count, 8, 16, colors);
    store_little_endian(color16.data(), small_count, 8, 2);
    std::vector<uint8_t> color8(small_count * 4);
    meshopt_encodeFilterColor(color8.data(), small_count, 4, 8, colors);
    store_little_endian(color8.data(), small_count, 4, 1);

    const std::string accessors = R"({"bufferView":0,"componentType":5122,"normalized":true,"count":4,"type":"VEC3"},)"
                                  R"({"bufferView":1,"componentType":5120,"normalized":true,"count":4,"type":"VEC3"},)"
                                  R"({"bufferView":2,"componentType":5122,"normalized":true,"count":3,"type":"VEC4"},)"
                                  R"({"bufferView":3,"componentType":5126,"count":3,"type":"VEC3"},)"
                                  R"({"bufferView":4,"componentType":5123,"normalized":true,"count":3,"type":"VEC4"},)"
                                  R"({"bufferView":5,"componentType":5121,"normalized":true,"count":3,"type":"VEC4"})";
    const std::vector<MeshoptView> views = {
        { encode_vertex_buffer(oct16.data(), 4, 8), 8, 4, "ATTRIBUTES", "OCTAHEDRAL" },
        { encode_vertex_buffer(oct8.data(), 4, 4), 4, 4, "ATTRIBUTES", "OCTAHEDRAL" },
        { encode_vertex_buffer(quat.data(), 3, 8), 8, 3, "ATTRIBUTES", "QUATERNION" },
        { encode_vertex_buffer(exps.data(), 3, 12), 12, 3, "ATTRIBUTES", "EXPONENTIAL" },
        { encode_vertex_buffer(color16.data(), 3, 8), 8, 3, "ATTRIBUTES", "COLOR" },
        { encode_vertex_buffer(color8.data(), 3, 4), 4, 3, "ATTRIBUTES", "COLOR" },
    };
    const GltfFixture fixture("filters.glb", make_meshopt_glb(views, accessors));
    ASSERT_TRUE(fixture.loaded());

    std::string error;
    ASSERT_TRUE(importer::gltf::decode_meshopt(fixture.data(), error));
    ASSERT_TRUE(error.empty());

    std::vector<float> values;
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(0), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 12u);
    for (size_t i = 0; i < 4; ++i)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            ASSERT_NEAR(values[(i * 3) + c], oct_normals[(i * 4) + c], 1e-3f);
        }
    }
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(1), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 12u);
    for (size_t i = 0; i < 4; ++i)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            ASSERT_NEAR(values[(i * 3) + c], oct_normals[(i * 4) + c], 2e-2f);
        }
    }
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(2), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 12u);
    for (size_t i = 0; i < 12; ++i)
    {
        ASSERT_NEAR(values[i], quaternions[i], 1e-3f);
    }
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(3), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 9u);
    for (size_t i = 0; i < 9; ++i)
    {
        ASSERT_NEAR(values[i], exp_vectors[i], 1e-4f);
    }
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(4), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 12u);
    for (size_t i = 0; i < 12; ++i)
    {
        ASSERT_NEAR(values[i], colors[i], 1e-3f);
    }
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(5), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 12u);
    for (size_t i = 0; i < 12; ++i)
    {
        ASSERT_NEAR(values[i], colors[i], 2e-2f);
    }
}

TEST(gltf_meshopt_decode, failures)
{
    // Half of a vertex stream: the declared byteLength matches the bytes present, but the
    // decoder runs out of input.
    std::vector<uint8_t> vertices;
    for (const float v : quad_positions)
    {
        put_f32_le(vertices, v);
    }
    const std::vector<uint8_t> full = encode_vertex_buffer(vertices.data(), 4, 12);
    const std::vector<uint8_t> truncated(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(full.size() / 2));
    const std::string truncated_accessors = R"({"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"})";
    const GltfFixture corrupt("corrupt_stream.glb", make_meshopt_glb({ { truncated, 12, 4 } }, truncated_accessors));
    ASSERT_TRUE(corrupt.loaded());
    std::string error;
    ASSERT_FALSE(importer::gltf::decode_meshopt(corrupt.data(), error));
    ASSERT_TRUE(error == "buffer view 0: corrupt meshopt stream");

    // cgltf turns an unknown filter name into NONE; the raw body keeps the authored name.
    const GltfFixture unknown_filter(
        "unknown_filter.glb", make_meshopt_glb({ { full, 12, 4, "ATTRIBUTES", "BOGUS" } }, truncated_accessors)
    );
    ASSERT_TRUE(unknown_filter.loaded());
    error.clear();
    ASSERT_FALSE(importer::gltf::decode_meshopt(unknown_filter.data(), error));
    ASSERT_TRUE(error == R"(buffer view 0: meshopt filter "BOGUS" is not defined)");

    const GltfFixture unknown_khr_filter(
        "unknown_khr_filter.glb",
        make_meshopt_glb(
            { { full, 12, 4, "ATTRIBUTES", "bogus", true, "KHR_meshopt_compression" } }, truncated_accessors
        )
    );
    ASSERT_TRUE(unknown_khr_filter.loaded());
    error.clear();
    ASSERT_FALSE(importer::gltf::decode_meshopt(unknown_khr_filter.data(), error));
    ASSERT_TRUE(error == R"(buffer view 0: meshopt filter "bogus" is not defined)");

    // cgltf compares the raw text; the document unescapes strings first, so an escaped
    // EXPONENTIAL still selects the exponential filter.
    const GltfFixture escaped_filter(
        "escaped_filter.glb",
        make_meshopt_glb({ { full, 12, 4, "ATTRIBUTES", "EXPON\\u0045NTIAL" } }, truncated_accessors)
    );
    ASSERT_TRUE(escaped_filter.loaded());
    ASSERT_EQ(
        escaped_filter.data().buffer_views[0].meshopt_compression.filter, cgltf_meshopt_compression_filter_exponential
    );

    // A JSON glTF whose only buffer has no URI: Document leaves its data null, so the view's
    // compressed source never loaded.
    const std::string missing_source = R"({"asset":{"version":"2.0"},)"
                                       R"("extensionsUsed":["EXT_meshopt_compression"],)"
                                       R"("extensionsRequired":["EXT_meshopt_compression"],)"
                                       R"("accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"}],)"
                                       R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"byteStride":12,)"
                                       R"("extensions":{"EXT_meshopt_compression":{"buffer":0,"byteOffset":0,)"
                                       R"("byteLength":16,"byteStride":12,"count":4,"mode":"ATTRIBUTES",)"
                                       R"("filter":"NONE"}}}],)"
                                       R"("buffers":[{"byteLength":48}]})";
    const GltfFixture unloaded("missing_source.gltf", text_bytes(missing_source));
    ASSERT_TRUE(unloaded.loaded());
    error.clear();
    ASSERT_FALSE(importer::gltf::decode_meshopt(unloaded.data(), error));
    ASSERT_TRUE(error == "buffer view 0: compressed buffer not loaded");
}

TEST(gltf_meshopt_decode, fallback_buffer_is_not_needed)
{
    // The usual layout: the view's own buffer is a URI-less fallback with no data, and the
    // extension's buffer carries the compressed stream in a data URI.
    std::vector<uint8_t> vertices;
    for (const float v : quad_positions)
    {
        put_f32_le(vertices, v);
    }
    const std::vector<uint8_t> stream = encode_vertex_buffer(vertices.data(), 4, 12);

    const std::string json = R"({"asset":{"version":"2.0"},)"
                             R"("extensionsUsed":["KHR_meshopt_compression"],)"
                             R"("extensionsRequired":["KHR_meshopt_compression"],)"
                             R"("accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"byteStride":12,)"
                             R"("extensions":{"KHR_meshopt_compression":{"buffer":1,"byteOffset":0,"byteLength":)" +
                             std::to_string(stream.size()) +
                             R"(,"byteStride":12,"count":4,"mode":"ATTRIBUTES","filter":"NONE"}}}],)"
                             R"("buffers":[{"byteLength":48},{"byteLength":)" +
                             std::to_string(stream.size()) + R"(,"uri":"data:application/octet-stream;base64,)" +
                             b64_encode(stream) + R"("}]})";
    const GltfFixture fixture("fallback_buffer.gltf", text_bytes(json));
    ASSERT_TRUE(fixture.loaded());

    std::string error;
    ASSERT_TRUE(importer::gltf::decode_meshopt(fixture.data(), error));
    ASSERT_TRUE(error.empty());

    std::vector<float> values;
    ASSERT_TRUE(importer::gltf::read_floats(fixture.accessor(0), values, fixture.budget(), error));
    ASSERT_EQ(values.size(), 12u);
    for (size_t i = 0; i < 12; ++i)
    {
        ASSERT_EQ(values[i], quad_positions[i]);
    }
}
