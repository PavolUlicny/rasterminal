#include "tests/test.h"

#include "src/import/decode/exr.h"
#include "src/import/decode/image_decode.h"
#include "src/scene/image.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    enum class PixelType : uint8_t
    {
        Half = 1,
        Float = 2,
    };

    struct Channel
    {
        const char *name;
        std::vector<float> values; // one per pixel, row-major
    };

    void put_bytes(std::vector<uint8_t> &out, const void *data, size_t size)
    {
        const auto *bytes = static_cast<const uint8_t *>(data);
        out.insert(out.end(), bytes, bytes + size);
    }

    // EXR stores every number little-endian.
    template <class T> void put(std::vector<uint8_t> &out, T value)
    {
        static_assert(sizeof(T) <= sizeof(uint64_t));
        uint64_t bits = 0;
        if constexpr (sizeof(T) == 2)
        {
            bits = std::bit_cast<uint16_t>(value);
        }
        else if constexpr (sizeof(T) == 4)
        {
            bits = std::bit_cast<uint32_t>(value);
        }
        else
        {
            bits = std::bit_cast<uint64_t>(value);
        }
        for (size_t i = 0; i < sizeof(T); ++i)
        {
            out.push_back(static_cast<uint8_t>(bits >> (8 * i)));
        }
    }

    void put_string(std::vector<uint8_t> &out, const char *text)
    {
        put_bytes(out, text, std::strlen(text) + 1);
    }

    void attribute(std::vector<uint8_t> &out, const char *name, const char *type, const std::vector<uint8_t> &value)
    {
        put_string(out, name);
        put_string(out, type);
        put<int32_t>(out, static_cast<int32_t>(value.size()));
        out.insert(out.end(), value.begin(), value.end());
    }

    // Halves of the values the tests use, which are exact in half precision.
    uint16_t half_bits(float value)
    {
        const auto bits = std::bit_cast<uint32_t>(value);
        const uint32_t sign = (bits >> 16U) & 0x8000U;
        const auto exponent = static_cast<int32_t>((bits >> 23U) & 0xffU) - 127 + 15;
        const uint32_t mantissa = (bits >> 13U) & 0x3ffU;
        if ((bits & 0x7fffffffU) == 0)
        {
            return static_cast<uint16_t>(sign);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10U) | mantissa);
    }

    // The magic, version 2 and the required attributes of a single-part, uncompressed scanline
    // file, in the layout the OpenEXR file format document gives.
    std::vector<uint8_t>
    exr_header(uint32_t width, uint32_t height, PixelType type, const std::vector<Channel> &channels)
    {
        std::vector<uint8_t> out = { 0x76, 0x2f, 0x31, 0x01, 2, 0, 0, 0 };
        std::vector<uint8_t> list;
        for (const Channel &channel : channels)
        {
            put_string(list, channel.name);
            put<uint32_t>(list, static_cast<uint32_t>(type));
            put<uint32_t>(list, 0); // pLinear and reserved
            put<int32_t>(list, 1);
            put<int32_t>(list, 1);
        }
        list.push_back(0);
        attribute(out, "channels", "chlist", list);
        attribute(out, "compression", "compression", { 0 });
        std::vector<uint8_t> box;
        for (const int32_t v : { 0, 0, static_cast<int32_t>(width) - 1, static_cast<int32_t>(height) - 1 })
        {
            put<int32_t>(box, v);
        }
        attribute(out, "dataWindow", "box2i", box);
        attribute(out, "displayWindow", "box2i", box);
        attribute(out, "lineOrder", "lineOrder", { 0 });
        std::vector<uint8_t> one;
        put<float>(one, 1.0f);
        attribute(out, "pixelAspectRatio", "float", one);
        attribute(out, "screenWindowCenter", "v2f", std::vector<uint8_t>(8, 0));
        attribute(out, "screenWindowWidth", "float", one);
        out.push_back(0);
        return out;
    }

    // exr_header, one offset per scanline, then each line as y, byte count and the channels in
    // name order. `channels` must already be sorted by name.
    std::vector<uint8_t> exr_file(uint32_t width, uint32_t height, PixelType type, const std::vector<Channel> &channels)
    {
        std::vector<uint8_t> out = exr_header(width, height, type, channels);
        const size_t sample = type == PixelType::Half ? 2 : 4;
        const size_t line_bytes = size_t{ width } * channels.size() * sample;
        const size_t first_line = out.size() + (size_t{ height } * 8);
        for (uint32_t y = 0; y < height; ++y)
        {
            put<uint64_t>(out, first_line + (y * (line_bytes + 8)));
        }
        for (uint32_t y = 0; y < height; ++y)
        {
            put<int32_t>(out, static_cast<int32_t>(y));
            put<int32_t>(out, static_cast<int32_t>(line_bytes));
            for (const Channel &channel : channels)
            {
                for (uint32_t x = 0; x < width; ++x)
                {
                    const float value = channel.values[(size_t{ y } * width) + x];
                    if (type == PixelType::Half)
                    {
                        put<uint16_t>(out, half_bits(value));
                    }
                    else
                    {
                        put<float>(out, value);
                    }
                }
            }
        }
        return out;
    }

    std::array<float, 4> texel(const scene::Image &image, size_t index)
    {
        std::array<float, 4> out{};
        std::memcpy(out.data(), image.levels[0].pixels.data() + (index * sizeof(out)), sizeof(out));
        return out;
    }
} // namespace

TEST(exr, float_rgba_decodes_by_content)
{
    // 2 by 2 with alpha; values above 1 and a negative one pass through unchanged.
    const std::vector<uint8_t> file = exr_file(
        2, 2, PixelType::Float,
        { { "A", { 1.0f, 0.5f, 0.25f, 0.0f } },
          { "B", { 0.0f, 3.0f, 0.125f, 9.5f } },
          { "G", { 0.5f, 2.0f, -1.0f, 8.5f } },
          { "R", { 1.5f, 1000.0f, 0.75f, 7.5f } } }
    );
    ASSERT_TRUE(importer::is_exr(file.data(), file.size()));
    scene::Image image;
    std::string error;
    ASSERT_TRUE(importer::decode_image(file.data(), file.size(), image, error));
    ASSERT_TRUE(image.format == scene::PixelFormat::RGBA32F);
    ASSERT_TRUE(image.source_channels == scene::SourceChannels::RGBA);
    ASSERT_EQ(image.levels.size(), size_t{ 1 });
    ASSERT_EQ(image.levels[0].width, 2u);
    ASSERT_EQ(image.levels[0].height, 2u);
    const std::array<std::array<float, 4>, 4> expected = { { { 1.5f, 0.5f, 0.0f, 1.0f },
                                                             { 1000.0f, 2.0f, 3.0f, 0.5f },
                                                             { 0.75f, -1.0f, 0.125f, 0.25f },
                                                             { 7.5f, 8.5f, 9.5f, 0.0f } } };
    for (size_t i = 0; i < expected.size(); ++i)
    {
        const std::array<float, 4> got = texel(image, i);
        for (size_t c = 0; c < 4; ++c)
        {
            ASSERT_NEAR(got[c], expected[i][c], 0.0);
        }
    }
}

TEST(exr, half_rgb_widens_with_opaque_alpha)
{
    const std::vector<uint8_t> file = exr_file(
        3, 1, PixelType::Half,
        { { "B", { 0.25f, 0.0f, 4.0f } }, { "G", { 0.5f, 2048.0f, 0.75f } }, { "R", { 1.5f, 0.125f, 6.0f } } }
    );
    scene::Image image;
    std::string error;
    ASSERT_TRUE(importer::decode_exr(file.data(), file.size(), image, error));
    ASSERT_TRUE(image.format == scene::PixelFormat::RGBA32F);
    ASSERT_TRUE(image.source_channels == scene::SourceChannels::RGB);
    ASSERT_EQ(image.levels[0].width, 3u);
    ASSERT_EQ(image.levels[0].height, 1u);
    const std::array<std::array<float, 4>, 3> expected = {
        { { 1.5f, 0.5f, 0.25f, 1.0f }, { 0.125f, 2048.0f, 0.0f, 1.0f }, { 6.0f, 0.75f, 4.0f, 1.0f } }
    };
    for (size_t i = 0; i < expected.size(); ++i)
    {
        const std::array<float, 4> got = texel(image, i);
        for (size_t c = 0; c < 4; ++c)
        {
            ASSERT_NEAR(got[c], expected[i][c], 0.0);
        }
    }
}

// tinyexr fills alpha with the one channel; a gray image is opaque.
TEST(exr, one_channel_is_opaque_gray)
{
    const std::vector<uint8_t> file = exr_file(2, 1, PixelType::Float, { { "Y", { 0.25f, 3.0f } } });
    scene::Image image;
    std::string error;
    ASSERT_TRUE(importer::decode_exr(file.data(), file.size(), image, error));
    ASSERT_TRUE(image.source_channels == scene::SourceChannels::Gray);
    const std::array<float, 4> second = texel(image, 1);
    ASSERT_NEAR(second[0], 3.0, 0.0);
    ASSERT_NEAR(second[2], 3.0, 0.0);
    ASSERT_NEAR(second[3], 1.0, 0.0);
}

TEST(exr, corrupt_files_fail_with_a_message)
{
    const std::vector<uint8_t> file = exr_file(
        4, 4, PixelType::Float,
        { { "B", std::vector<float>(16, 1.0f) },
          { "G", std::vector<float>(16, 1.0f) },
          { "R", std::vector<float>(16, 1.0f) } }
    );
    scene::Image image;
    image.name = "kept";
    std::string error;

    // Cut inside the scanlines: the header parses, the pixels do not.
    std::vector<uint8_t> truncated(file.begin(), file.end() - 40);
    ASSERT_FALSE(importer::decode_image(truncated.data(), truncated.size(), image, error));
    ASSERT_TRUE(error.rfind("tinyexr: ", 0) == 0);
    ASSERT_TRUE(image.levels.empty());

    // Cut inside the header.
    error.clear();
    const std::vector<uint8_t> header(file.begin(), file.begin() + 30);
    ASSERT_FALSE(importer::decode_image(header.data(), header.size(), image, error));
    ASSERT_TRUE(error.rfind("tinyexr: ", 0) == 0);

    // A header claiming a million pixels square and no pixel data fails in tinyexr, before an image
    // of that size is allocated. A 32-bit size_t cannot hold the image at all.
    error.clear();
    const std::vector<uint8_t> empty =
        exr_header(1'000'000, 1'000'000, PixelType::Float, { { "B", {} }, { "G", {} }, { "R", {} } });
    ASSERT_FALSE(importer::decode_image(empty.data(), empty.size(), image, error));
    if constexpr (sizeof(size_t) >= 8)
    {
        ASSERT_TRUE(error.rfind("tinyexr: ", 0) == 0);
    }
    else
    {
        ASSERT_TRUE(error == "image too large");
    }

    // No R, G and B: rejected before tinyexr reads the pixels.
    error.clear();
    const std::vector<uint8_t> uv = exr_file(1, 1, PixelType::Float, { { "U", { 1.0f } }, { "V", { 1.0f } } });
    ASSERT_FALSE(importer::decode_image(uv.data(), uv.size(), image, error));
    ASSERT_TRUE(error == "EXR has no R, G and B channels");
    ASSERT_TRUE(image.levels.empty());
    ASSERT_TRUE(image.name == "kept");
}
