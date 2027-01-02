#include "tests/test.h"

#include "src/import/decode/exr.h"
#include "src/import/decode/image_decode.h"
#include "src/scene/image.h"

#include <algorithm>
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
        Uint = 0,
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

    // 5 by 3 half pixels at data window (-2, 3), in 2 by 2 tiles with mip levels, ZIP compressed. R is
    // x + 10 y, G is 100 more and B 200 more. Written by tinyexr 3.5.0; OpenEXR 3.5.5 reads the same.
    constexpr std::array<uint8_t, 673> TILED_MIPMAP = {
        0x76, 0x2f, 0x31, 0x01, 0x02, 0x02, 0x00, 0x00, 0x63, 0x68, 0x61, 0x6e, 0x6e, 0x65, 0x6c, 0x73, 0x00, 0x63,
        0x68, 0x6c, 0x69, 0x73, 0x74, 0x00, 0x37, 0x00, 0x00, 0x00, 0x42, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x47, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x52, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x63, 0x6f, 0x6d, 0x70, 0x72, 0x65, 0x73,
        0x73, 0x69, 0x6f, 0x6e, 0x00, 0x63, 0x6f, 0x6d, 0x70, 0x72, 0x65, 0x73, 0x73, 0x69, 0x6f, 0x6e, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x03, 0x64, 0x61, 0x74, 0x61, 0x57, 0x69, 0x6e, 0x64, 0x6f, 0x77, 0x00, 0x62, 0x6f, 0x78,
        0x32, 0x69, 0x00, 0x10, 0x00, 0x00, 0x00, 0xfe, 0xff, 0xff, 0xff, 0x03, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00,
        0x00, 0x05, 0x00, 0x00, 0x00, 0x64, 0x69, 0x73, 0x70, 0x6c, 0x61, 0x79, 0x57, 0x69, 0x6e, 0x64, 0x6f, 0x77,
        0x00, 0x62, 0x6f, 0x78, 0x32, 0x69, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x07, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x6c, 0x69, 0x6e, 0x65, 0x4f, 0x72, 0x64, 0x65, 0x72,
        0x00, 0x6c, 0x69, 0x6e, 0x65, 0x4f, 0x72, 0x64, 0x65, 0x72, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x70, 0x69,
        0x78, 0x65, 0x6c, 0x41, 0x73, 0x70, 0x65, 0x63, 0x74, 0x52, 0x61, 0x74, 0x69, 0x6f, 0x00, 0x66, 0x6c, 0x6f,
        0x61, 0x74, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x73, 0x63, 0x72, 0x65, 0x65, 0x6e, 0x57,
        0x69, 0x6e, 0x64, 0x6f, 0x77, 0x43, 0x65, 0x6e, 0x74, 0x65, 0x72, 0x00, 0x76, 0x32, 0x66, 0x00, 0x08, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x73, 0x63, 0x72, 0x65, 0x65, 0x6e, 0x57, 0x69,
        0x6e, 0x64, 0x6f, 0x77, 0x57, 0x69, 0x64, 0x74, 0x68, 0x00, 0x66, 0x6c, 0x6f, 0x61, 0x74, 0x00, 0x04, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x74, 0x69, 0x6c, 0x65, 0x73, 0x00, 0x74, 0x69, 0x6c, 0x65, 0x64, 0x65,
        0x73, 0x63, 0x00, 0x09, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x95,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc1, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xed, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x0d, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2d, 0x02, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x4d, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x67, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x87, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x40, 0x5a, 0x48, 0x5a, 0x40, 0x56, 0x50,
        0x56, 0x00, 0x00, 0x00, 0x3c, 0x90, 0x5a, 0x98, 0x5a, 0xe0, 0x56, 0xf0, 0x56, 0x00, 0x49, 0x80, 0x49, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00,
        0x00, 0x50, 0x5a, 0x58, 0x5a, 0x60, 0x56, 0x70, 0x56, 0x00, 0x40, 0x00, 0x42, 0xa0, 0x5a, 0xa8, 0x5a, 0x00,
        0x57, 0x10, 0x57, 0x00, 0x4a, 0x80, 0x4a, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x60, 0x5a, 0x80, 0x56, 0x00, 0x44, 0xb0, 0x5a, 0x20,
        0x57, 0x00, 0x4b, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x0c, 0x00, 0x00, 0x00, 0xe0, 0x5a, 0xe8, 0x5a, 0x80, 0x57, 0x90, 0x57, 0x00, 0x4d, 0x40, 0x4d, 0x01,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00,
        0x00, 0xf0, 0x5a, 0xf8, 0x5a, 0xa0, 0x57, 0xb0, 0x57, 0x80, 0x4d, 0xc0, 0x4d, 0x02, 0x00, 0x00, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x5b, 0xc0,
        0x57, 0x00, 0x4e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
        0x00, 0x0c, 0x00, 0x00, 0x00, 0x94, 0x5a, 0xa8, 0x5a, 0xe8, 0x56, 0x10, 0x57, 0x40, 0x49, 0x80, 0x4a, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00,
        0x00, 0x9e, 0x5a, 0xfc, 0x56, 0xe0, 0x49
    };

    // Writes `value` over the 4 bytes that start `offset` bytes after `text` and its zero byte.
    void patch_after(std::vector<uint8_t> &file, const std::string &text, size_t offset, uint32_t value)
    {
        const auto *first = reinterpret_cast<const uint8_t *>(text.c_str());
        const auto found = std::search(file.begin(), file.end(), first, first + text.size() + 1);
        const auto at = static_cast<size_t>(found - file.begin()) + text.size() + 1 + offset;
        for (size_t i = 0; i < 4; ++i)
        {
            file.at(at + i) = static_cast<uint8_t>(value >> (8 * i));
        }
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

// Level 0 alone is read, and its tiles land by their place in the data window.
TEST(exr, tiled_mipmap_with_an_offset_window)
{
    scene::Image image;
    std::string error;
    ASSERT_TRUE(importer::decode_exr(TILED_MIPMAP.data(), TILED_MIPMAP.size(), image, error));
    ASSERT_TRUE(image.source_channels == scene::SourceChannels::RGB);
    ASSERT_EQ(image.levels.size(), size_t{ 1 });
    ASSERT_EQ(image.levels[0].width, 5u);
    ASSERT_EQ(image.levels[0].height, 3u);
    for (size_t i = 0; i < 15; ++i)
    {
        const std::array<float, 4> got = texel(image, i);
        const size_t row = i / 5;
        const auto red = static_cast<float>((i % 5) + (10 * row));
        ASSERT_NEAR(got[0], red, 0.0);
        ASSERT_NEAR(got[1], red + 100.0f, 0.0);
        ASSERT_NEAR(got[2], red + 200.0f, 0.0);
        ASSERT_NEAR(got[3], 1.0, 0.0);
    }
}

TEST(exr, unsupported_files_name_the_reason)
{
    const std::vector<Channel> rgb = { { "B", { 1.0f, 1.0f } }, { "G", { 1.0f, 1.0f } }, { "R", { 1.0f, 1.0f } } };
    scene::Image image;
    std::string error;

    std::vector<uint8_t> dwaa = exr_file(2, 1, PixelType::Half, rgb);
    const std::string compression("compression\0compression\0\1\0\0", 27);
    const auto found = std::ranges::search(dwaa, compression);
    ASSERT_FALSE(found.empty());
    *(found.begin() + 28) = 8;
    ASSERT_FALSE(importer::decode_exr(dwaa.data(), dwaa.size(), image, error));
    ASSERT_TRUE(error == "EXR compression DWAA is not supported");

    const std::vector<uint8_t> integers = exr_file(2, 1, PixelType::Uint, rgb);
    ASSERT_FALSE(importer::decode_exr(integers.data(), integers.size(), image, error));
    ASSERT_TRUE(error == "EXR channel R is UINT; only half and float channels decode");

    // The x sampling follows the channel's type, pLinear and reserved bytes.
    std::vector<uint8_t> subsampled = exr_file(2, 1, PixelType::Half, rgb);
    patch_after(subsampled, "G", 8, 2);
    ASSERT_FALSE(importer::decode_exr(subsampled.data(), subsampled.size(), image, error));
    ASSERT_TRUE(error == "EXR channel G is subsampled");
    ASSERT_TRUE(image.levels.empty());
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

    // A header claiming a million pixels square and no pixel data fails before an image of that size
    // is allocated.
    error.clear();
    const std::vector<uint8_t> empty =
        exr_header(1'000'000, 1'000'000, PixelType::Float, { { "B", {} }, { "G", {} }, { "R", {} } });
    ASSERT_FALSE(importer::decode_image(empty.data(), empty.size(), image, error));
    ASSERT_TRUE(error.rfind("tinyexr: ", 0) == 0);

    // No R, G and B: rejected before tinyexr reads the pixels.
    error.clear();
    const std::vector<uint8_t> uv = exr_file(1, 1, PixelType::Float, { { "U", { 1.0f } }, { "V", { 1.0f } } });
    ASSERT_FALSE(importer::decode_image(uv.data(), uv.size(), image, error));
    ASSERT_TRUE(error == "EXR has no R, G and B channels");
    ASSERT_TRUE(image.levels.empty());
    ASSERT_TRUE(image.name == "kept");
}
