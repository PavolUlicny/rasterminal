#include "tests/test.h"
#include "src/import/decode/dds.h"
#include "src/import/decode/bc_blocks.h"
#include "src/import/decode/image_decode.h"
#include "src/import/byte_reader.h"
#include "bcdec.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace
{
    constexpr uint8_t kBc1Four[] = { 0x00, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4 };
    constexpr uint8_t kBc1Three[] = { 0x1F, 0x00, 0x00, 0xF8, 0xE4, 0xE4, 0xE4, 0xE4 };
    constexpr uint8_t kBc2[] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE,
                                 0xE0, 0x07, 0x00, 0x00, 0xE4, 0xE4, 0xE4, 0xE4 };
    constexpr uint8_t kBc3C0LtC1[] = { 0xFF, 0x00, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA,
                                       0x1F, 0x00, 0x00, 0xF8, 0xE4, 0xE4, 0xE4, 0xE4 };
    constexpr uint8_t kBc3C0EqC1[] = { 0x0A, 0xC8, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA,
                                       0xEF, 0x7B, 0xEF, 0x7B, 0xE4, 0xE4, 0xE4, 0xE4 };
    constexpr uint8_t kBc4[] = { 0xFF, 0x00, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA };
    constexpr uint8_t kBc5[] = { 0xFF, 0x00, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA,
                                 0x00, 0xFF, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA };
    constexpr uint8_t kBc7Mode6[] = { 0x40, 0xA5, 0x3C, 0x96, 0x5A, 0xC3, 0x0F, 0xF0,
                                      0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF1 };
    constexpr uint8_t kBc6hMode11[] = { 0xE3, 0x7F, 0x00, 0x01, 0x00, 0xE0, 0x7F, 0x80,
                                        0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE };

    constexpr uint8_t kBc1FourTexels[] = {
        255, 0,   0,   255, 0,   0,   255, 255, 170, 0,   85,  255, 85,  0,   170, 255, 255, 0,   0,   255, 0,  0,
        255, 255, 170, 0,   85,  255, 85,  0,   170, 255, 255, 0,   0,   255, 0,   0,   255, 255, 170, 0,   85, 255,
        85,  0,   170, 255, 255, 0,   0,   255, 0,   0,   255, 255, 170, 0,   85,  255, 85,  0,   170, 255,
    };

    constexpr uint8_t kBc1ThreeTexels[] = {
        0, 0,   255, 255, 255, 0,   0,   255, 128, 0, 128, 255, 0,   0,   0,   0,   0, 0,   255, 255, 255, 0,
        0, 255, 128, 0,   128, 255, 0,   0,   0,   0, 0,   0,   255, 255, 255, 0,   0, 255, 128, 0,   128, 255,
        0, 0,   0,   0,   0,   0,   255, 255, 255, 0, 0,   255, 128, 0,   128, 255, 0, 0,   0,   0,
    };

    constexpr uint8_t kBc2Texels[] = {
        0, 255, 0, 0,   0, 0,   0, 17,  0, 170, 0, 34,  0, 85,  0, 51,  0, 255, 0, 68,  0, 0,
        0, 85,  0, 170, 0, 102, 0, 85,  0, 119, 0, 255, 0, 136, 0, 0,   0, 153, 0, 170, 0, 170,
        0, 85,  0, 187, 0, 255, 0, 204, 0, 0,   0, 221, 0, 170, 0, 238, 0, 85,  0, 255,
    };

    constexpr uint8_t kBc3C0LtC1Texels[] = {
        0,   0,   255, 255, 255, 0,  0,   0,   85,  0,  170, 218, 170, 0,   85,  182, 0,   0, 255, 145, 255, 0,
        0,   109, 85,  0,   170, 72, 170, 0,   85,  36, 0,   0,   255, 255, 255, 0,   0,   0, 85,  0,   170, 218,
        170, 0,   85,  182, 0,   0,  255, 145, 255, 0,  0,   109, 85,  0,   170, 72,  170, 0, 85,  36,
    };

    constexpr uint8_t kBc3C0EqC1Texels[] = {
        123, 125, 123, 10,  123, 125, 123, 200, 123, 125, 123, 48,  123, 125, 123, 86,  123, 125, 123, 124, 123, 125,
        123, 162, 123, 125, 123, 0,   123, 125, 123, 255, 123, 125, 123, 10,  123, 125, 123, 200, 123, 125, 123, 48,
        123, 125, 123, 86,  123, 125, 123, 124, 123, 125, 123, 162, 123, 125, 123, 0,   123, 125, 123, 255,
    };

    constexpr uint8_t kBc4Texels[] = {
        255, 0, 219, 182, 146, 109, 73, 36, 255, 0, 219, 182, 146, 109, 73, 36,
    };

    constexpr uint8_t kBc5Texels[] = {
        255, 0, 0, 255, 219, 51, 182, 102, 146, 153, 109, 204, 73, 0, 36, 255,
        255, 0, 0, 255, 219, 51, 182, 102, 146, 153, 109, 204, 73, 0, 36, 255,
    };

    constexpr uint8_t kBc7Texels[] = {
        154, 98, 216, 28,  154, 98,  216, 28,  170, 94,  217, 71,  165, 96,  217, 57, 181, 92,  219, 100, 175, 93,
        218, 84, 191, 90,  220, 126, 186, 91,  219, 113, 202, 88,  221, 155, 196, 89, 220, 139, 212, 85,  222, 182,
        207, 87, 222, 168, 223, 83,  223, 211, 217, 84,  223, 195, 154, 98,  216, 28, 228, 82,  224, 224,
    };

    constexpr float kBc6hTexels[16][3] = {
        { 0x1.ffcp+15, 0x1.83cp+0, 0x0p+0 },      { 0x1.0fcp+14, 0x1.7b8p+1, 0x1.fp-16 },
        { 0x1.a3cp+11, 0x1.b14p+2, 0x1.178p-14 }, { 0x1.b3cp+9, 0x1.a9p+3, 0x1.93cp-14 },
        { 0x1.c3cp+7, 0x1.a0cp+4, 0x1.1p-13 },    { 0x1.d3cp+5, 0x1.988p+5, 0x1.8c4p-13 },
        { 0x1.67cp+3, 0x1.ce4p+6, 0x1.278p-12 },  { 0x1.77cp+1, 0x1.c6p+7, 0x1.a3cp-12 },
        { 0x1.88p-1, 0x1.bd8p+8, 0x1.2p-11 },     { 0x1.98p-3, 0x1.b54p+9, 0x1.9c4p-11 },
        { 0x1.2cp-5, 0x1.ebp+10, 0x1.378p-10 },   { 0x1.3cp-7, 0x1.e2cp+11, 0x1.b3cp-10 },
        { 0x1.4cp-9, 0x1.da8p+12, 0x1.3p-9 },     { 0x1.5cp-11, 0x1.d24p+13, 0x1.ac4p-9 },
        { 0x1.fp-14, 0x1.08p+15, 0x1.478p-8 },    { 0x0p+0, 0x1.ffcp+15, 0x1.c3cp-8 },
    };

    constexpr uint32_t fourcc(char a, char b, char c, char d)
    {
        return static_cast<uint32_t>(static_cast<uint8_t>(a)) | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8U) |
               (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16U) |
               (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24U);
    }

    void put_u8(std::vector<uint8_t> &out, uint32_t value)
    {
        out.push_back(static_cast<uint8_t>(value));
    }

    void put_u16(std::vector<uint8_t> &out, uint32_t value)
    {
        put_u8(out, value & 0xFFU);
        put_u8(out, (value >> 8U) & 0xFFU);
    }

    void put_u32(std::vector<uint8_t> &out, uint32_t value)
    {
        put_u16(out, value & 0xFFFFU);
        put_u16(out, value >> 16U);
    }

    void put_f32(std::vector<uint8_t> &out, float value)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        put_u32(out, bits);
    }

    struct DdsFile
    {
        uint32_t width = 4;
        uint32_t height = 4;
        uint32_t mip_count = 0;
        uint32_t pf_flags = 0;
        uint32_t fourcc_value = 0;
        uint32_t bits = 0;
        uint32_t r_mask = 0;
        uint32_t g_mask = 0;
        uint32_t b_mask = 0;
        uint32_t a_mask = 0;
        uint32_t caps2 = 0;
        uint32_t depth = 0;
        uint32_t dxgi = 0;
        uint32_t dimension = 3;
        uint32_t misc = 0;
        uint32_t array_size = 1;
        uint32_t header_size = 124;
        uint32_t pf_size = 32;
        uint32_t flags = 0;
        uint32_t caps = 0;
        uint32_t pitch = 0;
        uint32_t misc2 = 0;
        std::vector<uint8_t> payload;
    };

    std::vector<uint8_t> make_dds(const DdsFile &file)
    {
        const bool has_mips = file.mip_count > 1;
        const uint32_t flags =
            file.flags != 0 ? file.flags : (0x1U | 0x2U | 0x4U | 0x1000U | (has_mips ? 0x20000U : 0U));
        const uint32_t caps = file.caps != 0 ? file.caps : (0x1000U | (has_mips ? 0x400008U : 0U));
        std::vector<uint8_t> out;
        out.reserve(128 + 20 + file.payload.size());
        put_u8(out, 'D');
        put_u8(out, 'D');
        put_u8(out, 'S');
        put_u8(out, ' ');
        put_u32(out, file.header_size);
        put_u32(out, flags);
        put_u32(out, file.height);
        put_u32(out, file.width);
        put_u32(out, file.pitch);
        put_u32(out, file.depth);
        put_u32(out, file.mip_count);
        for (uint32_t i = 0; i < 11; i++)
        {
            put_u32(out, 0);
        }
        put_u32(out, file.pf_size);
        put_u32(out, file.pf_flags);
        put_u32(out, file.fourcc_value);
        put_u32(out, file.bits);
        put_u32(out, file.r_mask);
        put_u32(out, file.g_mask);
        put_u32(out, file.b_mask);
        put_u32(out, file.a_mask);
        put_u32(out, caps);
        put_u32(out, file.caps2);
        put_u32(out, 0);
        put_u32(out, 0);
        put_u32(out, 0);
        if (file.fourcc_value == fourcc('D', 'X', '1', '0'))
        {
            put_u32(out, file.dxgi);
            put_u32(out, file.dimension);
            put_u32(out, file.misc);
            put_u32(out, file.array_size);
            put_u32(out, file.misc2);
        }
        out.insert(out.end(), file.payload.begin(), file.payload.end());
        return out;
    }

    DdsFile dx10_file(uint32_t dxgi, uint32_t width, uint32_t height, std::vector<uint8_t> payload)
    {
        DdsFile file;
        file.width = width;
        file.height = height;
        file.pf_flags = 0x4;
        file.fourcc_value = fourcc('D', 'X', '1', '0');
        file.dxgi = dxgi;
        file.payload = std::move(payload);
        return file;
    }

    scene::Image decode_dds_data(const uint8_t *data, size_t size)
    {
        scene::Image image;
        std::string error;
        ASSERT_TRUE(importer::decode_dds(data, size, image, error));
        ASSERT_TRUE(error.empty());
        return image;
    }

    scene::Image decode_dds_image(const std::vector<uint8_t> &file)
    {
        return decode_dds_data(file.data(), file.size());
    }

    bool same_levels(const std::vector<scene::ImageLevel> &a, const std::vector<scene::ImageLevel> &b)
    {
        if (a.size() != b.size())
        {
            return false;
        }
        for (size_t i = 0; i < a.size(); i++)
        {
            if (a[i].width != b[i].width || a[i].height != b[i].height || a[i].pixels != b[i].pixels)
            {
                return false;
            }
        }
        return true;
    }

    bool same_image(const scene::Image &a, const scene::Image &b)
    {
        return a.format == b.format && same_levels(a.levels, b.levels);
    }

    uint8_t px8(const scene::ImageLevel &level, size_t x, size_t y, size_t c)
    {
        const size_t index = (((y * level.width) + x) * 4) + c;
        return level.pixels[index];
    }

    uint16_t px16(const scene::ImageLevel &level, size_t component)
    {
        uint16_t value = 0;
        std::memcpy(&value, level.pixels.data() + (component * sizeof(value)), sizeof(value));
        return value;
    }

    float px32f(const scene::ImageLevel &level, size_t component)
    {
        float value = 0.0f;
        std::memcpy(&value, level.pixels.data() + (component * sizeof(value)), sizeof(value));
        return value;
    }

    uint32_t float_bits(float value)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    void expect_dds_failure(const uint8_t *data, size_t size, const std::string &expected)
    {
        const std::vector<uint8_t> sentinel = { 1, 2, 3, 4, 5, 6, 7, 8 };
        scene::Image image;
        image.format = scene::PixelFormat::RGBA16;
        image.levels.push_back(scene::ImageLevel{ 1, 1, sentinel });

        std::string error;
        ASSERT_FALSE(importer::decode_dds(data, size, image, error));
        if (error != expected)
        {
            ASSERT_FAIL("error \"" + error + "\", expected \"" + expected + "\"");
        }
        ASSERT_EQ(image.format, scene::PixelFormat::RGBA16);
        ASSERT_EQ(image.levels.size(), size_t{ 1 });
        ASSERT_EQ(image.levels[0].width, 1u);
        ASSERT_EQ(image.levels[0].height, 1u);
        ASSERT_TRUE(image.levels[0].pixels == sentinel);
    }

    void expect_dds_failure(const std::vector<uint8_t> &file, const std::string &expected)
    {
        expect_dds_failure(file.data(), file.size(), expected);
    }

    uint64_t xorshift64(uint64_t &state)
    {
        state ^= state << 13U;
        state ^= state >> 7U;
        state ^= state << 17U;
        return state;
    }

    void store_u16(uint8_t *p, uint32_t value)
    {
        p[0] = static_cast<uint8_t>(value & 0xFFU);
        p[1] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
    }

    void set_color_endpoints(uint8_t *block, size_t offset, uint64_t &state, uint32_t mode)
    {
        auto c0 = static_cast<uint32_t>(xorshift64(state) & 0xFFFFU);
        auto c1 = static_cast<uint32_t>(xorshift64(state) & 0xFFFFU);
        if (mode == 0)
        {
            c1 = c0;
        }
        else if (mode == 1)
        {
            c0 &= 0x7FFFU;
            c1 = (c1 & 0x7FFFU) | 0x8000U;
        }
        store_u16(block + offset, c0);
        store_u16(block + offset + 2, c1);
    }

    std::vector<uint8_t> bc1_mip_file()
    {
        DdsFile file;
        file.width = 8;
        file.height = 8;
        file.mip_count = 4;
        file.pf_flags = 0x4;
        file.fourcc_value = fourcc('D', 'X', 'T', '1');
        for (uint32_t i = 0; i < 7; i++)
        {
            file.payload.insert(file.payload.end(), kBc1Four, kBc1Four + sizeof(kBc1Four));
        }
        return make_dds(file);
    }
} // namespace

TEST(dds, block_decoders_match_reference_bytes)
{
    uint8_t texels[64];
    importer::bc::decode_bc1(kBc1Four, texels);
    ASSERT_TRUE(std::memcmp(texels, kBc1FourTexels, sizeof(texels)) == 0);
    importer::bc::decode_bc1(kBc1Three, texels);
    ASSERT_TRUE(std::memcmp(texels, kBc1ThreeTexels, sizeof(texels)) == 0);
    importer::bc::decode_bc2(kBc2, texels);
    ASSERT_TRUE(std::memcmp(texels, kBc2Texels, sizeof(texels)) == 0);
    importer::bc::decode_bc3(kBc3C0LtC1, texels);
    ASSERT_TRUE(std::memcmp(texels, kBc3C0LtC1Texels, sizeof(texels)) == 0);
    importer::bc::decode_bc3(kBc3C0EqC1, texels);
    ASSERT_TRUE(std::memcmp(texels, kBc3C0EqC1Texels, sizeof(texels)) == 0);
}

TEST(dds, block_decoders_match_bcdec_on_little_endian)
{
    // bcdec's own BC1 to BC3 output is host-order and only correct on little-endian hosts.
    if (importer::HOST_ORDER != importer::ByteOrder::Little)
    {
        return;
    }

    uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (uint32_t iteration = 0; iteration < 20000; iteration++)
    {
        uint8_t block[16];
        for (auto &byte : block)
        {
            byte = static_cast<uint8_t>(xorshift64(state) >> 56U);
        }
        const uint32_t endpoint_mode = iteration % 4U;
        set_color_endpoints(block, 0, state, endpoint_mode);
        set_color_endpoints(block, 8, state, endpoint_mode);

        uint8_t ours[64];
        alignas(4) uint32_t reference[16];
        importer::bc::decode_bc1(block, ours);
        bcdec_bc1(block, reference, 16);
        ASSERT_TRUE(std::memcmp(ours, reference, sizeof(ours)) == 0);
        importer::bc::decode_bc2(block, ours);
        bcdec_bc2(block, reference, 16);
        ASSERT_TRUE(std::memcmp(ours, reference, sizeof(ours)) == 0);
        importer::bc::decode_bc3(block, ours);
        bcdec_bc3(block, reference, 16);
        ASSERT_TRUE(std::memcmp(ours, reference, sizeof(ours)) == 0);
    }

    const uint8_t equal_alpha_blocks[2][16] = {
        { 0x40, 0x40, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA, 0x1F, 0x00, 0x00, 0xF8, 0xE4, 0xE4, 0xE4, 0xE4 },
        { 0x00, 0x00, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA, 0xEF, 0x7B, 0xEF, 0x7B, 0xE4, 0xE4, 0xE4, 0xE4 },
    };
    for (const auto &block : equal_alpha_blocks)
    {
        uint8_t ours[64];
        alignas(4) uint32_t reference[16];
        importer::bc::decode_bc3(block, ours);
        bcdec_bc3(block, reference, 16);
        ASSERT_TRUE(std::memcmp(ours, reference, sizeof(ours)) == 0);
    }
}

TEST(dds, bc1_with_mips)
{
    const scene::Image image = decode_dds_image(bc1_mip_file());
    ASSERT_EQ(image.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(image.levels.size(), size_t{ 4 });

    const uint32_t widths[] = { 8, 4, 2, 1 };
    const size_t sizes[] = { 256, 64, 16, 4 };
    for (size_t i = 0; i < 4; i++)
    {
        ASSERT_EQ(image.levels[i].width, widths[i]);
        ASSERT_EQ(image.levels[i].height, widths[i]);
        ASSERT_EQ(image.levels[i].pixels.size(), sizes[i]);
    }
    // Column 6 is column 2 of the block at x = 4, and the third row selects 170, 0, 85.
    ASSERT_EQ(px8(image.levels[0], 6, 2, 0), 170);
    ASSERT_EQ(px8(image.levels[0], 6, 2, 1), 0);
    ASSERT_EQ(px8(image.levels[0], 6, 2, 2), 85);
    ASSERT_EQ(px8(image.levels[0], 6, 2, 3), 255);
    ASSERT_EQ(px8(image.levels[3], 0, 0, 0), 255);
    ASSERT_EQ(px8(image.levels[3], 0, 0, 1), 0);
    ASSERT_EQ(px8(image.levels[3], 0, 0, 2), 0);
    ASSERT_EQ(px8(image.levels[3], 0, 0, 3), 255);
}

// Writers fill dwMipMapCount and store the mips without DDSD_MIPMAPCOUNT (0x20000); the
// count is read as long as the data holds every level, and a file with only the top level's
// data has one level.
TEST(dds, mips_without_the_count_flag)
{
    DdsFile file;
    file.width = 8;
    file.height = 8;
    file.mip_count = 4;
    file.flags = 0x1 | 0x2 | 0x4 | 0x1000;
    file.pf_flags = 0x4;
    file.fourcc_value = fourcc('D', 'X', 'T', '1');
    for (uint32_t i = 0; i < 7; i++)
    {
        file.payload.insert(file.payload.end(), kBc1Four, kBc1Four + sizeof(kBc1Four));
    }
    ASSERT_EQ(decode_dds_image(make_dds(file)).levels.size(), size_t{ 4 });

    file.payload.resize(4 * sizeof(kBc1Four));
    ASSERT_EQ(decode_dds_image(make_dds(file)).levels.size(), size_t{ 1 });

    file.mip_count = 9;
    ASSERT_EQ(decode_dds_image(make_dds(file)).levels.size(), size_t{ 1 });
}

// On 32-bit hosts a 16384 x 8192 BC6H level decodes to 2 GiB of floats, past the largest
// vector; the 128 MiB file must fail cleanly. 64-bit hosts can hold it.
TEST(dds, level_past_the_vector_limit_fails_cleanly)
{
    if (sizeof(size_t) > 4)
    {
        SKIP("a 64-bit host can hold the level");
    }
    DdsFile file = dx10_file(95, 16384, 8192, std::vector<uint8_t>(size_t{ 16384 } * 8192, uint8_t{ 0 }));
    const std::vector<uint8_t> bytes = make_dds(file);
    scene::Image image;
    std::string error;
    ASSERT_FALSE(importer::decode_dds(bytes.data(), bytes.size(), image, error));
    ASSERT_TRUE(error == "DDS level too large");
}

TEST(dds, partial_edge_blocks)
{
    DdsFile file;
    file.width = 5;
    file.height = 3;
    file.pf_flags = 0x4;
    file.fourcc_value = fourcc('D', 'X', 'T', '5');
    file.payload.insert(file.payload.end(), kBc3C0LtC1, kBc3C0LtC1 + sizeof(kBc3C0LtC1));
    file.payload.insert(file.payload.end(), kBc3C0EqC1, kBc3C0EqC1 + sizeof(kBc3C0EqC1));
    const scene::Image image = decode_dds_image(make_dds(file));
    ASSERT_EQ(image.levels.size(), size_t{ 1 });
    const scene::ImageLevel &level = image.levels[0];
    ASSERT_EQ(level.width, 5u);
    ASSERT_EQ(level.height, 3u);
    ASSERT_EQ(level.pixels.size(), size_t{ 60 });

    // The right edge exposes the second block at (4, 0) and the first block's clipped column at (3, 2).
    ASSERT_EQ(px8(level, 4, 0, 0), 123);
    ASSERT_EQ(px8(level, 4, 0, 1), 125);
    ASSERT_EQ(px8(level, 4, 0, 2), 123);
    ASSERT_EQ(px8(level, 4, 0, 3), 10);
    ASSERT_EQ(px8(level, 3, 2, 0), 170);
    ASSERT_EQ(px8(level, 3, 2, 1), 0);
    ASSERT_EQ(px8(level, 3, 2, 2), 85);
    ASSERT_EQ(px8(level, 3, 2, 3), 182);
    ASSERT_EQ(px8(level, 0, 2, 0), 0);
    ASSERT_EQ(px8(level, 0, 2, 1), 0);
    ASSERT_EQ(px8(level, 0, 2, 2), 255);
    ASSERT_EQ(px8(level, 0, 2, 3), 255);
}

TEST(dds, bc4_and_bc5_unsigned)
{
    DdsFile bc4_file;
    bc4_file.pf_flags = 0x4;
    bc4_file.fourcc_value = fourcc('A', 'T', 'I', '1');
    bc4_file.payload.assign(kBc4, kBc4 + sizeof(kBc4));
    const scene::Image bc4_image = decode_dds_image(make_dds(bc4_file));
    ASSERT_EQ(bc4_image.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(bc4_image.levels.size(), size_t{ 1 });
    for (uint32_t i = 0; i < 16; i++)
    {
        ASSERT_EQ(px8(bc4_image.levels[0], i % 4, i / 4, 0), kBc4Texels[i]);
        ASSERT_EQ(px8(bc4_image.levels[0], i % 4, i / 4, 1), 0);
        ASSERT_EQ(px8(bc4_image.levels[0], i % 4, i / 4, 2), 0);
        ASSERT_EQ(px8(bc4_image.levels[0], i % 4, i / 4, 3), 255);
    }

    DdsFile bc5_file = dx10_file(83, 4, 4, std::vector<uint8_t>(kBc5, kBc5 + sizeof(kBc5)));
    const scene::Image bc5_image = decode_dds_image(make_dds(bc5_file));
    ASSERT_EQ(bc5_image.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(bc5_image.levels.size(), size_t{ 1 });
    for (size_t i = 0; i < 16; i++)
    {
        ASSERT_EQ(px8(bc5_image.levels[0], i % 4, i / 4, 0), kBc5Texels[i * 2]);
        ASSERT_EQ(px8(bc5_image.levels[0], i % 4, i / 4, 1), kBc5Texels[(i * 2) + 1]);
        ASSERT_EQ(px8(bc5_image.levels[0], i % 4, i / 4, 2), 0);
        ASSERT_EQ(px8(bc5_image.levels[0], i % 4, i / 4, 3), 255);
    }

    DdsFile bc4u_file = bc4_file;
    bc4u_file.fourcc_value = fourcc('B', 'C', '4', 'U');
    ASSERT_TRUE(same_image(decode_dds_image(make_dds(bc4u_file)), bc4_image));

    DdsFile ati2_file;
    ati2_file.pf_flags = 0x4;
    ati2_file.fourcc_value = fourcc('A', 'T', 'I', '2');
    ati2_file.payload = std::vector<uint8_t>(kBc5, kBc5 + sizeof(kBc5));
    ASSERT_TRUE(same_image(decode_dds_image(make_dds(ati2_file)), bc5_image));
}

TEST(dds, bc4_signed_maps_to_unorm)
{
    DdsFile file;
    file.pf_flags = 0x4;
    file.fourcc_value = fourcc('B', 'C', '4', 'S');
    file.payload.assign(kBc4, kBc4 + sizeof(kBc4));
    const scene::Image image = decode_dds_image(make_dds(file));
    ASSERT_EQ(image.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(image.levels.size(), size_t{ 1 });

    alignas(4) float values[16];
    bcdec_bc4_float(kBc4, values, 4, 1);
    for (uint32_t i = 0; i < 16; i++)
    {
        const long scaled = std::lround(((values[i] * 0.5f) + 0.5f) * 255.0f);
        const long clamped = scaled < 0 ? 0 : (scaled > 255 ? 255 : scaled);
        ASSERT_EQ(px8(image.levels[0], i % 4, i / 4, 0), static_cast<uint8_t>(clamped));
        ASSERT_EQ(px8(image.levels[0], i % 4, i / 4, 1), 0);
        ASSERT_EQ(px8(image.levels[0], i % 4, i / 4, 2), 0);
        ASSERT_EQ(px8(image.levels[0], i % 4, i / 4, 3), 255);
    }
}

TEST(dds, bc7_and_bc6h)
{
    DdsFile bc7_file = dx10_file(98, 4, 4, std::vector<uint8_t>(kBc7Mode6, kBc7Mode6 + sizeof(kBc7Mode6)));
    const scene::Image bc7_image = decode_dds_image(make_dds(bc7_file));
    ASSERT_EQ(bc7_image.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(bc7_image.levels.size(), size_t{ 1 });
    ASSERT_TRUE(std::memcmp(bc7_image.levels[0].pixels.data(), kBc7Texels, sizeof(kBc7Texels)) == 0);

    DdsFile bc6h_file = dx10_file(95, 4, 4, std::vector<uint8_t>(kBc6hMode11, kBc6hMode11 + sizeof(kBc6hMode11)));
    const scene::Image bc6h_image = decode_dds_image(make_dds(bc6h_file));
    ASSERT_EQ(bc6h_image.format, scene::PixelFormat::RGBA32F);
    ASSERT_EQ(bc6h_image.levels.size(), size_t{ 1 });
    for (size_t i = 0; i < 16; i++)
    {
        ASSERT_EQ(float_bits(px32f(bc6h_image.levels[0], i * 4)), float_bits(kBc6hTexels[i][0]));
        ASSERT_EQ(float_bits(px32f(bc6h_image.levels[0], (i * 4) + 1)), float_bits(kBc6hTexels[i][1]));
        ASSERT_EQ(float_bits(px32f(bc6h_image.levels[0], (i * 4) + 2)), float_bits(kBc6hTexels[i][2]));
        ASSERT_EQ(float_bits(px32f(bc6h_image.levels[0], (i * 4) + 3)), float_bits(1.0f));
    }
}

TEST(dds, uncompressed_formats)
{
    {
        DdsFile file;
        file.width = 2;
        file.height = 1;
        file.pf_flags = 0x40 | 0x1;
        file.bits = 32;
        file.r_mask = 0x00FF0000;
        file.g_mask = 0x0000FF00;
        file.b_mask = 0x000000FF;
        file.a_mask = 0xFF000000;
        file.payload = { 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80 };
        const scene::Image image = decode_dds_image(make_dds(file));
        ASSERT_EQ(image.format, scene::PixelFormat::RGBA8);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 0), 0x30);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 1), 0x20);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 2), 0x10);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 3), 0x40);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 0), 0x70);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 1), 0x60);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 2), 0x50);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 3), 0x80);
    }
    {
        DdsFile file;
        file.width = 2;
        file.height = 1;
        file.pf_flags = 0x40;
        file.bits = 16;
        file.r_mask = 0xF800;
        file.g_mask = 0x07E0;
        file.b_mask = 0x001F;
        file.payload = { 0x00, 0xF8, 0xE0, 0x07 };
        const scene::Image image = decode_dds_image(make_dds(file));
        ASSERT_EQ(px8(image.levels[0], 0, 0, 0), 255);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 1), 0);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 2), 0);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 3), 255);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 0), 0);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 1), 255);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 2), 0);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 3), 255);
    }
    {
        DdsFile file;
        file.width = 2;
        file.height = 1;
        file.pf_flags = 0x20000;
        file.bits = 8;
        file.r_mask = 0xFF;
        file.payload = { 0x40, 0xC0 };
        const scene::Image image = decode_dds_image(make_dds(file));
        const uint8_t expected[] = { 64, 64, 64, 255, 192, 192, 192, 255 };
        ASSERT_EQ(px8(image.levels[0], 0, 0, 0), expected[0]);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 1), expected[1]);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 2), expected[2]);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 3), expected[3]);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 0), expected[4]);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 1), expected[5]);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 2), expected[6]);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 3), expected[7]);
    }
    {
        DdsFile file;
        file.width = 2;
        file.height = 1;
        file.pf_flags = 0x40;
        file.bits = 24;
        file.r_mask = 0xFF0000;
        file.g_mask = 0x00FF00;
        file.b_mask = 0x0000FF;
        file.payload = { 0x01, 0x02, 0x03, 0x04, 0x05, 0x06 };
        const scene::Image image = decode_dds_image(make_dds(file));
        ASSERT_EQ(px8(image.levels[0], 0, 0, 0), 3);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 1), 2);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 2), 1);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 3), 255);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 0), 6);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 1), 5);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 2), 4);
        ASSERT_EQ(px8(image.levels[0], 1, 0, 3), 255);
    }
    {
        DdsFile file = dx10_file(28, 2, 1, { 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08 });
        const scene::Image image = decode_dds_image(make_dds(file));
        for (uint32_t i = 0; i < 8; i++)
        {
            ASSERT_EQ(px8(image.levels[0], i / 4, 0, i % 4), i + 1);
        }
    }
    {
        DdsFile file = dx10_file(87, 1, 1, { 0x01, 0x02, 0x03, 0x04 });
        const scene::Image image = decode_dds_image(make_dds(file));
        ASSERT_EQ(px8(image.levels[0], 0, 0, 0), 3);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 1), 2);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 2), 1);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 3), 4);
    }
    {
        DdsFile file = dx10_file(88, 1, 1, { 0x01, 0x02, 0x03, 0x04 });
        const scene::Image image = decode_dds_image(make_dds(file));
        ASSERT_EQ(px8(image.levels[0], 0, 0, 0), 3);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 1), 2);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 2), 1);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 3), 255);
    }
    {
        std::vector<uint8_t> payload;
        put_u16(payload, 0x3C00);
        put_u16(payload, 0xC000);
        put_u16(payload, 0x3800);
        put_u16(payload, 0x7BFF);
        put_u16(payload, 0x0001);
        put_u16(payload, 0x8000);
        put_u16(payload, 0x7C00);
        put_u16(payload, 0x0000);
        DdsFile file = dx10_file(10, 2, 1, std::move(payload));
        const scene::Image image = decode_dds_image(make_dds(file));
        ASSERT_EQ(image.format, scene::PixelFormat::RGBA32F);
        const float expected[] = { 1.0f, -2.0f, 0.5f, 65504.0f, 0x1p-24f, -0.0f, std::numeric_limits<float>::infinity(),
                                   0.0f };
        for (size_t i = 0; i < 8; i++)
        {
            ASSERT_EQ(float_bits(px32f(image.levels[0], i)), float_bits(expected[i]));
        }
    }
    {
        std::vector<uint8_t> payload;
        put_f32(payload, 1.0f);
        put_f32(payload, -2.5f);
        put_f32(payload, 3.25f);
        put_f32(payload, -4.0f);
        DdsFile file = dx10_file(2, 1, 1, std::move(payload));
        const scene::Image image = decode_dds_image(make_dds(file));
        ASSERT_EQ(image.format, scene::PixelFormat::RGBA32F);
        ASSERT_EQ(px32f(image.levels[0], 0), 1.0f);
        ASSERT_EQ(px32f(image.levels[0], 1), -2.5f);
        ASSERT_EQ(px32f(image.levels[0], 2), 3.25f);
        ASSERT_EQ(px32f(image.levels[0], 3), -4.0f);
    }
    {
        std::vector<uint8_t> payload;
        put_u16(payload, 0x0102);
        put_u16(payload, 0x8000);
        put_u16(payload, 0xFFFF);
        put_u16(payload, 0x0000);
        DdsFile file;
        file.width = 1;
        file.height = 1;
        file.pf_flags = 0x4;
        file.fourcc_value = 36;
        file.payload = std::move(payload);
        const scene::Image image = decode_dds_image(make_dds(file));
        ASSERT_EQ(image.format, scene::PixelFormat::RGBA16);
        ASSERT_EQ(px16(image.levels[0], 0), 0x0102);
        ASSERT_EQ(px16(image.levels[0], 1), 0x8000);
        ASSERT_EQ(px16(image.levels[0], 2), 0xFFFF);
        ASSERT_EQ(px16(image.levels[0], 3), 0x0000);
    }
}

// DX10 alpha mode 2 and the DXT2 and DXT4 FourCCs store color times alpha; the scene holds
// straight alpha. Mode 1 is straight already.
TEST(dds, premultiplied_alpha_is_divided_out)
{
    DdsFile file = dx10_file(28, 1, 1, { 64, 32, 0, 128 });
    file.misc2 = 2;
    const scene::Image premultiplied = decode_dds_image(make_dds(file));
    ASSERT_EQ(px8(premultiplied.levels[0], 0, 0, 0), 128);
    ASSERT_EQ(px8(premultiplied.levels[0], 0, 0, 1), 64);
    ASSERT_EQ(px8(premultiplied.levels[0], 0, 0, 2), 0);
    ASSERT_EQ(px8(premultiplied.levels[0], 0, 0, 3), 128);

    file.misc2 = 1;
    const scene::Image straight = decode_dds_image(make_dds(file));
    ASSERT_EQ(px8(straight.levels[0], 0, 0, 0), 64);

    // R8G8B8A8_UNORM_SRGB was multiplied in linear space, as DirectXTex does: 137 at alpha 128
    // is linear 0.2502 over 0.502, which encodes to 187 rather than the 255 of dividing codes.
    // Full alpha leaves every code as it is.
    DdsFile srgb = dx10_file(29, 2, 1, { 137, 137, 0, 128, 200, 1, 254, 255 });
    srgb.misc2 = 2;
    const scene::Image srgb_image = decode_dds_image(make_dds(srgb));
    ASSERT_EQ(px8(srgb_image.levels[0], 0, 0, 0), 187);
    ASSERT_EQ(px8(srgb_image.levels[0], 0, 0, 1), 187);
    ASSERT_EQ(px8(srgb_image.levels[0], 0, 0, 2), 0);
    ASSERT_EQ(px8(srgb_image.levels[0], 1, 0, 0), 200);
    ASSERT_EQ(px8(srgb_image.levels[0], 1, 0, 1), 1);
    ASSERT_EQ(px8(srgb_image.levels[0], 1, 0, 2), 254);

    // Alpha 136 everywhere, explicit in BC2 and interpolated in BC3, and color 565 0x4208, whose
    // red code 8 expands to 66: 66 * 255 / 136 rounds to 124.
    const std::vector<uint8_t> explicit_alpha = { 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88 };
    const std::vector<uint8_t> interpolated_alpha = { 0x88, 0x88, 0, 0, 0, 0, 0, 0 };
    for (const bool dxt4 : { false, true })
    {
        DdsFile blocks;
        blocks.pf_flags = 0x4;
        blocks.fourcc_value = fourcc('D', 'X', 'T', dxt4 ? '4' : '2');
        blocks.payload = dxt4 ? interpolated_alpha : explicit_alpha;
        blocks.payload.insert(blocks.payload.end(), { 0x08, 0x42, 0x08, 0x42, 0, 0, 0, 0 });
        const scene::Image image = decode_dds_image(make_dds(blocks));
        ASSERT_EQ(px8(image.levels[0], 0, 0, 3), 136);
        ASSERT_EQ(px8(image.levels[0], 0, 0, 0), 124);
    }
}

// 24-bit rows padded to four bytes on every level, as D3DX wrote them and DDSD_PITCH (0x8)
// declares. Data too short for the padding is packed whatever the pitch says, and padding
// other than four bytes is read for a single level only; with mips the rows are packed.
TEST(dds, padded_rows)
{
    DdsFile file;
    file.width = 1;
    file.height = 2;
    file.mip_count = 2;
    file.flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20000;
    file.pitch = 4;
    file.pf_flags = 0x40;
    file.bits = 24;
    file.r_mask = 0xFF0000;
    file.g_mask = 0x00FF00;
    file.b_mask = 0x0000FF;
    file.payload = { 1, 2, 3, 0xEE, 4, 5, 6, 0xEE, 7, 8, 9, 0xEE };
    const scene::Image padded = decode_dds_image(make_dds(file));
    ASSERT_EQ(padded.levels.size(), size_t{ 2 });
    ASSERT_EQ(px8(padded.levels[0], 0, 0, 0), 3);
    ASSERT_EQ(px8(padded.levels[0], 0, 1, 0), 6);
    ASSERT_EQ(px8(padded.levels[0], 0, 1, 2), 4);
    ASSERT_EQ(px8(padded.levels[1], 0, 0, 0), 9);

    file.payload = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const scene::Image packed = decode_dds_image(make_dds(file));
    ASSERT_EQ(px8(packed.levels[0], 0, 1, 0), 6);
    ASSERT_EQ(px8(packed.levels[1], 0, 0, 0), 9);

    file.pitch = 5;
    const scene::Image odd = decode_dds_image(make_dds(file));
    ASSERT_EQ(px8(odd.levels[0], 0, 1, 0), 6);
    ASSERT_EQ(px8(odd.levels[1], 0, 0, 0), 9);

    file.mip_count = 0;
    file.flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000;
    file.payload = { 1, 2, 3, 0xEE, 0xEE, 4, 5, 6, 0xEE, 0xEE };
    const scene::Image single = decode_dds_image(make_dds(file));
    ASSERT_EQ(px8(single.levels[0], 0, 1, 0), 6);
}

// A pitch other than D3DX's four-byte padding pads the top level, the only one it describes,
// and the mips follow packed. Without DDSD_MIPMAPCOUNT, two packed levels that fit the data are
// read before the count falls back to one padded level.
TEST(dds, padded_top_level_with_packed_mips)
{
    DdsFile file;
    file.width = 1;
    file.height = 2;
    file.mip_count = 2;
    file.flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20000;
    file.pitch = 5;
    file.pf_flags = 0x40;
    file.bits = 24;
    file.r_mask = 0xFF0000;
    file.g_mask = 0x00FF00;
    file.b_mask = 0x0000FF;
    file.payload = { 1, 2, 3, 0xEE, 0xEE, 4, 5, 6, 0xEE, 0xEE, 7, 8, 9 };
    const scene::Image padded = decode_dds_image(make_dds(file));
    ASSERT_EQ(padded.levels.size(), size_t{ 2 });
    ASSERT_EQ(px8(padded.levels[0], 0, 0, 0), 3);
    ASSERT_EQ(px8(padded.levels[0], 0, 1, 0), 6);
    ASSERT_EQ(px8(padded.levels[1], 0, 0, 0), 9);

    file.flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000;
    file.pitch = 4;
    file.payload = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const scene::Image packed = decode_dds_image(make_dds(file));
    ASSERT_EQ(packed.levels.size(), size_t{ 2 });
    ASSERT_EQ(px8(packed.levels[0], 0, 1, 0), 6);
    ASSERT_EQ(px8(packed.levels[1], 0, 0, 0), 9);
}

TEST(dds, zero_masks_are_rejected)
{
    // A mask of 0 names no bits, so it has no channel to read: alpha-only would decode to
    // opaque black, luminance and RGB without any color mask to black.
    const auto rejects = [](const DdsFile &file)
    {
        const std::vector<uint8_t> bytes = make_dds(file);
        scene::Image image;
        std::string error;
        ASSERT_FALSE(importer::decode_dds(bytes.data(), bytes.size(), image, error));
        ASSERT_TRUE(error.find("invalid DDS masks") != std::string::npos);
    };

    DdsFile alpha;
    alpha.width = 1;
    alpha.height = 1;
    alpha.pf_flags = 0x2;
    alpha.bits = 8;
    alpha.a_mask = 0;
    alpha.payload.assign(1, uint8_t{ 0 });
    rejects(alpha);

    DdsFile luminance;
    luminance.width = 1;
    luminance.height = 1;
    luminance.pf_flags = 0x20000;
    luminance.bits = 8;
    luminance.r_mask = 0;
    luminance.payload.assign(1, uint8_t{ 0 });
    rejects(luminance);

    DdsFile rgb;
    rgb.width = 1;
    rgb.height = 1;
    rgb.pf_flags = 0x40;
    rgb.bits = 32;
    rgb.r_mask = 0;
    rgb.g_mask = 0;
    rgb.b_mask = 0;
    rgb.payload.assign(4, uint8_t{ 0 });
    rejects(rgb);

    // G16R16 is an RGB layout whose blue mask is zero by design, and its 16-bit channels
    // decode to 16 bits.
    DdsFile two_channel;
    two_channel.width = 1;
    two_channel.height = 1;
    two_channel.pf_flags = 0x40;
    two_channel.bits = 32;
    two_channel.r_mask = 0x0000FFFF;
    two_channel.g_mask = 0xFFFF0000;
    two_channel.b_mask = 0;
    two_channel.payload = { 0x34, 0x12, 0xCD, 0xAB };
    const scene::Image image = decode_dds_image(make_dds(two_channel));
    ASSERT_EQ(image.levels.size(), size_t{ 1 });
    ASSERT_EQ(image.format, scene::PixelFormat::RGBA16);
    ASSERT_EQ(px16(image.levels[0], 0), 0x1234);
    ASSERT_EQ(px16(image.levels[0], 1), 0xABCD);
    ASSERT_EQ(px16(image.levels[0], 2), 0);
    ASSERT_EQ(px16(image.levels[0], 3), 0xFFFF);
}

TEST(dds, source_channels_per_format)
{
    const auto channels = [](const std::vector<uint8_t> &file)
    {
        const scene::Image image = decode_dds_image(file);
        return image.source_channels;
    };
    using scene::SourceChannels;

    DdsFile dxt1;
    dxt1.pf_flags = 0x4;
    dxt1.fourcc_value = fourcc('D', 'X', 'T', '1');
    dxt1.payload.assign(kBc1Four, kBc1Four + sizeof(kBc1Four));
    ASSERT_EQ(channels(make_dds(dxt1)), SourceChannels::RGBA);

    DdsFile dxt3;
    dxt3.pf_flags = 0x4;
    dxt3.fourcc_value = fourcc('D', 'X', 'T', '3');
    dxt3.payload.assign(kBc2, kBc2 + sizeof(kBc2));
    ASSERT_EQ(channels(make_dds(dxt3)), SourceChannels::RGBA);

    DdsFile dxt5;
    dxt5.pf_flags = 0x4;
    dxt5.fourcc_value = fourcc('D', 'X', 'T', '5');
    dxt5.payload.assign(kBc3C0LtC1, kBc3C0LtC1 + sizeof(kBc3C0LtC1));
    ASSERT_EQ(channels(make_dds(dxt5)), SourceChannels::RGBA);

    DdsFile bc4;
    bc4.pf_flags = 0x4;
    bc4.fourcc_value = fourcc('A', 'T', 'I', '1');
    bc4.payload.assign(kBc4, kBc4 + sizeof(kBc4));
    ASSERT_EQ(channels(make_dds(bc4)), SourceChannels::Red);

    DdsFile bc4_signed;
    bc4_signed.pf_flags = 0x4;
    bc4_signed.fourcc_value = fourcc('B', 'C', '4', 'S');
    bc4_signed.payload.assign(kBc4, kBc4 + sizeof(kBc4));
    ASSERT_EQ(channels(make_dds(bc4_signed)), SourceChannels::Red);

    DdsFile bc5;
    bc5.pf_flags = 0x4;
    bc5.fourcc_value = fourcc('A', 'T', 'I', '2');
    bc5.payload.assign(kBc5, kBc5 + sizeof(kBc5));
    ASSERT_EQ(channels(make_dds(bc5)), SourceChannels::RG);

    DdsFile bc5_signed;
    bc5_signed.pf_flags = 0x4;
    bc5_signed.fourcc_value = fourcc('B', 'C', '5', 'S');
    bc5_signed.payload.assign(kBc5, kBc5 + sizeof(kBc5));
    ASSERT_EQ(channels(make_dds(bc5_signed)), SourceChannels::RG);

    ASSERT_EQ(
        channels(make_dds(dx10_file(98, 4, 4, std::vector<uint8_t>(kBc7Mode6, kBc7Mode6 + sizeof(kBc7Mode6))))),
        SourceChannels::RGBA
    );
    ASSERT_EQ(
        channels(make_dds(dx10_file(95, 4, 4, std::vector<uint8_t>(kBc6hMode11, kBc6hMode11 + sizeof(kBc6hMode11))))),
        SourceChannels::RGB
    );
    ASSERT_EQ(channels(make_dds(dx10_file(28, 1, 1, { 1, 2, 3, 4 }))), SourceChannels::RGBA);
    ASSERT_EQ(channels(make_dds(dx10_file(87, 1, 1, { 1, 2, 3, 4 }))), SourceChannels::RGBA);
    ASSERT_EQ(channels(make_dds(dx10_file(88, 1, 1, { 1, 2, 3, 4 }))), SourceChannels::RGB);
    ASSERT_EQ(channels(make_dds(dx10_file(11, 1, 1, std::vector<uint8_t>(8, uint8_t{ 0 })))), SourceChannels::RGBA);
    ASSERT_EQ(channels(make_dds(dx10_file(10, 1, 1, std::vector<uint8_t>(8, uint8_t{ 0 })))), SourceChannels::RGBA);
    ASSERT_EQ(channels(make_dds(dx10_file(2, 1, 1, std::vector<uint8_t>(16, uint8_t{ 0 })))), SourceChannels::RGBA);

    DdsFile rgba16;
    rgba16.width = 1;
    rgba16.height = 1;
    rgba16.pf_flags = 0x4;
    rgba16.fourcc_value = 36;
    rgba16.payload.assign(8, uint8_t{ 0 });
    ASSERT_EQ(channels(make_dds(rgba16)), SourceChannels::RGBA);

    DdsFile bgra8;
    bgra8.width = 1;
    bgra8.height = 1;
    bgra8.pf_flags = 0x40 | 0x1;
    bgra8.bits = 32;
    bgra8.r_mask = 0x00FF0000;
    bgra8.g_mask = 0x0000FF00;
    bgra8.b_mask = 0x000000FF;
    bgra8.a_mask = 0xFF000000;
    bgra8.payload.assign(4, uint8_t{ 0 });
    ASSERT_EQ(channels(make_dds(bgra8)), SourceChannels::RGBA);

    DdsFile rgb565;
    rgb565.width = 1;
    rgb565.height = 1;
    rgb565.pf_flags = 0x40;
    rgb565.bits = 16;
    rgb565.r_mask = 0xF800;
    rgb565.g_mask = 0x07E0;
    rgb565.b_mask = 0x001F;
    rgb565.payload.assign(2, uint8_t{ 0 });
    ASSERT_EQ(channels(make_dds(rgb565)), SourceChannels::RGB);

    DdsFile l8;
    l8.width = 1;
    l8.height = 1;
    l8.pf_flags = 0x20000;
    l8.bits = 8;
    l8.r_mask = 0xFF;
    l8.payload.assign(1, uint8_t{ 0 });
    ASSERT_EQ(channels(make_dds(l8)), SourceChannels::Gray);

    DdsFile rgb24;
    rgb24.width = 1;
    rgb24.height = 1;
    rgb24.pf_flags = 0x40;
    rgb24.bits = 24;
    rgb24.r_mask = 0xFF0000;
    rgb24.g_mask = 0x00FF00;
    rgb24.b_mask = 0x0000FF;
    rgb24.payload.assign(3, uint8_t{ 0 });
    ASSERT_EQ(channels(make_dds(rgb24)), SourceChannels::RGB);

    // G16R16 leaves blue and alpha unmasked: two independent channels, not gray and alpha.
    DdsFile g16r16;
    g16r16.width = 1;
    g16r16.height = 1;
    g16r16.pf_flags = 0x40;
    g16r16.bits = 32;
    g16r16.r_mask = 0x0000FFFF;
    g16r16.g_mask = 0xFFFF0000;
    g16r16.payload.assign(4, uint8_t{ 0 });
    ASSERT_EQ(channels(make_dds(g16r16)), SourceChannels::RG);

    const std::vector<uint8_t> bc1_file = make_dds(dxt1);
    scene::Image routed;
    std::string error;
    ASSERT_TRUE(importer::decode_image(bc1_file.data(), bc1_file.size(), routed, error));
    ASSERT_EQ(routed.source_channels, scene::SourceChannels::RGBA);
}

TEST(dds, rejections_leave_the_image_unchanged)
{
    DdsFile base;
    base.pf_flags = 0x4;
    base.fourcc_value = fourcc('D', 'X', 'T', '1');
    base.payload.assign(8, uint8_t{ 0 });

    {
        std::vector<uint8_t> file = make_dds(base);
        file[0] = 'X';
        expect_dds_failure(file, "not a DDS file");
    }
    {
        DdsFile file = base;
        file.header_size = 123;
        expect_dds_failure(make_dds(file), "bad DDS header size");
    }
    {
        DdsFile file = base;
        file.pf_size = 31;
        expect_dds_failure(make_dds(file), "bad DDS header size");
    }
    {
        DdsFile file = base;
        file.width = 0;
        expect_dds_failure(make_dds(file), "DDS size 0x4 is not supported");
    }
    {
        DdsFile file = base;
        file.width = 16385;
        expect_dds_failure(make_dds(file), "DDS size 16385x4 is not supported");
    }
    {
        DdsFile file = base;
        file.payload.resize(7);
        expect_dds_failure(make_dds(file), "DDS data truncated");
    }
    {
        DdsFile file = base;
        file.caps2 = 0x200;
        expect_dds_failure(make_dds(file), "DDS cube maps are not supported");
    }
    {
        DdsFile file = base;
        file.flags = 0x1U | 0x2U | 0x4U | 0x1000U | 0x800000U;
        file.depth = 2;
        expect_dds_failure(make_dds(file), "DDS volume textures are not supported");
    }
    {
        DdsFile file = dx10_file(71, 4, 4, std::vector<uint8_t>(8, uint8_t{ 0 }));
        file.array_size = 2;
        expect_dds_failure(make_dds(file), "DDS texture arrays are not supported");
    }
    {
        DdsFile file = dx10_file(71, 4, 4, std::vector<uint8_t>(8, uint8_t{ 0 }));
        file.dimension = 4;
        expect_dds_failure(make_dds(file), "only 2D DDS textures are supported");
    }
    {
        DdsFile file = dx10_file(71, 4, 4, std::vector<uint8_t>(8, uint8_t{ 0 }));
        file.misc = 0x4;
        expect_dds_failure(make_dds(file), "DDS cube maps are not supported");
    }
    {
        DdsFile file = dx10_file(61, 4, 4, std::vector<uint8_t>(8, uint8_t{ 0 }));
        expect_dds_failure(make_dds(file), "DDS format 61 is not supported");
    }
    {
        DdsFile file = base;
        file.fourcc_value = fourcc('A', 'B', 'C', 'D');
        expect_dds_failure(make_dds(file), "DDS format ABCD is not supported");
    }
    {
        DdsFile file = base;
        file.width = 8;
        file.height = 8;
        file.mip_count = 5;
        expect_dds_failure(make_dds(file), "DDS declares 5 mip levels for 8x8");
    }
    {
        DdsFile file = base;
        file.pf_flags = 0x80000;
        file.fourcc_value = 0;
        expect_dds_failure(make_dds(file), "DDS bump formats are not supported");
    }
    {
        DdsFile file = base;
        file.pf_flags = 0x40;
        file.fourcc_value = 0;
        file.bits = 12;
        file.r_mask = 0xF00;
        file.g_mask = 0x0F0;
        file.b_mask = 0x00F;
        expect_dds_failure(make_dds(file), "DDS format with 12 bits per texel is not supported");
    }
    expect_dds_failure(nullptr, 0, "not a DDS file");
}

TEST(dds, no_alignment_or_size_assumptions)
{
    const std::vector<uint8_t> bytes = bc1_mip_file();
    const scene::Image aligned = decode_dds_image(bytes);

    // Offset 1 makes every multi-byte header and payload read unaligned.
    std::vector<uint8_t> shifted(bytes.size() + 3, uint8_t{ 0xAA });
    std::memcpy(shifted.data() + 1, bytes.data(), bytes.size());
    const scene::Image unaligned = decode_dds_data(shifted.data() + 1, bytes.size());
    ASSERT_EQ(unaligned.format, aligned.format);
    ASSERT_TRUE(same_levels(unaligned.levels, aligned.levels));
}

TEST(dds, decode_image_routes_dds)
{
    const std::vector<uint8_t> bytes = bc1_mip_file();
    const scene::Image direct = decode_dds_image(bytes);
    scene::Image routed;
    std::string error;
    ASSERT_TRUE(importer::decode_image(bytes.data(), bytes.size(), routed, error));
    ASSERT_TRUE(error.empty());
    ASSERT_EQ(routed.format, direct.format);
    ASSERT_TRUE(same_levels(routed.levels, direct.levels));
}

// Only the DXGI *_SRGB formats declare a transfer function; UNORM carries color and data alike.
TEST(dds, srgb_formats_declare_their_color_space)
{
    // One block of the largest format; the decoder ignores what a smaller texel leaves over.
    const std::vector<uint8_t> payload(16, uint8_t{ 0x40 });
    const std::pair<uint32_t, uint32_t> formats[] = {
        { 28, 29 }, // R8G8B8A8
        { 71, 72 }, // BC1
        { 74, 75 }, // BC2
        { 77, 78 }, // BC3
        { 87, 91 }, // B8G8R8A8
        { 88, 93 }, // B8G8R8X8
        { 98, 99 }, // BC7
    };
    for (const auto &[unorm, srgb] : formats)
    {
        const scene::Image plain = decode_dds_image(make_dds(dx10_file(unorm, 1, 1, payload)));
        ASSERT_TRUE(plain.declared_space == scene::ColorSpace::Unknown);
        const scene::Image encoded = decode_dds_image(make_dds(dx10_file(srgb, 1, 1, payload)));
        ASSERT_TRUE(encoded.declared_space == scene::ColorSpace::SRGB);
    }
}
