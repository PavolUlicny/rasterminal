#include "tests/test.h"
#include "tests/ktx2_fixtures.h"
#include "src/import/decode/ktx2.h"
#include "src/scene/image.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sys/resource.h>
#endif

namespace
{
    // RGBA channel of pixel (x, y) in a w-wide row-major top-left-first buffer.
    int px(const std::vector<uint8_t> &rgba, int w, int x, int y, int c)
    {
        return rgba
            [(((static_cast<size_t>(y) * static_cast<size_t>(w)) + static_cast<size_t>(x)) * 4) +
             static_cast<size_t>(c)];
    }

    // The largest mip level as RGBA8.
    bool decode_top_level(const void *data, size_t size, std::vector<uint8_t> &rgba, int &w, int &h)
    {
        scene::Image image;
        std::string error;
        if (!importer::decode_ktx2(data, size, image, error) || image.levels.empty())
        {
            return false;
        }
        rgba = std::move(image.levels[0].pixels);
        w = static_cast<int>(image.levels[0].width);
        h = static_cast<int>(image.levels[0].height);
        return true;
    }
    // A copy of `bytes` whose data format descriptor names `channel` for its first sample.
    // The blocks decode the same; only what their channels mean changes.
    std::vector<uint8_t> with_channel(const unsigned char *bytes, size_t size, uint8_t channel)
    {
        std::vector<uint8_t> file(bytes, bytes + size);
        const size_t dfd = static_cast<size_t>(file[48]) | (static_cast<size_t>(file[49]) << 8U) |
                           (static_cast<size_t>(file[50]) << 16U) | (static_cast<size_t>(file[51]) << 24U);
        uint8_t &type = file[dfd + 31];
        type = static_cast<uint8_t>((type & 0xF0U) | channel);
        return file;
    }
} // namespace

// KTX2 two-channel data: UASTC RRRG and RG store R and G, and basisu writes RRRG as
// (R, R, R, G), so G moves out of alpha. RRR is one gray channel, red.
TEST(ktx2_decode, channel_ids_set_the_source_channels)
{
    constexpr uint8_t kUastcRrrg = 5;
    constexpr uint8_t kUastcRg = 6;
    constexpr uint8_t kEtc1sRrr = 3;
    scene::Image image;
    std::string error;

    const std::vector<uint8_t> rrrg = with_channel(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad_len, kUastcRrrg);
    ASSERT_TRUE(importer::decode_ktx2(rrrg.data(), rrrg.size(), image, error));
    ASSERT_TRUE(image.source_channels == scene::SourceChannels::RG);
    const std::vector<uint8_t> &moved = image.levels[0].pixels;
    ASSERT_NEAR(static_cast<float>(moved[0]), 223.0f, 12.0f);
    ASSERT_EQ(moved[1], 255);
    ASSERT_EQ(moved[2], 0);
    ASSERT_EQ(moved[3], 255);

    const std::vector<uint8_t> rg = with_channel(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad_len, kUastcRg);
    ASSERT_TRUE(importer::decode_ktx2(rg.data(), rg.size(), image, error));
    ASSERT_TRUE(image.source_channels == scene::SourceChannels::RG);
    const std::vector<uint8_t> &kept = image.levels[0].pixels;
    ASSERT_TRUE(kept[0] > kept[1]);
    ASSERT_EQ(kept[2], 0);
    ASSERT_EQ(kept[3], 255);

    const std::vector<uint8_t> rrr = with_channel(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid_len, kEtc1sRrr);
    ASSERT_TRUE(importer::decode_ktx2(rrr.data(), rrr.size(), image, error));
    ASSERT_TRUE(image.source_channels == scene::SourceChannels::Gray);
    // The fixture's blocks hold (198, 91, 41); an RRR slice keeps its red in every channel.
    const std::vector<uint8_t> &gray = image.levels[0].pixels;
    ASSERT_NEAR(static_cast<float>(gray[0]), 198.0f, 4.0f);
    ASSERT_EQ(gray[1], gray[0]);
    ASSERT_EQ(gray[2], gray[0]);
}

// KTXorientation "ru" stores the bottom row first. The fixture's one 31-byte key-value entry,
// KTXwriter, is rewritten in place so no offset moves.
TEST(ktx2_decode, orientation_up_flips_rows)
{
    std::vector<uint8_t> file(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad + k_ktx2_uastc_zstd_quad_len);
    const size_t kvd = static_cast<size_t>(file[56]) | (static_cast<size_t>(file[57]) << 8U);
    const std::string entry = std::string("KTXorientation") + '\0' + "ru" + std::string(14, '\0');
    ASSERT_EQ(file[kvd], 31);
    std::ranges::copy(entry, file.begin() + static_cast<std::ptrdiff_t>(kvd + 4));

    std::vector<uint8_t> rgba;
    int w = 0;
    int h = 0;
    ASSERT_TRUE(decode_top_level(file.data(), file.size(), rgba, w, h));
    // The quadrants swap vertically: blue is now at the top left, red at the bottom left.
    ASSERT_TRUE(px(rgba, w, 0, 0, 2) > px(rgba, w, 0, 0, 0));
    ASSERT_TRUE(px(rgba, w, 0, 3, 0) > px(rgba, w, 0, 3, 2));
}

TEST(ktx2_decode, etc1s_solid_decodes_to_expected_color)
{
    std::vector<uint8_t> rgba;
    int w = 0;
    int h = 0;
    ASSERT_TRUE(decode_top_level(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid_len, rgba, w, h));
    ASSERT_EQ(w, 4);
    ASSERT_EQ(h, 4);
    ASSERT_EQ(rgba.size(), size_t{ 4 } * 4 * 4);

    // Solid source (200,90,40,255); ETC1S reference-decodes to ~(198,91,41,255). Loose
    // tolerance for the lossy codec; every texel is the same colour.
    for (int y = 0; y < 4; y++)
    {
        for (int x = 0; x < 4; x++)
        {
            ASSERT_NEAR(static_cast<float>(px(rgba, w, x, y, 0)), 198.0f, 8.0f);
            ASSERT_NEAR(static_cast<float>(px(rgba, w, x, y, 1)), 91.0f, 8.0f);
            ASSERT_NEAR(static_cast<float>(px(rgba, w, x, y, 2)), 41.0f, 8.0f);
            ASSERT_EQ(px(rgba, w, x, y, 3), 255);
        }
    }
}

TEST(ktx2_decode, uastc_zstd_quad_decodes_with_correct_layout)
{
    std::vector<uint8_t> rgba;
    int w = 0;
    int h = 0;
    // A successful decode of this fixture proves BASISD_SUPPORT_KTX2_ZSTD is wired and
    // the zstd amalgam linked: the payload is Zstd-supercompressed.
    ASSERT_TRUE(decode_top_level(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad_len, rgba, w, h));
    ASSERT_EQ(w, 4);
    ASSERT_EQ(h, 4);
    ASSERT_EQ(rgba.size(), size_t{ 4 } * 4 * 4);

    // Quadrant layout (UASTC is near-lossless here). Distinct corners catch a wrong row
    // pitch or a flipped/transposed decode, which a solid fixture could not.
    // TL=red, TR=green, BL=blue, BR=white.
    ASSERT_NEAR(static_cast<float>(px(rgba, w, 0, 0, 0)), 223.0f, 12.0f); // TL red
    ASSERT_TRUE(px(rgba, w, 0, 0, 0) > px(rgba, w, 0, 0, 1));             // R > G
    ASSERT_TRUE(px(rgba, w, 0, 0, 0) > px(rgba, w, 0, 0, 2));             // R > B

    ASSERT_NEAR(static_cast<float>(px(rgba, w, 3, 0, 1)), 197.0f, 12.0f); // TR green
    ASSERT_TRUE(px(rgba, w, 3, 0, 1) > px(rgba, w, 3, 0, 0));             // G > R

    ASSERT_NEAR(static_cast<float>(px(rgba, w, 0, 3, 2)), 210.0f, 12.0f); // BL blue
    ASSERT_TRUE(px(rgba, w, 0, 3, 2) > px(rgba, w, 0, 3, 0));             // B > R

    // BR white: all channels high.
    ASSERT_TRUE(px(rgba, w, 3, 3, 0) > 220);
    ASSERT_TRUE(px(rgba, w, 3, 3, 1) > 220);
    ASSERT_TRUE(px(rgba, w, 3, 3, 2) > 220);
}

TEST(ktx2_decode, null_data_returns_false)
{
    std::vector<uint8_t> rgba;
    int w = -1;
    int h = -1;
    ASSERT_FALSE(decode_top_level(nullptr, 16, rgba, w, h));
}

TEST(ktx2_decode, zero_size_returns_false)
{
    std::vector<uint8_t> rgba;
    int w = 0;
    int h = 0;
    const uint8_t dummy = 0;
    ASSERT_FALSE(decode_top_level(&dummy, 0, rgba, w, h));
}

// The fixture's level data is its last byte, so every shorter file must fail. Each copy is a heap
// block of its exact size, so ASan sees a read past it.
TEST(ktx2_decode, every_truncation_fails)
{
    for (size_t size = 1; size < k_ktx2_etc1s_solid_len; size++)
    {
        const std::vector<uint8_t> truncated(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid + size);
        std::vector<uint8_t> rgba;
        int w = 0;
        int h = 0;
        if (decode_top_level(truncated.data(), truncated.size(), rgba, w, h))
        {
            ASSERT_FAIL("decoded the first " + std::to_string(size) + " bytes");
        }
    }
}

TEST(ktx2_decode, oversized_declared_dimension_fails_loud)
{
    // Set pixelWidth at byte 20 to 65536, beyond the transcoder's 16384 cap.
    // Decoding must reject it before allocation.
    std::vector<uint8_t> bad(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid + k_ktx2_etc1s_solid_len);
    bad[20] = 0x00;
    bad[21] = 0x00;
    bad[22] = 0x01; // 0x00010000 = 65536
    bad[23] = 0x00;
    std::vector<uint8_t> rgba;
    int w = 0;
    int h = 0;
    ASSERT_FALSE(decode_top_level(bad.data(), bad.size(), rgba, w, h));
}

// The UASTC fixture's one 4x4 block restated as 16384 x 16384: the level holds 16 bytes for
// the 16 Mi blocks that size needs, so it fails before its 1 GiB output is allocated. Peak
// memory shows that on Linux, where getrusage reports it.
TEST(ktx2_decode, short_uastc_level_allocates_nothing)
{
    std::vector<uint8_t> bad(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad + k_ktx2_uastc_zstd_quad_len);
    for (const size_t at : { size_t{ 20 }, size_t{ 24 } })
    {
        bad[at] = 0x00;
        bad[at + 1] = 0x40; // 0x4000 = 16384
        bad[at + 2] = 0x00;
        bad[at + 3] = 0x00;
    }
#ifdef __linux__
    rusage before{};
    getrusage(RUSAGE_SELF, &before);
#endif
    std::vector<uint8_t> rgba;
    int w = 0;
    int h = 0;
    ASSERT_FALSE(decode_top_level(bad.data(), bad.size(), rgba, w, h));
#ifdef __linux__
    rusage after{};
    getrusage(RUSAGE_SELF, &after);
    constexpr long kLimitKiB = 256L * 1024L;
    // glibc declares ru_maxrss as a member of a union with a padding word.
    ASSERT_TRUE(after.ru_maxrss - before.ru_maxrss < kLimitKiB); // NOLINT(cppcoreguidelines-pro-type-union-access)
#endif
}

// The UASTC fixture without supercompression: its one 4x4 block stored raw at the end, at the next
// multiple of 16 as KTX2 requires. A level whose lengths state more than its blocks, or whose two
// lengths disagree, is malformed rather than read for its first 16 bytes.
TEST(ktx2_decode, uastc_level_lengths_match_their_blocks)
{
    constexpr size_t kMetadata = 184;
    constexpr uint8_t kLevelData = 192;
    const uint8_t block[16] = { 0x13, 0xf2, 0xd1, 0x14, 0x3e, 0x00, 0x41, 0x51,
                                0x96, 0x49, 0x93, 0xf0, 0xf0, 0x78, 0x78, 0x00 };
    const auto build = [&](uint8_t byte_length, uint8_t uncompressed_length, size_t data_bytes)
    {
        std::vector<uint8_t> file(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad + kMetadata);
        file.resize(kLevelData);
        file[44] = 0; // no supercompression
        file[80] = kLevelData;
        file[88] = byte_length;
        file[96] = uncompressed_length;
        for (size_t i = 0; i < data_bytes; i++)
        {
            file.push_back(block[i % sizeof(block)]);
        }
        return file;
    };
    std::vector<uint8_t> rgba;
    int w = 0;
    int h = 0;
    const std::vector<uint8_t> raw = build(16, 16, 16);
    ASSERT_TRUE(decode_top_level(raw.data(), raw.size(), rgba, w, h));
    ASSERT_EQ(w, 4);

    const std::vector<uint8_t> longer = build(32, 32, 32);
    ASSERT_FALSE(decode_top_level(longer.data(), longer.size(), rgba, w, h));
    const std::vector<uint8_t> disagreeing = build(16, 32, 32);
    ASSERT_FALSE(decode_top_level(disagreeing.data(), disagreeing.size(), rgba, w, h));
    const std::vector<uint8_t> padded = build(32, 16, 32);
    ASSERT_FALSE(decode_top_level(padded.data(), padded.size(), rgba, w, h));
}

TEST(ktx2_decode, cube_maps_are_rejected)
{
    // faceCount is header byte 36; 6 turns the quad into a cubemap that init() accepts, and
    // the transcoder would then transcode face 0 of every level while dropping the other
    // five. The decoder rejects the file instead of returning one face. Byte 96 is the level's
    // uncompressed length, which covers all faces.
    std::vector<uint8_t> cube(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad + k_ktx2_uastc_zstd_quad_len);
    cube[36] = 6;
    cube[96] = 6 * 16;
    scene::Image image;
    std::string error;
    ASSERT_FALSE(importer::decode_ktx2(cube.data(), cube.size(), image, error));
    ASSERT_TRUE(error.find("cube") != std::string::npos);
}

TEST(ktx2_decode, plain_vulkan_formats_are_named_as_unsupported)
{
    // vkFormat is at header byte 12; 37 is VK_FORMAT_R8G8B8A8_UNORM.
    std::vector<uint8_t> plain(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid + k_ktx2_etc1s_solid_len);
    plain[12] = 37;
    scene::Image image;
    std::string error;
    ASSERT_FALSE(importer::decode_ktx2(plain.data(), plain.size(), image, error));
    ASSERT_TRUE(error.find("Basis Universal") != std::string::npos);
    plain[0] = 0;
    ASSERT_FALSE(importer::decode_ktx2(plain.data(), plain.size(), image, error));
    ASSERT_TRUE(error == "not a valid KTX2 file");
}

// The UASTC fixture restated as one BC7 block. The transcoder reads such a file, and its BC4 and
// BC5 relatives keep their channels where the decoder does not expect them.
TEST(ktx2_decode, block_compressed_formats_are_named_as_unsupported)
{
    std::vector<uint8_t> bc7(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad + k_ktx2_uastc_zstd_quad_len);
    bc7[12] = 146;  // VK_FORMAT_BC7_SRGB_BLOCK
    bc7[116] = 134; // the descriptor's color model, KHR_DF_MODEL_BC7
    bc7[135] = 0;   // its sample's channel, KHR_DF_CHANNEL_BC7_COLOR
    scene::Image image;
    std::string error;
    ASSERT_FALSE(importer::decode_ktx2(bc7.data(), bc7.size(), image, error));
    ASSERT_TRUE(error.find("Basis Universal") != std::string::npos);
}

TEST(ktx2_decode, texture_arrays_are_rejected)
{
    // layerCount is header byte 32; KTX2 stores 0 for a plain 2D texture, so 2 declares
    // an array whose slices beyond the first would be dropped. Byte 96 is the level's
    // uncompressed length, which covers all layers.
    std::vector<uint8_t> array(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad + k_ktx2_uastc_zstd_quad_len);
    array[32] = 2;
    array[96] = 2 * 16;
    scene::Image image;
    std::string error;
    ASSERT_FALSE(importer::decode_ktx2(array.data(), array.size(), image, error));
    ASSERT_TRUE(error.find("array") != std::string::npos);
}

TEST(ktx2_decode, failure_leaves_outputs_untouched)
{
    scene::Image image;
    image.levels.resize(1);
    image.levels[0].width = 7;
    image.source_channels = scene::SourceChannels::Alpha;
    std::string error;
    const uint8_t garbage[] = { 0xDE, 0xAD, 0xBE, 0xEF };
    ASSERT_FALSE(importer::decode_ktx2(garbage, sizeof(garbage), image, error));
    ASSERT_EQ(image.levels.size(), size_t{ 1 });
    ASSERT_EQ(image.levels[0].width, uint32_t{ 7 });
    ASSERT_EQ(image.source_channels, scene::SourceChannels::Alpha);
    ASSERT_FALSE(error.empty());
}

// The data format descriptor states the transfer function, which the image records.
TEST(ktx2_decode, transfer_function_is_recorded)
{
    scene::Image image;
    std::string error;
    ASSERT_TRUE(importer::decode_ktx2(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid_len, image, error));
    ASSERT_TRUE(image.declared_space == scene::ColorSpace::SRGB);

    // transferFunction is byte 14 of the descriptor, which starts at byte 104: 2 is sRGB, 1 linear.
    std::vector<uint8_t> linear(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid + k_ktx2_etc1s_solid_len);
    ASSERT_EQ(linear[118], 2);
    linear[118] = 1;
    ASSERT_TRUE(importer::decode_ktx2(linear.data(), linear.size(), image, error));
    ASSERT_TRUE(image.declared_space == scene::ColorSpace::Linear);
}
