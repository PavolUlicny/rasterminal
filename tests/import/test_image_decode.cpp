#include "tests/test.h"
#include "tests/image_fixtures.h"
#include "tests/ktx2_fixtures.h"
#include "tests/webp_fixtures.h"
#include "src/import/decode/image_decode.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace
{
    // RGBA channel of pixel (x, y) in a row-major top-left-first RGBA8 level.
    int px8(const scene::ImageLevel &level, int x, int y, int c)
    {
        const size_t index =
            (((static_cast<size_t>(y) * level.width) + static_cast<size_t>(x)) * 4) + static_cast<size_t>(c);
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

    scene::Image decode(const unsigned char *data, size_t size)
    {
        scene::Image image;
        std::string error;
        ASSERT_TRUE(importer::decode_image(data, size, image, error));
        ASSERT_TRUE(error.empty());
        return image;
    }

    bool same_image(const scene::Image &a, const scene::Image &b)
    {
        if (a.format != b.format || a.levels.size() != b.levels.size())
        {
            return false;
        }
        for (size_t i = 0; i < a.levels.size(); i++)
        {
            if (a.levels[i].width != b.levels[i].width || a.levels[i].height != b.levels[i].height ||
                a.levels[i].pixels != b.levels[i].pixels)
            {
                return false;
            }
        }
        return true;
    }

    void expect_failure(const uint8_t *data, size_t size)
    {
        const std::vector<uint8_t> sentinel = { 1, 2, 3, 4, 5, 6, 7, 8 };
        scene::Image image;
        image.format = scene::PixelFormat::RGBA16;
        image.levels.push_back(scene::ImageLevel{ 1, 1, sentinel });

        std::string error;
        ASSERT_FALSE(importer::decode_image(data, size, image, error));
        ASSERT_FALSE(error.empty());
        ASSERT_EQ(image.format, scene::PixelFormat::RGBA16);
        ASSERT_EQ(image.levels.size(), size_t{ 1 });
        ASSERT_EQ(image.levels[0].width, 1u);
        ASSERT_EQ(image.levels[0].height, 1u);
        ASSERT_TRUE(image.levels[0].pixels == sentinel);
        ASSERT_EQ(image.source_channels, scene::SourceChannels::Unknown);
    }
} // namespace

TEST(image_decode, png8_rgb_becomes_rgba8)
{
    const scene::Image image = decode(k_png8_rgb_2x2, k_png8_rgb_2x2_len);
    ASSERT_EQ(image.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(image.levels.size(), size_t{ 1 });

    const scene::ImageLevel &level = image.levels[0];
    ASSERT_EQ(level.width, 2u);
    ASSERT_EQ(level.height, 2u);
    ASSERT_EQ(level.pixels.size(), size_t{ 16 });

    // Rows red green / blue white.
    ASSERT_EQ(px8(level, 0, 0, 0), 255);
    ASSERT_EQ(px8(level, 0, 0, 1), 0);
    ASSERT_EQ(px8(level, 0, 0, 2), 0);
    ASSERT_EQ(px8(level, 1, 0, 1), 255);
    ASSERT_EQ(px8(level, 0, 1, 2), 255);
    ASSERT_EQ(px8(level, 1, 1, 0), 255);
    ASSERT_EQ(px8(level, 1, 1, 1), 255);
    ASSERT_EQ(px8(level, 1, 1, 2), 255);
    for (int y = 0; y < 2; y++)
    {
        for (int x = 0; x < 2; x++)
        {
            ASSERT_EQ(px8(level, x, y, 3), 255);
        }
    }
}

TEST(image_decode, png16_keeps_16_bits)
{
    // The 8-bit path would keep only the high bytes of each component.
    const scene::Image image = decode(k_png16_rgba_2x1, k_png16_rgba_2x1_len);
    ASSERT_EQ(image.format, scene::PixelFormat::RGBA16);
    ASSERT_EQ(image.levels.size(), size_t{ 1 });

    const scene::ImageLevel &level = image.levels[0];
    ASSERT_EQ(level.width, 2u);
    ASSERT_EQ(level.height, 1u);
    ASSERT_EQ(level.pixels.size(), size_t{ 16 });

    ASSERT_EQ(px16(level, 0), uint16_t{ 0x0102 });
    ASSERT_EQ(px16(level, 1), uint16_t{ 0x8000 });
    ASSERT_EQ(px16(level, 2), uint16_t{ 0xFFFF });
    ASSERT_EQ(px16(level, 3), uint16_t{ 0x0000 });
    ASSERT_EQ(px16(level, 4), uint16_t{ 0x1234 });
    ASSERT_EQ(px16(level, 5), uint16_t{ 0x5678 });
    ASSERT_EQ(px16(level, 6), uint16_t{ 0x9ABC });
    ASSERT_EQ(px16(level, 7), uint16_t{ 0xDEF0 });
}

// Netpbm stores 16-bit samples big-endian and scales them by maxval: a 10-bit PGM's 1023 is
// full white and 512 is about half. An 8-bit PPM with maxval 15 scales the same way, and a
// sample above maxval is rejected.
TEST(image_decode, binary_pnm_scales_by_maxval)
{
    const std::string pgm = std::string("P5\n# ten-bit\n2 1\n1023\n") + std::string("\x03\xff\x02\x00", 4);
    const scene::Image gray = decode(reinterpret_cast<const unsigned char *>(pgm.data()), pgm.size());
    ASSERT_TRUE(gray.format == scene::PixelFormat::RGBA16);
    ASSERT_TRUE(gray.source_channels == scene::SourceChannels::Gray);
    ASSERT_EQ(px16(gray.levels[0], 0), uint16_t{ 65535 });
    ASSERT_EQ(px16(gray.levels[0], 2), uint16_t{ 65535 });
    ASSERT_EQ(px16(gray.levels[0], 3), uint16_t{ 65535 });
    ASSERT_EQ(px16(gray.levels[0], 4), uint16_t{ ((512 * 65535) + 511) / 1023 });

    const std::string ppm = std::string("P6 1 1 15\n") + std::string("\x0f\x08\x00", 3);
    const scene::Image color = decode(reinterpret_cast<const unsigned char *>(ppm.data()), ppm.size());
    ASSERT_TRUE(color.format == scene::PixelFormat::RGBA8);
    ASSERT_TRUE(color.source_channels == scene::SourceChannels::RGB);
    ASSERT_EQ(px8(color.levels[0], 0, 0, 0), 255);
    ASSERT_EQ(px8(color.levels[0], 0, 0, 1), 136);
    ASSERT_EQ(px8(color.levels[0], 0, 0, 2), 0);
    ASSERT_EQ(px8(color.levels[0], 0, 0, 3), 255);

    const std::string over = std::string("P5 1 1 15\n") + std::string("\x10", 1);
    scene::Image rejected;
    std::string error;
    ASSERT_FALSE(importer::decode_image(reinterpret_cast<const uint8_t *>(over.data()), over.size(), rejected, error));
}

// A comment between the maxval and the raster ends at the one separator byte, a form feed
// separates as any other whitespace, and a maxval followed by anything else is not a header.
TEST(image_decode, binary_pnm_header_separators)
{
    const std::string commented = std::string("P5 1 1 15#comment\n") + std::string("\x0f", 1);
    const scene::Image gray = decode(reinterpret_cast<const unsigned char *>(commented.data()), commented.size());
    ASSERT_EQ(px8(gray.levels[0], 0, 0, 0), 255);

    const std::string form_feed = std::string("P5\f1 1 15\f") + std::string("\x05", 1);
    const scene::Image fed = decode(reinterpret_cast<const unsigned char *>(form_feed.data()), form_feed.size());
    ASSERT_EQ(px8(fed.levels[0], 0, 0, 0), 85);

    const std::string glued = std::string("P5 1 1 255x") + std::string("\x0f", 1);
    scene::Image rejected;
    std::string error;
    ASSERT_FALSE(importer::decode_image(reinterpret_cast<const uint8_t *>(glued.data()), glued.size(), rejected, error)
    );
}

// A 32768 x 16384 PGM decodes to 2 GiB of RGBA, more than a vector holds on a 32-bit host, so
// it fails rather than throwing. The 512 MiB raster is built only where that limit applies.
TEST(image_decode, pnm_output_past_a_vector_fails)
{
    if (std::vector<uint8_t>().max_size() >= (size_t{ 1 } << 31U))
    {
        return;
    }
    std::string pgm = "P5 32768 16384 255\n";
    pgm.resize(pgm.size() + (size_t{ 1 } << 29U), '\x01');
    scene::Image image;
    std::string error;
    ASSERT_FALSE(importer::decode_image(reinterpret_cast<const uint8_t *>(pgm.data()), pgm.size(), image, error));
    ASSERT_TRUE(error == "image too large");
}

// Every decoder states the transfer function, so an image reused after a KTX2 that declared
// sRGB does not keep that for a PNG, which declares none.
TEST(image_decode, reused_image_takes_the_new_declared_space)
{
    scene::Image image;
    std::string error;
    ASSERT_TRUE(importer::decode_image(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid_len, image, error));
    ASSERT_TRUE(image.declared_space == scene::ColorSpace::SRGB);
    ASSERT_TRUE(importer::decode_image(k_png8_rgb_2x2, k_png8_rgb_2x2_len, image, error));
    ASSERT_TRUE(image.declared_space == scene::ColorSpace::Unknown);
}

TEST(image_decode, hdr_keeps_floats)
{
    const scene::Image image = decode(k_hdr_rgbe_2x1, k_hdr_rgbe_2x1_len);
    ASSERT_EQ(image.format, scene::PixelFormat::RGBA32F);
    ASSERT_EQ(image.levels.size(), size_t{ 1 });

    const scene::ImageLevel &level = image.levels[0];
    ASSERT_EQ(level.width, 2u);
    ASSERT_EQ(level.height, 1u);
    ASSERT_EQ(level.pixels.size(), size_t{ 32 });

    // Powers of two survive the RGBE round trip exactly.
    ASSERT_EQ(px32f(level, 0), 1.0f);
    ASSERT_EQ(px32f(level, 1), 0.5f);
    ASSERT_EQ(px32f(level, 2), 0.25f);
    ASSERT_EQ(px32f(level, 3), 1.0f);
    ASSERT_EQ(px32f(level, 4), 4.0f);
    ASSERT_EQ(px32f(level, 5), 2.0f);
    ASSERT_EQ(px32f(level, 6), 0.0f);
    ASSERT_EQ(px32f(level, 7), 1.0f);
}

TEST(image_decode, source_channels_record_the_encoded_channels)
{
    const scene::Image gray = decode(k_png8_gray_2x2, k_png8_gray_2x2_len);
    ASSERT_EQ(gray.source_channels, scene::SourceChannels::Gray);
    // stb_image widens gray with alpha 1.
    ASSERT_EQ(px8(gray.levels[0], 0, 0, 0), 0);
    ASSERT_EQ(px8(gray.levels[0], 0, 0, 1), 0);
    ASSERT_EQ(px8(gray.levels[0], 0, 0, 2), 0);
    ASSERT_EQ(px8(gray.levels[0], 0, 0, 3), 255);
    ASSERT_EQ(px8(gray.levels[0], 1, 0, 0), 85);

    const scene::Image gray_alpha = decode(k_png8_gray_alpha_2x2, k_png8_gray_alpha_2x2_len);
    ASSERT_EQ(gray_alpha.source_channels, scene::SourceChannels::GrayAlpha);
    ASSERT_EQ(px8(gray_alpha.levels[0], 0, 0, 0), 10);
    ASSERT_EQ(px8(gray_alpha.levels[0], 0, 0, 3), 200);
    ASSERT_EQ(px8(gray_alpha.levels[0], 1, 1, 0), 120);
    ASSERT_EQ(px8(gray_alpha.levels[0], 1, 1, 3), 0);

    const scene::Image rgb = decode(k_png8_rgb_2x2, k_png8_rgb_2x2_len);
    ASSERT_EQ(rgb.source_channels, scene::SourceChannels::RGB);

    const scene::Image rgba = decode(k_png16_rgba_2x1, k_png16_rgba_2x1_len);
    ASSERT_EQ(rgba.source_channels, scene::SourceChannels::RGBA);

    const scene::Image webp = decode(k_webp_lossless_quad, k_webp_lossless_quad_len);
    ASSERT_EQ(webp.source_channels, scene::SourceChannels::RGB);

    const scene::Image webp_alpha = decode(k_webp_alpha, k_webp_alpha_len);
    ASSERT_EQ(webp_alpha.source_channels, scene::SourceChannels::RGBA);
}

TEST(image_decode, ktx2_decodes_through_the_level_decoder)
{
    const scene::Image quad = decode(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad_len);
    ASSERT_EQ(quad.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(quad.levels.size(), size_t{ 1 });
    ASSERT_EQ(quad.source_channels, scene::SourceChannels::RGB);

    const scene::ImageLevel &level = quad.levels[0];
    ASSERT_EQ(level.width, 4u);
    ASSERT_EQ(level.height, 4u);
    ASSERT_EQ(level.pixels.size(), size_t{ 4 } * 4 * 4);

    // Same quadrant expectations and tolerances as tests/import/test_ktx2.cpp.
    ASSERT_NEAR(static_cast<float>(px8(level, 0, 0, 0)), 223.0f, 12.0f); // TL red
    ASSERT_TRUE(px8(level, 0, 0, 0) > px8(level, 0, 0, 1));
    ASSERT_TRUE(px8(level, 0, 0, 0) > px8(level, 0, 0, 2));
    ASSERT_NEAR(static_cast<float>(px8(level, 3, 0, 1)), 197.0f, 12.0f); // TR green
    ASSERT_TRUE(px8(level, 3, 0, 1) > px8(level, 3, 0, 0));
    ASSERT_NEAR(static_cast<float>(px8(level, 0, 3, 2)), 210.0f, 12.0f); // BL blue
    ASSERT_TRUE(px8(level, 0, 3, 2) > px8(level, 0, 3, 0));
    ASSERT_TRUE(px8(level, 3, 3, 0) > 220); // BR white
    ASSERT_TRUE(px8(level, 3, 3, 1) > 220);
    ASSERT_TRUE(px8(level, 3, 3, 2) > 220);

    const scene::Image solid = decode(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid_len);
    ASSERT_EQ(solid.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(solid.levels.size(), size_t{ 1 });
    ASSERT_EQ(solid.source_channels, scene::SourceChannels::RGB);
    const scene::ImageLevel &solid_level = solid.levels[0];
    ASSERT_EQ(solid_level.width, 4u);
    ASSERT_EQ(solid_level.height, 4u);
    for (int y = 0; y < 4; y++)
    {
        for (int x = 0; x < 4; x++)
        {
            ASSERT_NEAR(static_cast<float>(px8(solid_level, x, y, 0)), 198.0f, 8.0f);
            ASSERT_NEAR(static_cast<float>(px8(solid_level, x, y, 1)), 91.0f, 8.0f);
            ASSERT_NEAR(static_cast<float>(px8(solid_level, x, y, 2)), 41.0f, 8.0f);
            ASSERT_EQ(px8(solid_level, x, y, 3), 255);
        }
    }
}

TEST(image_decode, webp_decodes_to_one_level)
{
    const scene::Image image = decode(k_webp_lossless_quad, k_webp_lossless_quad_len);
    ASSERT_EQ(image.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(image.levels.size(), size_t{ 1 });

    const scene::ImageLevel &level = image.levels[0];
    ASSERT_EQ(level.width, 4u);
    ASSERT_EQ(level.height, 4u);
    ASSERT_EQ(level.pixels.size(), size_t{ 4 } * 4 * 4);

    // Lossless: exact corner colours, same layout as tests/import/test_webp.cpp.
    ASSERT_EQ(px8(level, 0, 0, 0), 255); // TL red
    ASSERT_EQ(px8(level, 0, 0, 1), 0);
    ASSERT_EQ(px8(level, 0, 0, 2), 0);
    ASSERT_EQ(px8(level, 3, 0, 1), 255); // TR green
    ASSERT_EQ(px8(level, 3, 0, 0), 0);
    ASSERT_EQ(px8(level, 0, 3, 2), 255); // BL blue
    ASSERT_EQ(px8(level, 0, 3, 0), 0);
    ASSERT_EQ(px8(level, 3, 3, 0), 255); // BR white
    ASSERT_EQ(px8(level, 3, 3, 1), 255);
    ASSERT_EQ(px8(level, 3, 3, 2), 255);
}

TEST(image_decode, content_decides_not_the_mime_type)
{
    scene::Image image;
    image.mime_type = "image/webp";
    std::string error;
    ASSERT_TRUE(importer::decode_image(k_png8_rgb_2x2, k_png8_rgb_2x2_len, image, error));
    ASSERT_EQ(image.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(image.levels.size(), size_t{ 1 });
    ASSERT_EQ(px8(image.levels[0], 0, 0, 0), 255);
    ASSERT_EQ(px8(image.levels[0], 0, 0, 1), 0);
    ASSERT_TRUE(image.mime_type == "image/webp");
}

TEST(image_decode, failures_leave_the_image_unchanged)
{
    expect_failure(nullptr, 16);

    const uint8_t byte = 0;
    expect_failure(&byte, 0);

    const uint8_t garbage[] = { 0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44 };
    expect_failure(garbage, sizeof(garbage));

    const std::vector<uint8_t> png(k_png8_rgb_2x2, k_png8_rgb_2x2 + 40);
    expect_failure(png.data(), png.size());

    const std::vector<uint8_t> ktx2(k_ktx2_etc1s_solid, k_ktx2_etc1s_solid + 30);
    expect_failure(ktx2.data(), ktx2.size());

    const std::vector<uint8_t> webp(k_webp_lossless_quad, k_webp_lossless_quad + k_webp_lossless_quad_len - 10);
    expect_failure(webp.data(), webp.size());
}

TEST(image_decode, decodes_concurrently)
{
    // Exercises the basisu one-time init and stb_image's thread-local failure state.
    struct Fixture
    {
        const unsigned char *data = nullptr;
        size_t size = 0;
        scene::Image reference;
    };
    std::vector<Fixture> fixtures = {
        { k_png8_rgb_2x2, k_png8_rgb_2x2_len, decode(k_png8_rgb_2x2, k_png8_rgb_2x2_len) },
        { k_png16_rgba_2x1, k_png16_rgba_2x1_len, decode(k_png16_rgba_2x1, k_png16_rgba_2x1_len) },
        { k_hdr_rgbe_2x1, k_hdr_rgbe_2x1_len, decode(k_hdr_rgbe_2x1, k_hdr_rgbe_2x1_len) },
        { k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad_len,
          decode(k_ktx2_uastc_zstd_quad, k_ktx2_uastc_zstd_quad_len) },
        { k_webp_lossless_quad, k_webp_lossless_quad_len, decode(k_webp_lossless_quad, k_webp_lossless_quad_len) },
    };

    constexpr int kThreads = 4;
    constexpr int kReps = 25;
    std::vector<int> oks(kThreads, 0);
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int i = 0; i < kThreads; i++)
    {
        workers.emplace_back(
            [&, i]()
            {
                bool ok = true;
                for (int rep = 0; rep < kReps && ok; rep++)
                {
                    for (const Fixture &fixture : fixtures)
                    {
                        scene::Image image;
                        std::string error;
                        ok = importer::decode_image(fixture.data, fixture.size, image, error) &&
                             same_image(image, fixture.reference);
                        if (!ok)
                        {
                            break;
                        }
                    }
                }
                oks[static_cast<size_t>(i)] = ok ? 1 : 0;
            }
        );
    }
    for (auto &worker : workers)
    {
        worker.join();
    }
    for (int i = 0; i < kThreads; i++)
    {
        ASSERT_EQ(oks[static_cast<size_t>(i)], 1);
    }
}
