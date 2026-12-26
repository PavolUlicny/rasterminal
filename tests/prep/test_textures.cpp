#include "tests/test.h"

#include "src/import/import.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/prep/textures.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/gltf_test_util.h"
#include "tests/image_fixtures.h"
#include "tests/loader_util.h"

#include <algorithm>
#include <array>
#include <bit>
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
    using Texel = std::array<uint8_t, 4>;

    // An RGBA8 image whose texel (x, y) is texel_at(x, y).
    template <class F> scene::Image rgba8(uint32_t width, uint32_t height, F texel_at)
    {
        scene::Image image;
        image.format = scene::PixelFormat::RGBA8;
        image.source_channels = scene::SourceChannels::RGBA;
        scene::ImageLevel level;
        level.width = width;
        level.height = height;
        level.pixels.resize(size_t{ width } * height * 4);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const Texel t = texel_at(x, y);
                std::ranges::copy(t, level.pixels.begin() + static_cast<ptrdiff_t>(((size_t{ y } * width) + x) * 4));
            }
        }
        image.levels.push_back(std::move(level));
        return image;
    }

    scene::Image flat(uint32_t width, uint32_t height, Texel value)
    {
        return rgba8(width, height, [value](uint32_t, uint32_t) { return value; });
    }

    prep::TextureUse scene_use(uint32_t image, bool srgb, uint32_t sampler = scene::NONE)
    {
        prep::TextureUse use;
        use.image = image;
        use.sampler = sampler;
        use.srgb = srgb;
        use.linear = !srgb;
        return use;
    }

    prep::TextureUse bump_use(uint32_t image, float scale, uint32_t sampler = scene::NONE)
    {
        prep::TextureUse use;
        use.source = prep::TextureUse::Source::BumpToNormal;
        use.image = image;
        use.sampler = sampler;
        use.bump_scale = scale;
        use.linear = true;
        return use;
    }

    prep::TextureUse shininess_use(uint32_t image, float shininess, prep::Channel channel = prep::Channel::R)
    {
        prep::TextureUse use;
        use.source = prep::TextureUse::Source::ShininessToRoughness;
        use.image = image;
        use.shininess = shininess;
        use.channel = channel;
        use.linear = true;
        return use;
    }

    // Takes the scene by value: preparation frees the images it reads.
    prep::TextureResult prepare(
        scene::Scene s,
        std::vector<prep::TextureUse> uses,
        platform::ThreadPool *pool = nullptr,
        platform::Progress *progress = nullptr
    )
    {
        prep::MaterialResult materials;
        materials.textures = std::move(uses);
        return prep::prepare_textures(s, materials, 8, pool, progress);
    }

    scene::Scene with_image(scene::Image image)
    {
        scene::Scene s;
        s.images.push_back(std::move(image));
        return s;
    }

    const uint8_t *texel(const prep::PreparedImage &image, size_t level, uint32_t x, uint32_t y)
    {
        const prep::MipLevel &l = image.levels[level];
        return image.texels.data() + l.offset + (((size_t{ y } * l.width) + x) * prep::texel_size(image.format));
    }

    // The fraction of an RGBA8 level's texels whose alpha passes a test at `cutoff`.
    double coverage(const prep::PreparedImage &image, size_t level, float cutoff)
    {
        const prep::MipLevel &l = image.levels[level];
        size_t passing = 0;
        for (uint32_t y = 0; y < l.height; ++y)
        {
            for (uint32_t x = 0; x < l.width; ++x)
            {
                passing += static_cast<float>(texel(image, level, x, y)[3]) / 255.0f >= cutoff ? 1u : 0u;
            }
        }
        return static_cast<double>(passing) / (static_cast<double>(l.width) * l.height);
    }

    // The expected encoding of a normal tilted by slopes (dx, dy) of height per texel.
    Texel encoded_normal(float nx, float ny)
    {
        const float inverse_length = 1.0f / std::sqrt((nx * nx) + (ny * ny) + 1.0f);
        return { prep::unorm8((nx * inverse_length * 0.5f) + 0.5f), prep::unorm8((ny * inverse_length * 0.5f) + 0.5f),
                 prep::unorm8((inverse_length * 0.5f) + 0.5f), 255 };
    }

    Texel at(const prep::PreparedImage &image, size_t level, uint32_t x, uint32_t y)
    {
        const uint8_t *t = texel(image, level, x, y);
        return { t[0], t[1], t[2], t[3] };
    }

    void expect_texel(const Texel &got, const Texel &want)
    {
        for (size_t c = 0; c < 4; ++c)
        {
            ASSERT_EQ(static_cast<int>(got[c]), static_cast<int>(want[c]));
        }
    }

    scene::Sampler sampler_with(scene::Wrap s, scene::Wrap t)
    {
        scene::Sampler sampler;
        sampler.wrap_s = s;
        sampler.wrap_t = t;
        return sampler;
    }

    // 64 by 64: a one-texel alpha stripe every fourth column, its alpha rising from 128 at the
    // top to 255 at the bottom. Every stripe texel passes a 0.5 test, so level 0 covers 1/4;
    // plain box mips average each stripe with its empty neighbors and drop below the cutoff.
    scene::Image stripes()
    {
        return rgba8(
            64, 64,
            [](uint32_t x, uint32_t y)
            {
                const auto alpha = static_cast<uint8_t>(x % 4 == 0 ? 128 + (y * 127 / 63) : 0);
                return Texel{ 255, 255, 255, alpha };
            }
        );
    }

    scene::Scene import_ok(const std::string &path)
    {
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + path + " failed: " + result.error);
        }
        return std::move(result.scene);
    }
} // namespace

TEST(prep_textures, mip_chain_layout)
{
    struct Case
    {
        uint32_t width;
        uint32_t height;
        std::vector<std::array<uint32_t, 2>> sizes;
    };
    std::vector<std::array<uint32_t, 2>> square;
    for (uint32_t size = 256; size >= 1; size /= 2)
    {
        square.push_back({ size, size });
    }
    const std::vector<Case> cases = {
        { 5, 3, { { 5, 3 }, { 2, 1 }, { 1, 1 } } },
        { 1, 8, { { 1, 8 }, { 1, 4 }, { 1, 2 }, { 1, 1 } } },
        { 256, 256, square },
    };
    for (const Case &c : cases)
    {
        const scene::Scene s = with_image(flat(c.width, c.height, { 1, 2, 3, 4 }));
        const prep::TextureResult result = prepare(s, { scene_use(0, false) });
        ASSERT_EQ(result.images.size(), size_t{ 1 });
        const prep::PreparedImage &image = result.images[0];
        ASSERT_EQ(image.layers, 1u);
        ASSERT_EQ(image.levels.size(), c.sizes.size());
        size_t offset = 0;
        for (size_t i = 0; i < c.sizes.size(); ++i)
        {
            ASSERT_EQ(image.levels[i].width, c.sizes[i][0]);
            ASSERT_EQ(image.levels[i].height, c.sizes[i][1]);
            ASSERT_EQ(image.levels[i].offset, offset);
            offset += size_t{ c.sizes[i][0] } * c.sizes[i][1] * 4;
        }
        ASSERT_EQ(image.texels.size(), offset + prep::RGBA8_TAIL_BYTES);
    }

    // Offsets count bytes, so a float image's levels are 16 bytes per texel apart. Only RGBA8 has
    // a tail.
    scene::Image wide;
    wide.format = scene::PixelFormat::RGBA32F;
    wide.source_channels = scene::SourceChannels::RGBA;
    wide.levels.push_back({ 5, 3, std::vector<uint8_t>(size_t{ 5 } * 3 * 16) });
    const prep::TextureResult result = prepare(with_image(wide), { scene_use(0, false) });
    const prep::PreparedImage &image = result.images[0];
    ASSERT_TRUE(image.format == prep::TexelFormat::RGBA32F);
    ASSERT_EQ(image.levels[1].offset, size_t{ 240 });
    ASSERT_EQ(image.levels[2].offset, size_t{ 272 });
    ASSERT_EQ(image.texels.size(), size_t{ 288 });
}

TEST(prep_textures, box_filter_at_odd_sizes)
{
    // 5 wide halves to 2: each destination texel covers 2.5 source texels, the middle one half
    // in each, so (10 + 20 + 15) / 2.5 = 18 and (15 + 40 + 50) / 2.5 = 42; then (18 + 42) / 2.
    const std::array<uint8_t, 5> values = { 10, 20, 30, 40, 50 };
    const auto row = [&](uint32_t x, uint32_t) { return Texel{ values[x], values[x], 0, 255 }; };
    const prep::TextureResult across = prepare(with_image(rgba8(5, 1, row)), { scene_use(0, false) });
    ASSERT_EQ(static_cast<int>(at(across.images[0], 1, 0, 0)[0]), 18);
    ASSERT_EQ(static_cast<int>(at(across.images[0], 1, 1, 0)[0]), 42);
    ASSERT_EQ(static_cast<int>(at(across.images[0], 2, 0, 0)[0]), 30);

    const auto column = [&](uint32_t, uint32_t y) { return Texel{ values[y], 0, 0, 255 }; };
    const prep::TextureResult down = prepare(with_image(rgba8(1, 5, column)), { scene_use(0, false) });
    ASSERT_EQ(static_cast<int>(at(down.images[0], 1, 0, 0)[0]), 18);
    ASSERT_EQ(static_cast<int>(at(down.images[0], 1, 0, 1)[0]), 42);

    // 3 by 3 halves to 1 by 1, the mean of all nine.
    const auto grid = [](uint32_t x, uint32_t y)
    { return Texel{ static_cast<uint8_t>(((y * 3) + x) * 10), 0, 0, 255 }; };
    const prep::TextureResult mean = prepare(with_image(rgba8(3, 3, grid)), { scene_use(0, false) });
    ASSERT_EQ(mean.images[0].levels.size(), size_t{ 2 });
    ASSERT_EQ(static_cast<int>(at(mean.images[0], 1, 0, 0)[0]), 40);
}

// srgb8 is defined as the number of steps at or below the value; its bucketed lookup must agree at
// every step, a few ulps around it, every bucket edge and the special values. The steps come from
// the library because recomputing them here can round differently under fast math.
TEST(prep_textures, srgb8_counts_the_steps_at_or_below)
{
    const std::array<float, 255> &steps = prep::srgb8_steps();
    for (size_t k = 0; k < steps.size(); ++k)
    {
        const double encoded = (static_cast<double>(k) + 0.5) / 255.0;
        const double linear = encoded <= 0.04045 ? encoded / 12.92 : std::pow((encoded + 0.055) / 1.055, 2.4);
        ASSERT_NEAR(static_cast<double>(steps.at(k)), linear, linear * 1e-6);
    }
    const auto check = [&](uint32_t bits)
    {
        const auto value = std::bit_cast<float>(bits);
        const auto want =
            std::isfinite(value) ? static_cast<uint8_t>(std::ranges::upper_bound(steps, value) - steps.begin()) : 0;
        if (prep::srgb8(value) != want)
        {
            ASSERT_FAIL("bits " + std::to_string(bits));
        }
    };
    for (const float step : steps)
    {
        const auto bits = std::bit_cast<uint32_t>(step);
        for (uint32_t d = 0; d <= 64; ++d)
        {
            check(bits - d);
            check(bits + d);
        }
    }
    for (uint32_t bucket = 0; bucket <= 0x4000; ++bucket)
    {
        check(bucket << 16U);
        check((bucket << 16U) - 1U);
    }
    for (const float special : { -1.0f, -0.0f, 0.0f, 1.0f, 2.0f, 1e30f, std::numeric_limits<float>::infinity(),
                                 -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN() })
    {
        check(std::bit_cast<uint32_t>(special));
    }
}

TEST(prep_textures, srgb_filters_in_linear)
{
    // Black and white average to linear 0.5, which sRGB encodes as 187.5 and rounds to 188.
    const auto checker = [](uint32_t x, uint32_t y)
    {
        const auto v = static_cast<uint8_t>((x + y) % 2 == 0 ? 0 : 255);
        return Texel{ v, v, v, 255 };
    };
    const scene::Scene s = with_image(rgba8(2, 2, checker));
    expect_texel(at(prepare(s, { scene_use(0, true) }).images[0], 1, 0, 0), { 188, 188, 188, 255 });
    // Linear data averages as stored; alpha is linear in both.
    expect_texel(at(prepare(s, { scene_use(0, false) }).images[0], 1, 0, 0), { 128, 128, 128, 255 });
}

TEST(prep_textures, coverage_kept_per_mip)
{
    const scene::Scene s = with_image(stripes());
    prep::TextureUse masked = scene_use(0, true);
    masked.coverage_cutoffs = { 0.5f };
    const prep::TextureResult kept = prepare(s, { masked });
    const prep::TextureResult plain = prepare(s, { scene_use(0, true) });
    ASSERT_NEAR(coverage(kept.images[0], 0, 0.5f), 0.25, 0.0);
    for (size_t level = 1; level <= 4; ++level)
    {
        ASSERT_NEAR(coverage(kept.images[0], level, 0.5f), 0.25, 1e-9);
    }
    ASSERT_NEAR(coverage(plain.images[0], 1, 0.5f), 0.0, 0.0);
    // Colors are untouched by the alpha scale.
    expect_texel(at(kept.images[0], 1, 0, 0), { 255, 255, 255, at(kept.images[0], 1, 0, 0)[3] });
}

TEST(prep_textures, shared_cutoffs_use_their_mean)
{
    scene::Scene s = with_image(stripes());
    s.samplers.resize(2);
    prep::TextureUse low = scene_use(0, true, 0);
    low.coverage_cutoffs = { 0.3f };
    prep::TextureUse high = scene_use(0, true, 1);
    high.coverage_cutoffs = { 0.7f };
    const prep::TextureResult both = prepare(s, { low, high });
    ASSERT_EQ(both.images.size(), size_t{ 1 });
    ASSERT_EQ(both.textures[1].image, 0u);

    prep::TextureUse middle = scene_use(0, true);
    middle.coverage_cutoffs = { 0.5f };
    const prep::TextureResult mean = prepare(s, { middle });
    ASSERT_TRUE(both.images[0].texels == mean.images[0].texels);
    ASSERT_TRUE(
        both.notes == std::vector<std::string>{ "image #0: alpha cutoffs over their materials' alpha factors 0.3, 0.7 "
                                                "share it, mips keep coverage for their mean 0.5" }
    );
}

TEST(prep_textures, file_mip_chain)
{
    // A chain whose smaller levels differ from a box filter shows which one the result holds.
    scene::Image complete = flat(4, 4, { 200, 200, 200, 255 });
    complete.levels.push_back(flat(2, 2, { 10, 10, 10, 255 }).levels[0]);
    complete.levels.push_back(flat(1, 1, { 99, 99, 99, 255 }).levels[0]);
    const prep::TextureResult kept = prepare(with_image(complete), { scene_use(0, false) });
    ASSERT_EQ(static_cast<int>(at(kept.images[0], 1, 1, 1)[0]), 10);
    ASSERT_EQ(static_cast<int>(at(kept.images[0], 2, 0, 0)[0]), 99);

    scene::Image partial = complete;
    partial.levels.pop_back();
    const prep::TextureResult regenerated = prepare(with_image(partial), { scene_use(0, false) });
    ASSERT_EQ(regenerated.images[0].levels.size(), size_t{ 3 });
    ASSERT_EQ(static_cast<int>(at(regenerated.images[0], 1, 1, 1)[0]), 200);
    ASSERT_EQ(static_cast<int>(at(regenerated.images[0], 2, 0, 0)[0]), 200);

    // Coverage needs mips made from level 0.
    prep::TextureUse masked = scene_use(0, false);
    masked.coverage_cutoffs = { 0.5f };
    const prep::TextureResult covered = prepare(with_image(complete), { masked });
    ASSERT_EQ(static_cast<int>(at(covered.images[0], 1, 1, 1)[0]), 200);
}

TEST(prep_textures, rgba16_read_as_srgb_becomes_linear_half)
{
    scene::Image image;
    image.format = scene::PixelFormat::RGBA16;
    image.source_channels = scene::SourceChannels::RGBA;
    const std::array<uint16_t, 4> stored = { 32768, 0, 65535, 32768 };
    scene::ImageLevel level;
    level.width = 1;
    level.height = 1;
    level.pixels.resize(sizeof(stored));
    std::memcpy(level.pixels.data(), stored.data(), sizeof(stored));
    image.levels.push_back(level);
    const scene::Scene s = with_image(image);

    const prep::TextureResult decoded = prepare(s, { scene_use(0, true) });
    const prep::PreparedImage &half = decoded.images[0];
    ASSERT_TRUE(half.format == prep::TexelFormat::RGBA16F);
    ASSERT_FALSE(half.srgb);
    ASSERT_TRUE(half.linear);
    std::array<uint16_t, 4> got = {};
    std::memcpy(got.data(), half.texels.data(), sizeof(got));
    ASSERT_NEAR(prep::half_to_float(got[0]), prep::srgb_to_linear(32768.0f / 65535.0f), 1e-4);
    ASSERT_NEAR(prep::half_to_float(got[1]), 0.0, 0.0);
    ASSERT_NEAR(prep::half_to_float(got[2]), 1.0, 0.0);
    // Alpha is linear and only changes width.
    ASSERT_NEAR(prep::half_to_float(got[3]), 0.5, 1e-4);

    const prep::TextureResult raw = prepare(s, { scene_use(0, false) });
    ASSERT_TRUE(raw.images[0].format == prep::TexelFormat::RGBA16);
    ASSERT_FALSE(raw.images[0].srgb);
    ASSERT_TRUE(raw.images[0].linear);
    ASSERT_EQ(std::memcmp(raw.images[0].texels.data(), stored.data(), sizeof(stored)), 0);

    // Decoded texels cannot serve a linear slot, so read both ways the image becomes two.
    const prep::TextureResult both = prepare(s, { scene_use(0, true), scene_use(0, false) });
    ASSERT_EQ(both.images.size(), size_t{ 2 });
    ASSERT_TRUE(both.images[both.textures[0].image].format == prep::TexelFormat::RGBA16F);
    ASSERT_TRUE(both.images[both.textures[1].image].format == prep::TexelFormat::RGBA16);
}

// The material formulas hold for data in [0, 1], and only colors may be brighter than white.
TEST(prep_textures, float_texels_stay_in_range)
{
    constexpr float INF = std::numeric_limits<float>::infinity();
    constexpr float NOT_A_NUMBER = std::numeric_limits<float>::quiet_NaN();
    const auto level_of = [](const std::vector<std::array<float, 4>> &texels, uint32_t side)
    {
        scene::ImageLevel level;
        level.width = side;
        level.height = side;
        level.pixels.resize(texels.size() * sizeof(texels[0]));
        std::memcpy(level.pixels.data(), texels.data(), level.pixels.size());
        return level;
    };
    scene::Image image;
    image.format = scene::PixelFormat::RGBA32F;
    image.source_channels = scene::SourceChannels::RGBA;
    image.levels.push_back(level_of(
        { { 2.5f, -1.0f, 0.5f, 3.0f }, { INF, -INF, NOT_A_NUMBER, NOT_A_NUMBER }, {}, { 1.0f, 1.0f, 1.0f, 1.0f } }, 2
    ));
    const auto texel = [](const prep::PreparedImage &from, size_t level, size_t index)
    {
        std::array<float, 4> out = {};
        std::memcpy(out.data(), from.texels.data() + from.levels[level].offset + (index * sizeof(out)), sizeof(out));
        return out;
    };
    using Floats = std::array<float, 4>;
    // Mips made here and the file's own.
    for (const bool chain : { false, true })
    {
        if (chain)
        {
            image.levels.push_back(level_of({ { 4.0f, -4.0f, 0.25f, 4.0f } }, 1));
        }
        const prep::TextureResult result = prepare(with_image(image), { scene_use(0, true), scene_use(0, false) });
        ASSERT_EQ(result.images.size(), size_t{ 2 });
        const prep::PreparedImage &color = result.images[result.textures[0].image];
        const prep::PreparedImage &data = result.images[result.textures[1].image];
        ASSERT_TRUE((texel(color, 0, 0) == Floats{ 2.5f, 0.0f, 0.5f, 1.0f }));
        ASSERT_TRUE((texel(color, 0, 1) == Floats{ 65504.0f, 0.0f, 0.0f, 0.0f }));
        ASSERT_TRUE((texel(data, 0, 0) == Floats{ 1.0f, 0.0f, 0.5f, 1.0f }));
        ASSERT_TRUE((texel(data, 0, 1) == Floats{ 1.0f, 0.0f, 0.0f, 0.0f }));
        if (chain)
        {
            ASSERT_TRUE((texel(color, 1, 0) == Floats{ 4.0f, 0.0f, 0.25f, 1.0f }));
            ASSERT_TRUE((texel(data, 1, 0) == Floats{ 1.0f, 0.0f, 0.25f, 1.0f }));
        }
    }
}

TEST(prep_textures, rgba8_read_as_srgb_and_linear)
{
    scene::Scene s = with_image(flat(2, 2, { 50, 60, 70, 255 }));
    s.samplers.resize(2);
    const prep::TextureResult result = prepare(s, { scene_use(0, true, 0), scene_use(0, false, 1) });
    ASSERT_EQ(result.images.size(), size_t{ 1 });
    ASSERT_TRUE(result.images[0].format == prep::TexelFormat::RGBA8);
    ASSERT_TRUE(result.images[0].srgb);
    ASSERT_TRUE(result.images[0].linear);
    ASSERT_EQ(result.textures[0].image, 0u);
    ASSERT_EQ(result.textures[1].image, 0u);
}

TEST(prep_textures, bump_to_normal)
{
    // Heights rise 16 / 255 per texel. Clamping keeps the edges from wrapping onto the far side.
    const float slope = 16.0f / 255.0f;
    const auto u_ramp = [](uint32_t x, uint32_t) { return Texel{ static_cast<uint8_t>(x * 16), 0, 0, 255 }; };
    // Row 0 is the top (v = 1), so heights rising toward the top rise along v.
    const auto v_ramp = [](uint32_t, uint32_t y) { return Texel{ static_cast<uint8_t>((7 - y) * 16), 0, 0, 255 }; };
    scene::Scene s;
    s.images.push_back(rgba8(8, 8, u_ramp));
    s.images.push_back(rgba8(8, 8, v_ramp));
    s.images.push_back(flat(8, 8, { 100, 0, 0, 255 }));
    const std::array<uint8_t, 8> tent = { 0, 100, 200, 200, 100, 0, 0, 0 };
    s.images.push_back(rgba8(8, 8, [&](uint32_t x, uint32_t) { return Texel{ tent[x], 0, 0, 255 }; }));
    s.samplers.push_back(sampler_with(scene::Wrap::ClampToEdge, scene::Wrap::ClampToEdge));
    const prep::TextureResult result = prepare(
        s, { bump_use(0, 1.0f, 0), bump_use(1, 1.0f, 0), bump_use(2, 1.0f, 0), bump_use(0, 2.0f, 0), bump_use(0, 1.0f),
             bump_use(3, 20.0f, 0) }
    );
    ASSERT_EQ(result.images.size(), size_t{ 6 });
    for (const prep::PreparedImage &image : result.images)
    {
        ASSERT_TRUE(image.format == prep::TexelFormat::RGBA8);
        ASSERT_TRUE(image.linear);
        ASSERT_FALSE(image.srgb);
        ASSERT_EQ(image.levels.size(), size_t{ 4 });
    }
    // Rising along +u tilts the normal toward -u; rising along +v tilts it toward -v.
    expect_texel(at(result.images[0], 0, 3, 3), encoded_normal(-slope, 0.0f));
    ASSERT_TRUE(at(result.images[0], 0, 3, 3)[0] < 128);
    expect_texel(at(result.images[1], 0, 3, 3), encoded_normal(0.0f, -slope));
    ASSERT_TRUE(at(result.images[1], 0, 3, 3)[1] < 128);
    expect_texel(at(result.images[2], 0, 3, 3), { 128, 128, 255, 255 });
    expect_texel(at(result.images[2], 2, 1, 1), { 128, 128, 255, 255 });
    expect_texel(at(result.images[3], 0, 3, 3), encoded_normal(-2.0f * slope, 0.0f));

    // At the left edge a clamped ramp sees half the slope; a repeating one sees the far edge
    // (112) to its left, a drop that tilts the normal the other way.
    expect_texel(at(result.images[0], 0, 0, 3), encoded_normal(-slope / 2.0f, 0.0f));
    expect_texel(at(result.images[4], 0, 0, 3), encoded_normal(-(16.0f - 112.0f) / 255.0f / 2.0f, 0.0f));

    // Mips are renormalized: each texel decodes to a unit vector within 8-bit precision. Columns 2
    // and 3 of the tent slope opposite ways, so their plain average is only a quarter long.
    const Texel mip = at(result.images[5], 1, 1, 1);
    const float x = (static_cast<float>(mip[0]) / 127.5f) - 1.0f;
    const float y = (static_cast<float>(mip[1]) / 127.5f) - 1.0f;
    const float z = (static_cast<float>(mip[2]) / 127.5f) - 1.0f;
    ASSERT_NEAR(std::sqrt((x * x) + (y * y) + (z * z)), 1.0, 0.02);
}

TEST(prep_textures, shininess_map_matches_constant_mapping)
{
    const std::array<uint8_t, 4> values = { 0, 64, 128, 255 };
    scene::Scene s;
    s.source.format = "Wavefront OBJ";
    s.images.push_back(rgba8(4, 1, [&](uint32_t x, uint32_t) { return Texel{ values[x], values[x], values[x], 255 }; })
    );
    s.images[0].source_channels = scene::SourceChannels::Gray;
    s.textures.push_back(scene::Texture{});
    s.textures[0].image = 0;
    scene::Material material;
    material.model = scene::ShadingModel::Phong;
    material.phong = scene::Phong{};
    material.phong->shininess = 100.0f;
    material.phong->shininess_texture.texture = 0;
    s.materials.push_back(material);

    const prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
    const prep::TextureSlot &slot = materials.materials[1].roughness_texture;
    ASSERT_TRUE(slot.present());
    ASSERT_EQ(slot.channel, static_cast<uint32_t>(prep::Channel::R));
    const prep::TextureResult result = prep::prepare_textures(s, materials, 8, nullptr, nullptr);
    const prep::PreparedImage &image = result.images[result.textures[slot.texture].image];
    for (uint32_t x = 0; x < values.size(); ++x)
    {
        const float exponent = 100.0f * static_cast<float>(values[x]) / 255.0f;
        ASSERT_EQ(
            static_cast<int>(at(image, 0, x, 0)[0]), static_cast<int>(prep::unorm8(prep::phong_roughness(exponent)))
        );
    }
    // A full texel stands for the material's exponent itself.
    ASSERT_EQ(static_cast<int>(at(image, 0, 3, 0)[0]), static_cast<int>(prep::unorm8(prep::phong_roughness(100.0f))));
}

TEST(prep_textures, samplers)
{
    scene::Scene s = with_image(flat(1, 1, { 0, 0, 0, 255 }));
    s.samplers.resize(5);
    s.samplers[1].name = "same values as 0";
    s.samplers[2] = sampler_with(scene::Wrap::ClampToEdge, scene::Wrap::MirroredRepeat);
    s.samplers[2].mag = scene::Filter::Nearest;
    s.samplers[3].mip = scene::MipFilter::Nearest;
    s.samplers[4].mip = scene::MipFilter::None;
    s.samplers[4].min = scene::Filter::Linear;
    const prep::TextureResult result = prepare(
        s, { scene_use(0, true), scene_use(0, true, 0), scene_use(0, true, 1), scene_use(0, true, 2),
             scene_use(0, true, 3), scene_use(0, true, 4) }
    );
    ASSERT_EQ(result.images.size(), size_t{ 1 });
    ASSERT_EQ(result.samplers.size(), size_t{ 3 });
    const std::array<uint32_t, 6> expected = { 0, 0, 0, 1, 2, 0 };
    for (size_t i = 0; i < expected.size(); ++i)
    {
        ASSERT_EQ(result.textures[i].sampler, expected[i]);
    }

    // Unspecified filters are linear, with 8x anisotropy.
    const prep::Sampler &standard = result.samplers[0];
    ASSERT_TRUE(standard.mag == prep::Filter::Linear);
    ASSERT_TRUE(standard.min == prep::Filter::Linear);
    ASSERT_TRUE(standard.mip == prep::Filter::Linear);
    ASSERT_TRUE(standard.wrap_u == prep::Wrap::Repeat);
    ASSERT_TRUE(standard.wrap_v == prep::Wrap::Repeat);
    ASSERT_NEAR(standard.anisotropy, 8.0, 0.0);

    const prep::Sampler &nearest = result.samplers[1];
    ASSERT_TRUE(nearest.mag == prep::Filter::Nearest);
    ASSERT_TRUE(nearest.min == prep::Filter::Linear);
    ASSERT_TRUE(nearest.wrap_u == prep::Wrap::ClampToEdge);
    ASSERT_TRUE(nearest.wrap_v == prep::Wrap::MirroredRepeat);
    ASSERT_NEAR(nearest.anisotropy, 1.0, 0.0);

    ASSERT_TRUE(result.samplers[2].mip == prep::Filter::Nearest);
    ASSERT_NEAR(result.samplers[2].anisotropy, 1.0, 0.0);
}

TEST(prep_textures, max_anisotropy_caps_linear_samplers)
{
    scene::Scene s = with_image(flat(1, 1, { 0, 0, 0, 255 }));
    s.samplers.resize(2);
    s.samplers[1].mag = scene::Filter::Nearest;
    prep::MaterialResult materials;
    materials.textures = { scene_use(0, true, 0), scene_use(0, true, 1) };
    // The cap lowers 8 and never raises it; nearest samplers stay at 1 under any cap.
    const std::array<std::pair<uint32_t, float>, 4> cases = { { { 1, 1.0f }, { 4, 4.0f }, { 8, 8.0f }, { 16, 8.0f } } };
    for (const auto &[cap, expected] : cases)
    {
        scene::Scene copy = s;
        const prep::TextureResult result = prep::prepare_textures(copy, materials, cap, nullptr, nullptr);
        const prep::Sampler &linear = result.samplers[result.textures[0].sampler];
        const prep::Sampler &nearest = result.samplers[result.textures[1].sampler];
        ASSERT_NEAR(linear.anisotropy, expected, 0.0);
        ASSERT_TRUE(nearest.mag == prep::Filter::Nearest);
        ASSERT_NEAR(nearest.anisotropy, 1.0, 0.0);
    }
}

TEST(prep_textures, image_sharing)
{
    scene::Scene s = with_image(rgba8(
        4, 4, [](uint32_t x, uint32_t y)
        { return Texel{ static_cast<uint8_t>(x * 60), static_cast<uint8_t>(y * 60), 0, 255 }; }
    ));
    s.samplers.resize(3);
    s.samplers[1].mag = scene::Filter::Nearest;
    s.samplers[2] = sampler_with(scene::Wrap::ClampToEdge, scene::Wrap::ClampToEdge);
    // Two plain uses share the image. Bump maps share it with each other when the wrap and
    // scale agree, whatever the filters; shininess maps when the exponent and channel agree.
    const prep::TextureResult result = prepare(
        s, { scene_use(0, true, 0), scene_use(0, false, 1), bump_use(0, 1.0f, 0), bump_use(0, 1.0f, 1),
             bump_use(0, 1.0f, 2), bump_use(0, 2.0f, 0), shininess_use(0, 100.0f), shininess_use(0, 50.0f),
             shininess_use(0, 100.0f, prep::Channel::G), shininess_use(0, 100.0f) }
    );
    const std::array<uint32_t, 10> expected = { 0, 0, 1, 1, 2, 3, 4, 5, 6, 4 };
    ASSERT_EQ(result.textures.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
    {
        ASSERT_EQ(result.textures[i].image, expected[i]);
    }
    ASSERT_EQ(result.images.size(), size_t{ 7 });
    ASSERT_TRUE(result.images[0].srgb);
    ASSERT_TRUE(result.images[0].linear);
    ASSERT_FALSE(result.images[1].srgb);
    ASSERT_FALSE(result.images[4].srgb);
}

TEST(prep_textures, pool_size_does_not_change_bytes)
{
    // Large enough that rows split across the pool (65536 texels per range).
    const uint32_t width = 300;
    const uint32_t height = 520;
    uint32_t state = 12345;
    const auto noise = [&state](uint32_t, uint32_t)
    {
        state = (state * 1664525u) + 1013904223u;
        return Texel{ static_cast<uint8_t>(state >> 24u), static_cast<uint8_t>(state >> 16u),
                      static_cast<uint8_t>(state >> 8u), static_cast<uint8_t>(state >> 20u) };
    };
    scene::Scene s = with_image(rgba8(width, height, noise));
    scene::Image wide;
    wide.format = scene::PixelFormat::RGBA16;
    wide.source_channels = scene::SourceChannels::RGBA;
    wide.levels.push_back({ width, height, {} });
    for (size_t i = 0; i < size_t{ width } * height * 8; ++i)
    {
        state = (state * 1664525u) + 1013904223u;
        wide.levels[0].pixels.push_back(static_cast<uint8_t>(state >> 24u));
    }
    s.images.push_back(std::move(wide));
    prep::TextureUse masked = scene_use(0, true);
    masked.coverage_cutoffs = { 0.4f };
    prep::TextureUse masked16 = scene_use(1, true);
    masked16.coverage_cutoffs = { 0.6f };
    const std::vector<prep::TextureUse> uses = { masked, masked16, bump_use(0, 3.0f), shininess_use(0, 40.0f) };

    const prep::TextureResult serial = prepare(s, uses);
    for (const size_t threads : { size_t{ 1 }, size_t{ 8 } })
    {
        platform::ThreadPool pool(threads);
        const prep::TextureResult pooled = prepare(s, uses, &pool);
        ASSERT_EQ(pooled.images.size(), serial.images.size());
        for (size_t i = 0; i < serial.images.size(); ++i)
        {
            ASSERT_TRUE(pooled.images[i].format == serial.images[i].format);
            ASSERT_EQ(pooled.images[i].levels.size(), serial.images[i].levels.size());
            ASSERT_TRUE(pooled.images[i].texels == serial.images[i].texels);
        }
    }
}

TEST(prep_textures, progress_and_cancellation)
{
    scene::Scene s = with_image(flat(4, 4, { 1, 2, 3, 255 }));
    platform::Progress progress;
    const prep::TextureResult result =
        prepare(s, { scene_use(0, true), bump_use(0, 1.0f), shininess_use(0, 10.0f) }, nullptr, &progress);
    ASSERT_EQ(result.images.size(), size_t{ 3 });
    const platform::Progress::Snapshot snapshot = progress.snapshot();
    ASSERT_TRUE(std::string(snapshot.stage) == "textures");
    ASSERT_EQ(snapshot.done, uint64_t{ 3 });
    ASSERT_EQ(snapshot.total, uint64_t{ 3 });

    progress.cancel();
    const prep::TextureResult cancelled = prepare(s, { scene_use(0, true) }, nullptr, &progress);
    ASSERT_TRUE(cancelled.images.empty());
    ASSERT_TRUE(cancelled.samplers.empty());
    ASSERT_TRUE(cancelled.textures.empty());
}

TEST(prep_textures, frees_each_image_after_its_last_reader)
{
    // Image 0 feeds two jobs, its own texels and a derived normal map, so freeing it after the
    // first would leave the second reading nothing. Image 2 is also an image-based light's face,
    // which the environment step reads after textures.
    scene::Scene s = with_image(rgba8(
        4, 4, [](uint32_t x, uint32_t y)
        { return Texel{ static_cast<uint8_t>(x * 60), static_cast<uint8_t>(y * 60), 0, 255 }; }
    ));
    s.images.push_back(flat(2, 2, { 10, 20, 30, 255 }));
    s.images.push_back(flat(1, 1, { 40, 50, 60, 255 }));
    // A pool batches jobs up to an eighth of all source bytes; the large image lets the small ones
    // share a batch.
    s.images.push_back(flat(32, 32, { 70, 80, 90, 255 }));
    s.image_based_lights.emplace_back();
    s.image_based_lights[0].specular_images.push_back({ 2, 2, 2, 2, 2, 2 });
    const std::vector<prep::TextureUse> uses = { scene_use(0, true), bump_use(0, 1.0f), scene_use(1, false),
                                                 scene_use(2, false), scene_use(3, false) };
    platform::ThreadPool pool(4);
    for (platform::ThreadPool *p : { static_cast<platform::ThreadPool *>(nullptr), &pool })
    {
        scene::Scene shared = s;
        prep::MaterialResult materials;
        materials.textures = uses;
        const prep::TextureResult result = prep::prepare_textures(shared, materials, 8, p, nullptr);
        ASSERT_TRUE(shared.images[0].levels.empty());
        ASSERT_TRUE(shared.images[1].levels.empty());
        ASSERT_EQ(shared.images[2].levels.size(), size_t{ 1 });
        ASSERT_TRUE(shared.images[2].levels[0].pixels == s.images[2].levels[0].pixels);
        for (size_t i = 0; i < uses.size(); ++i)
        {
            const prep::TextureResult alone = prepare(s, { uses[i] });
            ASSERT_TRUE(result.images[result.textures[i].image].texels == alone.images[0].texels);
        }
    }
}

TEST(prep_textures, last_reader_takes_level_0_unchanged)
{
    // The last job to read an image moves level 0 into its chain instead of copying it. Odd
    // sizes put the RGBA8 tail and a short last row behind the moved bytes.
    const uint32_t width = 37;
    const uint32_t height = 23;
    uint32_t state = 777;
    const auto next = [&state]
    {
        state = (state * 1664525u) + 1013904223u;
        return state;
    };
    struct Case
    {
        scene::PixelFormat source;
        prep::TexelFormat prepared;
        bool srgb;
    };
    for (const Case c : { Case{ scene::PixelFormat::RGBA8, prep::TexelFormat::RGBA8, true },
                          Case{ scene::PixelFormat::RGBA16, prep::TexelFormat::RGBA16, false },
                          Case{ scene::PixelFormat::RGBA32F, prep::TexelFormat::RGBA32F, false } })
    {
        scene::Image image;
        image.format = c.source;
        image.source_channels = scene::SourceChannels::RGBA;
        image.levels.push_back({ width, height, {} });
        std::vector<uint8_t> &pixels = image.levels[0].pixels;
        const size_t texels = size_t{ width } * height;
        if (c.source == scene::PixelFormat::RGBA32F)
        {
            for (size_t i = 0; i < texels * 4; ++i)
            {
                const float value = static_cast<float>(next() >> 8u) / 16777216.0f;
                const auto *bytes = reinterpret_cast<const uint8_t *>(&value);
                pixels.insert(pixels.end(), bytes, bytes + sizeof(value));
            }
        }
        else
        {
            const size_t bytes = texels * (c.source == scene::PixelFormat::RGBA8 ? 4 : 8);
            for (size_t i = 0; i < bytes; ++i)
            {
                pixels.push_back(static_cast<uint8_t>(next() >> 24u));
            }
        }

        prep::PreparedImage expected;
        expected.format = c.prepared;
        expected.srgb = c.srgb;
        prep::lay_out_levels(expected, width, height);
        std::ranges::copy(pixels, expected.texels.begin());
        prep::generate_mips(expected, prep::MipOptions{ .srgb = c.srgb }, nullptr);

        scene::Scene s = with_image(std::move(image));
        prep::MaterialResult materials;
        materials.textures = { scene_use(0, c.srgb) };
        const prep::TextureResult result = prep::prepare_textures(s, materials, 8, nullptr, nullptr);
        ASSERT_EQ(result.images.size(), size_t{ 1 });
        ASSERT_TRUE(result.images[0].format == c.prepared);
        ASSERT_TRUE(result.images[0].texels == expected.texels);
    }
}

TEST(prep_textures, obj_fixture)
{
    // map_Bump on a BMP: one derived normal map.
    scene::Scene s = import_ok("tests/fixtures/bump_dome.obj");
    const prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
    const scene::ImageLevel &top = s.images[materials.textures[0].image].levels[0];
    const uint32_t longest = std::max(top.width, top.height);
    platform::ThreadPool pool(4);
    const prep::TextureResult result = prep::prepare_textures(s, materials, 8, &pool, nullptr);
    ASSERT_EQ(result.textures.size(), materials.textures.size());
    ASSERT_EQ(result.images.size(), size_t{ 1 });
    const prep::PreparedImage &image = result.images[0];
    ASSERT_TRUE(image.format == prep::TexelFormat::RGBA8);
    ASSERT_TRUE(image.linear);
    ASSERT_FALSE(image.srgb);
    ASSERT_EQ(image.levels.size(), static_cast<size_t>(std::bit_width(longest)));
    ASSERT_EQ(image.levels.back().width, 1u);
    ASSERT_EQ(image.levels.back().height, 1u);
}

TEST(prep_textures, gltf_fixtures)
{
    // The fixture's only image lights the scene; no material samples a texture.
    scene::Scene ibl = import_ok("tests/fixtures/ibl.gltf");
    const prep::MaterialResult ibl_materials = prep::prepare_materials(ibl, nullptr);
    const prep::TextureResult none = prep::prepare_textures(ibl, ibl_materials, 8, nullptr, nullptr);
    ASSERT_TRUE(none.images.empty());
    ASSERT_TRUE(none.textures.empty());

    // A masked triangle with a gray-alpha PNG base color and a nearest-filtered sampler.
    std::string bin;
    emit_tri_verts(bin);
    emit_uvs(bin, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f);
    const std::string buffer = b64encode(reinterpret_cast<const uint8_t *>(bin.data()), bin.size());
    const std::string png = b64encode(k_png8_gray_alpha_2x2, k_png8_gray_alpha_2x2_len);
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":0}]}],
"materials":[{"alphaMode":"MASK","alphaCutoff":0.4,"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
"textures":[{"source":0,"sampler":0}],"samplers":[{"magFilter":9728}],
"images":[{"uri":"data:image/png;base64,)" +
                             png + R"("}],
"buffers":[{"byteLength":60,"uri":"data:application/octet-stream;base64,)" +
                             buffer + R"("}],
"bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},
{"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}]})";
    const TmpFile file(tmp_path("rasterminal_prep_textures.gltf"), json);
    scene::Scene s = import_ok(file.path);
    const prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
    const prep::TextureResult result = prep::prepare_textures(s, materials, 8, nullptr, nullptr);
    ASSERT_EQ(result.images.size(), size_t{ 1 });
    ASSERT_EQ(result.samplers.size(), size_t{ 1 });
    ASSERT_TRUE(result.samplers[0].mag == prep::Filter::Nearest);
    ASSERT_NEAR(result.samplers[0].anisotropy, 1.0, 0.0);
    const prep::PreparedImage &image = result.images[0];
    ASSERT_TRUE(image.srgb);
    ASSERT_FALSE(image.linear);
    ASSERT_EQ(image.levels.size(), size_t{ 2 });
    // Level 0 is the decoded file: rows (10, 200) (40, 128) / (90, 255) (120, 0).
    expect_texel(at(image, 0, 0, 0), { 10, 10, 10, 200 });
    expect_texel(at(image, 0, 1, 1), { 120, 120, 120, 0 });
}
