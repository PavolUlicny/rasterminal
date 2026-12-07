#include "tests/test.h"

#include "src/import/environment.h"
#include "src/import/import.h"
#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/cube_map.h"
#include "src/prep/environment.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/spherical_harmonics.h"
#include "src/prep/texture_mips.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace
{
    constexpr float PI = std::numbers::pi_v<float>;

    // The direction through the center of equirectangular texel (x, y), the inverse of
    // prep::equirect_uv.
    vec3 texel_direction(uint32_t width, uint32_t height, uint32_t x, uint32_t y)
    {
        const float theta = PI * (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        const float phi = 2.0f * PI * (((static_cast<float>(x) + 0.5f) / static_cast<float>(width)) - 0.5f);
        return { std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) };
    }

    template <class F> prep::Equirect equirect(uint32_t width, uint32_t height, F radiance)
    {
        prep::Equirect out;
        out.width = width;
        out.height = height;
        out.texels.resize(size_t{ width } * height);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                out.texels[(size_t{ y } * width) + x] = radiance(texel_direction(width, height, x, y), x, y);
            }
        }
        return out;
    }

    scene::Image float_image(const prep::Equirect &source)
    {
        scene::Image image;
        image.format = scene::PixelFormat::RGBA32F;
        image.source_channels = scene::SourceChannels::RGB;
        scene::ImageLevel level;
        level.width = source.width;
        level.height = source.height;
        level.pixels.resize(source.texels.size() * 16);
        for (size_t i = 0; i < source.texels.size(); ++i)
        {
            const std::array<float, 4> texel = { source.texels[i].x, source.texels[i].y, source.texels[i].z, 1.0f };
            std::memcpy(level.pixels.data() + (i * 16), texel.data(), 16);
        }
        image.levels.push_back(std::move(level));
        return image;
    }

    template <class F> scene::Image float_image(uint32_t width, uint32_t height, F radiance)
    {
        return float_image(equirect(width, height, radiance));
    }

    void set_float_texel(scene::Image &image, uint32_t x, uint32_t y, float value)
    {
        const size_t at = ((size_t{ y } * image.levels[0].width) + x) * 16;
        for (size_t c = 0; c < 3; ++c)
        {
            std::memcpy(image.levels[0].pixels.data() + at + (c * 4), &value, 4);
        }
    }

    vec3 stored(const prep::PreparedImage &image, size_t level, uint32_t layer, uint32_t x, uint32_t y)
    {
        const prep::MipLevel &l = image.levels[level];
        const size_t at = l.offset + (((((size_t{ layer } * l.height) + y) * l.width) + x) * 8);
        std::array<uint16_t, 4> half{};
        std::memcpy(half.data(), image.texels.data() + at, sizeof(half));
        return { prep::half_to_float(half[0]), prep::half_to_float(half[1]), prep::half_to_float(half[2]) };
    }

    // Every stored texel of one level, all layers.
    std::vector<vec3> stored_level(const prep::PreparedImage &image, size_t level)
    {
        std::vector<vec3> out;
        const prep::MipLevel &l = image.levels[level];
        for (uint32_t layer = 0; layer < image.layers; ++layer)
        {
            for (uint32_t y = 0; y < l.height; ++y)
            {
                for (uint32_t x = 0; x < l.width; ++x)
                {
                    out.push_back(stored(image, level, layer, x, y));
                }
            }
        }
        return out;
    }

    void assert_near(const vec3 &a, const vec3 &b, float tolerance)
    {
        ASSERT_NEAR(a.x, b.x, tolerance);
        ASSERT_NEAR(a.y, b.y, tolerance);
        ASSERT_NEAR(a.z, b.z, tolerance);
    }

    prep::Environment prepare_ok(const scene::Image &image, platform::ThreadPool *pool)
    {
        platform::Expected<prep::Environment, std::string> env = prep::prepare_environment(image, pool, nullptr);
        if (!env)
        {
            ASSERT_FAIL("prepare_environment failed: " + env.error());
        }
        return std::move(*env);
    }

    std::string prepare_error(const scene::Image &image)
    {
        const platform::Expected<prep::Environment, std::string> env =
            prep::prepare_environment(image, nullptr, nullptr);
        if (env)
        {
            ASSERT_FAIL("prepare_environment accepted a bad image");
        }
        return env.error();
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

    bool same_bits(const vec3 &a, const vec3 &b)
    {
        return std::bit_cast<uint32_t>(a.x) == std::bit_cast<uint32_t>(b.x) &&
               std::bit_cast<uint32_t>(a.y) == std::bit_cast<uint32_t>(b.y) &&
               std::bit_cast<uint32_t>(a.z) == std::bit_cast<uint32_t>(b.z);
    }

    float luminance(const vec3 &c)
    {
        return (0.2126f * c.x) + (0.7152f * c.y) + (0.0722f * c.z);
    }

    const std::array<vec3, 6> PRINCIPAL = {
        { { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 } }
    };
} // namespace

// The Sample Viewer's panorama layout: +X at the image center, +Z a quarter turn right of it,
// +Y on the top row.
TEST(environment, equirect_mapping_matches_the_sample_viewer)
{
    const std::array<std::array<float, 2>, 6> expected = {
        { { 0.5f, 0.5f }, { 1.0f, 0.5f }, { 0.5f, 0.0f }, { 0.5f, 1.0f }, { 0.75f, 0.5f }, { 0.25f, 0.5f } }
    };
    for (size_t f = 0; f < PRINCIPAL.size(); ++f)
    {
        const vec2 uv = prep::equirect_uv(PRINCIPAL[f]);
        // -X sits on the seam, where u is 0 or 1; the poles have no defined u.
        if (f == 1)
        {
            ASSERT_TRUE(std::fabs(uv.x - 1.0f) < 1e-6f || std::fabs(uv.x) < 1e-6f);
        }
        else if (f != 2 && f != 3)
        {
            ASSERT_NEAR(uv.x, expected[f][0], 1e-6);
        }
        ASSERT_NEAR(uv.y, expected[f][1], 1e-6);
    }
}

// A narrow lobe in each principal direction, and one off center, must peak at the texel the Vulkan
// face table puts it on. The off-center targets were worked out by hand from that table: with
// faces of 59, face coordinate -0.5 is texel 14 and +0.5 is texel 44.
TEST(environment, marked_texel_lands_on_its_face_and_texel)
{
    struct Case
    {
        vec3 direction;
        uint32_t face = 0;
        uint32_t x = 0;
        uint32_t y = 0;
    };
    const std::array<Case, 12> cases = { {
        { { 1, 0, 0 }, 0, 29, 29 },
        { { -1, 0, 0 }, 1, 29, 29 },
        { { 0, 1, 0 }, 2, 29, 29 },
        { { 0, -1, 0 }, 3, 29, 29 },
        { { 0, 0, 1 }, 4, 29, 29 },
        { { 0, 0, -1 }, 5, 29, 29 },
        { { 1, 0.5f, 0.5f }, 0, 14, 14 },
        { { -1, 0.5f, 0.5f }, 1, 44, 14 },
        { { 0.5f, 1, 0.5f }, 2, 44, 44 },
        { { 0.5f, -1, 0.5f }, 3, 44, 14 },
        { { 0.5f, 0.5f, 1 }, 4, 44, 14 },
        { { 0.5f, 0.5f, -1 }, 5, 14, 14 },
    } };
    for (const Case &c : cases)
    {
        const vec3 target = normalize(c.direction);
        const prep::Equirect source = equirect(
            236, 118,
            [&](const vec3 &d, uint32_t, uint32_t)
            {
                const float v = std::exp(60.0f * (dot(d, target) - 1.0f));
                return vec3{ v, v, v };
            }
        );
        const prep::FloatCube cube = prep::equirect_to_cube(source, 59, nullptr);
        const std::vector<vec3> &texels = cube.levels[0];
        const auto peak = static_cast<size_t>(
            std::ranges::max_element(texels, {}, [](const vec3 &t) { return t.x; }) - texels.begin()
        );
        ASSERT_EQ(peak / (size_t{ 59 } * 59), size_t{ c.face });
        ASSERT_EQ(peak % 59, size_t{ c.x });
        ASSERT_EQ((peak / 59) % 59, size_t{ c.y });
        ASSERT_TRUE(prep::cube_coord(target).face == c.face);
    }
}

// Linear across every seam, so a bilinear read that clamps at a face edge is off by about half a
// texel's change (0.012 here) while one that reads the neighbor face is not.
TEST(environment, bilinear_reads_cross_face_edges_and_corners)
{
    const auto f = [](const vec3 &d) { return 2.0f + d.z - d.x; };
    const prep::Equirect source = equirect(
        236, 118,
        [&](const vec3 &d, uint32_t, uint32_t)
        {
            const float v = f(d);
            return vec3{ v, v, v };
        }
    );
    const prep::FloatCube cube = prep::equirect_to_cube(source, 59, nullptr);
    const std::array<vec3, 6> directions = { {
        { 1, 0, 1 },
        { 1, 0.3f, -1 },
        { -1, 1, 0.2f },
        { 0.4f, -1, -1 },
        { 1, 1, 1 },
        { -1, -1, 1 },
    } };
    for (const vec3 &raw : directions)
    {
        const vec3 d = normalize(raw);
        const vec3 got = prep::sample_cube(cube, 0, d);
        ASSERT_NEAR(got.x, f(d), 3e-3);
        ASSERT_NEAR(got.x, prep::sample_equirect(source, prep::equirect_uv(d)).x, 3e-3);
    }
}

TEST(environment, constant_environment)
{
    const vec3 c = { 0.5f, 1.0f, 2.0f };
    platform::ThreadPool pool(8);
    const prep::Environment env =
        prepare_ok(float_image(64, 32, [&](const vec3 &, uint32_t, uint32_t) { return c; }), &pool);
    ASSERT_EQ(env.specular.levels.size(), size_t{ prep::SPECULAR_LEVELS });
    for (size_t k = 0; k < env.specular.levels.size(); ++k)
    {
        for (const vec3 &t : stored_level(env.specular, k))
        {
            assert_near(t, c, 2e-3f);
        }
    }
    // Only Y00 holds energy: c times its integral over the sphere, 0.282095 * 4 pi. The basis is
    // read at texel centers, so band 2 keeps a quadrature residue of about 5e-4 of Y00.
    const vec3 y00 = c * (0.282095f * 4.0f * PI);
    assert_near(env.irradiance[0], y00, 1e-4f);
    for (size_t k = 1; k < env.irradiance.size(); ++k)
    {
        assert_near(env.irradiance[k], {}, 1e-3f * std::max({ y00.x, y00.y, y00.z }));
    }
    for (const vec3 &n : PRINCIPAL)
    {
        assert_near(prep::irradiance_at(env.irradiance, n), c * PI, 1e-3f * PI * c.z);
    }
    assert_near(env.light_color, {}, 0.0f);
    assert_near(env.light_direction, { 0.0f, 1.0f, 0.0f }, 0.0f);
    for (size_t k = 0; k < env.irradiance.size(); ++k)
    {
        assert_near(env.ambient[k], env.irradiance[k], 0.0f);
    }
    ASSERT_EQ(env.background.levels.size(), size_t{ 1 });
    ASSERT_EQ(env.background.levels[0].width, 64u);
    assert_near(stored(env.background, 0, 0, 10, 20), c, 1e-3f);
    ASSERT_NEAR(env.intensity, 1.0, 0.0);
    ASSERT_NEAR(env.rotation.w, 1.0, 0.0);
}

TEST(environment, single_bright_texel_aims_the_light)
{
    platform::ThreadPool pool(8);
    scene::Image image =
        float_image(128, 64, [](const vec3 &, uint32_t, uint32_t) { return vec3{ 0.1f, 0.1f, 0.1f }; });
    set_float_texel(image, 80, 20, 500.0f);
    const prep::Environment env = prepare_ok(image, &pool);
    const vec3 target = texel_direction(128, 64, 80, 20);
    ASSERT_TRUE(dot(env.light_direction, target) > 0.99f);
    ASSERT_TRUE(env.light_color.x > 0.0f);
    const prep::Sh9 light = prep::directional_sh(env.light_direction, env.light_color);
    const std::array<vec3, 6> normals = { {
        { 1, 0, 0 },
        { 0, -1, 0 },
        normalize(vec3{ 1, 1, 1 }),
        target,
        normalize(vec3{ -0.3f, 0.2f, 0.9f }),
        normalize(vec3{ 0.5f, -0.7f, -0.2f }),
    } };
    for (const vec3 &n : normals)
    {
        const vec3 whole = prep::irradiance_at(env.irradiance, n);
        const vec3 parts = prep::irradiance_at(env.ambient, n) + prep::irradiance_at(light, n);
        assert_near(parts, whole, 1e-4f * std::max(1.0f, whole.x));
    }
}

TEST(environment, prefilter_smooths_with_roughness)
{
    platform::ThreadPool pool(8);
    const prep::Environment env = prepare_ok(
        float_image(
            128, 64,
            [](const vec3 &d, uint32_t, uint32_t) { return d.x > 0.0f ? vec3{ 4, 4, 4 } : vec3{ 0.25f, 0.25f, 0.25f }; }
        ),
        &pool
    );
    double previous = std::numeric_limits<double>::infinity();
    for (size_t k = 1; k < prep::SPECULAR_LEVELS; ++k)
    {
        const std::vector<vec3> texels = stored_level(env.specular, k);
        double mean = 0.0;
        for (const vec3 &t : texels)
        {
            mean += static_cast<double>(t.x);
        }
        mean /= static_cast<double>(texels.size());
        double variance = 0.0;
        for (const vec3 &t : texels)
        {
            const double deviation = static_cast<double>(t.x) - mean;
            variance += deviation * deviation;
        }
        variance /= static_cast<double>(texels.size());
        ASSERT_TRUE(variance < previous);
        previous = variance;
    }
}

// The sun is above the half-float maximum: the stored images clamp it, the SH and the light keep
// all of it. A 64 by 32 source is its own SH downsample, so the sun's share of Y00 is exact.
TEST(environment, sun_above_half_maximum_keeps_its_energy)
{
    platform::ThreadPool pool(8);
    const auto with_sun = [&](float sun)
    {
        scene::Image image =
            float_image(64, 32, [](const vec3 &, uint32_t, uint32_t) { return vec3{ 0.5f, 0.5f, 0.5f }; });
        set_float_texel(image, 40, 10, sun);
        return prepare_ok(image, &pool);
    };
    const prep::Environment bright = with_sun(1.0e6f);
    const prep::Environment clamped = with_sun(65504.0f);

    ASSERT_NEAR(stored(bright.background, 0, 0, 40, 10).x, 65504.0, 0.0);
    for (size_t k = 0; k < bright.specular.levels.size(); ++k)
    {
        for (const vec3 &t : stored_level(bright.specular, k))
        {
            ASSERT_TRUE(std::isfinite(t.x) && t.x <= 65504.0f);
        }
    }
    const double solid_angle = (2.0 * std::numbers::pi / 64.0) *
                               (std::cos(std::numbers::pi * 10.0 / 32.0) - std::cos(std::numbers::pi * 11.0 / 32.0));
    const double expected = 0.282095 * ((0.5 * 4.0 * std::numbers::pi) + ((1.0e6 - 0.5) * solid_angle));
    ASSERT_NEAR(bright.irradiance[0].x, expected, expected * 1e-4);
    ASSERT_TRUE(bright.light_color.x > 10.0f * clamped.light_color.x);
}

TEST(environment, inputs)
{
    // 8- and 16-bit sources are sRGB: code 128 is 0.2158605 linear.
    const float linear = prep::srgb_to_linear(128.0f / 255.0f);
    platform::ThreadPool pool(8);
    for (const scene::PixelFormat format : { scene::PixelFormat::RGBA8, scene::PixelFormat::RGBA16 })
    {
        scene::Image image;
        image.format = format;
        scene::ImageLevel level;
        level.width = 16;
        level.height = 8;
        const size_t bytes = format == scene::PixelFormat::RGBA8 ? 1 : 2;
        level.pixels.assign(size_t{ 16 } * 8 * 4 * bytes, 128);
        if (bytes == 2)
        {
            for (size_t i = 0; i < level.pixels.size(); i += 2)
            {
                const uint16_t code = 128 * 257;
                std::memcpy(level.pixels.data() + i, &code, 2);
            }
        }
        image.levels.push_back(std::move(level));
        const prep::Environment env = prepare_ok(image, &pool);
        ASSERT_NEAR(stored(env.background, 0, 0, 3, 3).x, linear, 1e-3);
        ASSERT_NEAR(env.irradiance[0].x, linear * 0.282095f * 4.0f * PI, 1e-3);
    }

    const auto gray = [](const vec3 &, uint32_t, uint32_t) { return vec3{ 1, 1, 1 }; };
    ASSERT_TRUE(prepare_error(float_image(30, 20, gray)).find("twice as wide as tall") != std::string::npos);
    scene::Image nan = float_image(16, 8, gray);
    set_float_texel(nan, 3, 1, std::numeric_limits<float>::quiet_NaN());
    ASSERT_TRUE(prepare_error(nan) == "environment texel (3, 1) is not finite");
    scene::Image inf = float_image(16, 8, gray);
    set_float_texel(inf, 0, 7, std::numeric_limits<float>::infinity());
    ASSERT_TRUE(prepare_error(inf) == "environment texel (0, 7) is not finite");
    scene::Image negative = float_image(16, 8, gray);
    set_float_texel(negative, 5, 2, -0.25f);
    ASSERT_TRUE(prepare_error(negative) == "environment texel (5, 2) is negative");
    ASSERT_TRUE(prepare_error(scene::Image{}) == "environment image is not decoded");
}

TEST(environment, background_is_capped)
{
    platform::ThreadPool pool(8);
    const prep::Environment env = prepare_ok(
        float_image(
            2560, 1280, [](const vec3 &, uint32_t x, uint32_t) { return x < 1280 ? vec3{ 2, 2, 2 } : vec3{ 1, 1, 1 }; }
        ),
        &pool
    );
    ASSERT_EQ(env.background.levels.size(), size_t{ 1 });
    ASSERT_EQ(env.background.levels[0].width, 2048u);
    ASSERT_EQ(env.background.levels[0].height, 1024u);
    ASSERT_EQ(env.background.texels.size(), size_t{ 2048 } * 1024 * 8);
    ASSERT_NEAR(stored(env.background, 0, 0, 100, 500).x, 2.0, 1e-3);
    ASSERT_NEAR(stored(env.background, 0, 0, 2000, 500).x, 1.0, 1e-3);
    // Source column 1280 starts exactly where destination column 1024 does, so neither mixes.
    ASSERT_NEAR(stored(env.background, 0, 0, 1023, 500).x, 2.0, 1e-3);
    ASSERT_NEAR(stored(env.background, 0, 0, 1024, 500).x, 1.0, 1e-3);
}

// Cube levels follow each other with the six faces of a level back to back.
TEST(environment, specular_layout)
{
    platform::ThreadPool pool(8);
    const prep::Environment env =
        prepare_ok(float_image(16, 8, [](const vec3 &d, uint32_t, uint32_t) { return vec3{ 1 + d.x, 1, 1 }; }), &pool);
    const prep::PreparedImage &s = env.specular;
    ASSERT_TRUE(s.format == prep::TexelFormat::RGBA16F);
    ASSERT_EQ(s.layers, 6u);
    ASSERT_TRUE(s.linear);
    ASSERT_FALSE(s.srgb);
    size_t offset = 0;
    for (size_t k = 0; k < s.levels.size(); ++k)
    {
        const uint32_t size = 256u >> k;
        ASSERT_EQ(s.levels[k].width, size);
        ASSERT_EQ(s.levels[k].height, size);
        ASSERT_EQ(s.levels[k].offset, offset);
        offset += size_t{ size } * size * 6 * 8;
    }
    ASSERT_EQ(s.levels.size(), size_t{ 6 });
    ASSERT_EQ(s.texels.size(), offset);
    // Alpha is 1 everywhere.
    std::array<uint16_t, 4> half{};
    std::memcpy(half.data(), s.texels.data() + s.levels[3].offset + (size_t{ 5 } * 32 * 32 * 8), sizeof(half));
    ASSERT_NEAR(prep::half_to_float(half[3]), 1.0, 0.0);
}

TEST(environment, ibl_fixture)
{
    const scene::Scene s = import_ok("tests/fixtures/ibl.gltf");
    ASSERT_EQ(s.image_based_lights.size(), size_t{ 1 });
    const scene::ImageBasedLight &light = s.image_based_lights[0];

    // Faces un-flipped and RGBD-decoded: our texel (x, y) is the file's (7 - x, y), RGB over A.
    uint32_t size = 0;
    const platform::Expected<std::vector<vec3>, std::string> level =
        prep::decode_ibl_level(s, light.specular_images[0], size);
    ASSERT_TRUE(level.has_value());
    ASSERT_EQ(size, 8u);
    for (uint32_t f = 0; f < 6; ++f)
    {
        const scene::Image &face = s.images[light.specular_images[0][f]];
        ASSERT_TRUE(face.source_channels == scene::SourceChannels::RGBA);
        for (uint32_t y = 0; y < 8; ++y)
        {
            for (uint32_t x = 0; x < 8; ++x)
            {
                const uint8_t *p = face.levels[0].pixels.data() + (((size_t{ y } * 8) + (7 - x)) * 4);
                const auto a = static_cast<float>(p[3]);
                const vec3 expected = { static_cast<float>(p[0]) / a, static_cast<float>(p[1]) / a,
                                        static_cast<float>(p[2]) / a };
                assert_near((*level)[(((size_t{ f } * 8) + y) * 8) + x], expected, 1e-6f);
            }
        }
    }

    std::vector<std::string> notes;
    platform::ThreadPool pool(8);
    const platform::Expected<prep::Environment, std::string> env =
        prep::prepare_image_based_light(s, light, &pool, notes);
    ASSERT_TRUE(env.has_value());
    // Four levels from 8: level 0 is resampled and prefiltered, which the note says.
    ASSERT_EQ(notes.size(), size_t{ 1 });
    ASSERT_TRUE(notes[0].find("resampled to 256 and prefiltered") != std::string::npos);
    ASSERT_EQ(env->specular.levels.size(), size_t{ 6 });
    ASSERT_EQ(env->specular.levels[0].width, 256u);
    ASSERT_TRUE(env->background.levels.empty());
    ASSERT_TRUE(env->background.texels.empty());
    // The file stores irradiance SH; the environment keeps radiance SH.
    for (size_t k = 0; k < 9; ++k)
    {
        const float factor = prep::COSINE_LOBE[k == 0 ? 0 : (k < 4 ? 1 : 2)];
        assert_near(env->irradiance[k] * factor, light.irradiance_coefficients[k], 1e-5f);
    }
    // The fixture's sky is brightest overhead and its sun is up.
    ASSERT_TRUE(env->light_direction.y > 0.8f);
    ASSERT_NEAR(env->intensity, light.intensity, 0.0);
    ASSERT_NEAR(env->rotation.x, light.rotation.x, 0.0);
    ASSERT_NEAR(env->rotation.w, light.rotation.w, 0.0);
}

// Six levels halving from 256 are what prefiltering makes, so they are stored as the file has them.
TEST(environment, ibl_shipped_levels_are_kept)
{
    scene::Scene s;
    scene::ImageBasedLight light;
    light.intensity = 2.5f;
    light.rotation = { 0.0, 0.6, 0.0, 0.8 };
    light.irradiance_coefficients[0] = { 3.0f, 3.0f, 3.0f };
    for (uint32_t k = 0; k < 6; ++k)
    {
        const uint32_t size = 256u >> k;
        std::array<uint32_t, 6> faces{};
        for (uint32_t f = 0; f < 6; ++f)
        {
            scene::Image image;
            image.format = scene::PixelFormat::RGBA32F;
            image.source_channels = scene::SourceChannels::RGB;
            scene::ImageLevel l;
            l.width = size;
            l.height = size;
            l.pixels.resize(size_t{ size } * size * 16);
            for (uint32_t i = 0; i < size * size; ++i)
            {
                // Distinct per level, face and column, so a flip or a swap shows.
                const std::array<float, 4> texel = { static_cast<float>(k), static_cast<float>(f),
                                                     static_cast<float>(i % size), 1.0f };
                std::memcpy(l.pixels.data() + (size_t{ i } * 16), texel.data(), 16);
            }
            image.levels.push_back(std::move(l));
            faces[f] = static_cast<uint32_t>(s.images.size());
            s.images.push_back(std::move(image));
        }
        light.specular_images.push_back(faces);
    }
    std::vector<std::string> notes;
    const platform::Expected<prep::Environment, std::string> env =
        prep::prepare_image_based_light(s, light, nullptr, notes);
    ASSERT_TRUE(env.has_value());
    ASSERT_TRUE(notes.empty());
    for (uint32_t k = 0; k < 6; ++k)
    {
        const uint32_t size = 256u >> k;
        const vec3 t = stored(env->specular, k, 4, 1, size - 1);
        assert_near(t, { static_cast<float>(k), 4.0f, static_cast<float>(size - 2) }, 0.0f);
    }
    ASSERT_NEAR(env->intensity, 2.5, 0.0);
    ASSERT_NEAR(env->rotation.y, 0.6, 0.0);
    ASSERT_NEAR(env->irradiance[0].x, 3.0 / std::numbers::pi, 1e-6);
}

TEST(environment, pool_size_does_not_change_the_bytes)
{
    scene::Image image = float_image(
        64, 32, [](const vec3 &d, uint32_t, uint32_t) { return vec3{ 1.0f + d.x, 0.5f + (0.5f * d.y), 2.0f - d.z }; }
    );
    set_float_texel(image, 12, 9, 300.0f);
    const prep::Environment serial = prepare_ok(image, nullptr);
    platform::ThreadPool one(1);
    platform::ThreadPool eight(8);
    for (platform::ThreadPool *pool : { &one, &eight })
    {
        const prep::Environment env = prepare_ok(image, pool);
        ASSERT_TRUE(env.specular.texels == serial.specular.texels);
        ASSERT_TRUE(env.background.texels == serial.background.texels);
        for (size_t k = 0; k < env.irradiance.size(); ++k)
        {
            ASSERT_TRUE(same_bits(env.irradiance[k], serial.irradiance[k]));
            ASSERT_TRUE(same_bits(env.ambient[k], serial.ambient[k]));
        }
        ASSERT_TRUE(same_bits(env.light_color, serial.light_color));
        ASSERT_TRUE(same_bits(env.light_direction, serial.light_direction));
    }
}

TEST(environment, progress_and_cancellation)
{
    const scene::Image image = float_image(16, 8, [](const vec3 &, uint32_t, uint32_t) { return vec3{ 1, 1, 1 }; });
    platform::Progress progress;
    ASSERT_TRUE(prep::prepare_environment(image, nullptr, &progress).has_value());
    const platform::Progress::Snapshot done = progress.snapshot();
    ASSERT_TRUE(std::string(done.stage) == "environment");
    ASSERT_EQ(done.done, done.total);
    ASSERT_TRUE(done.total > 0);

    platform::Progress cancelled;
    cancelled.cancel();
    const platform::Expected<prep::Environment, std::string> env =
        prep::prepare_environment(image, nullptr, &cancelled);
    ASSERT_FALSE(env.has_value());
    ASSERT_TRUE(env.error() == "cancelled");
}

TEST(brdf, known_values)
{
    platform::ThreadPool pool(8);
    const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
    ASSERT_TRUE(table->format == prep::TexelFormat::RGBA16F);
    ASSERT_EQ(table->levels.size(), size_t{ 1 });
    ASSERT_EQ(table->levels[0].width, 128u);
    ASSERT_EQ(table->levels[0].height, 128u);
    ASSERT_EQ(table->texels.size(), size_t{ 128 } * 128 * 8);
    const auto entry = [&](uint32_t x, uint32_t y)
    {
        std::array<uint16_t, 4> half{};
        std::memcpy(half.data(), table->texels.data() + (((size_t{ y } * 128) + x) * 8), sizeof(half));
        return std::array<float, 4>{ prep::half_to_float(half[0]), prep::half_to_float(half[1]),
                                     prep::half_to_float(half[2]), prep::half_to_float(half[3]) };
    };
    // Head-on and smooth: a mirror reflects F0 whole.
    const std::array<float, 4> mirror = entry(127, 0);
    ASSERT_NEAR(mirror[0], 1.0, 0.01);
    ASSERT_NEAR(mirror[1], 0.0, 0.01);
    ASSERT_NEAR(mirror[2], 0.0, 0.0);
    ASSERT_NEAR(mirror[3], 1.0, 0.0);
    // N.V 0.5 and roughness 0.5, against a brute-force integral of the same BRDF over the
    // hemisphere (2000 by 4000 directions): 0.8334 and 0.0215.
    const std::array<float, 4> middle = entry(64, 64);
    ASSERT_NEAR(middle[0], 0.8334, 0.01);
    ASSERT_NEAR(middle[1], 0.0215, 0.002);
    // At grazing view the Fresnel term carries a smooth surface's whole reflection; roughness
    // moves it from the bias to the scale.
    std::array<float, 4> previous = entry(0, 0);
    for (uint32_t y = 8; y < 128; y += 8)
    {
        const std::array<float, 4> e = entry(0, y);
        ASSERT_TRUE(e[0] > previous[0]);
        ASSERT_TRUE(e[1] < previous[1]);
        previous = e;
    }
}

TEST(brdf, computed_once)
{
    platform::ThreadPool pool(4);
    const std::shared_ptr<const prep::PreparedImage> first = prep::brdf_table(nullptr);
    ASSERT_TRUE(first.get() == prep::brdf_table(&pool).get());
}

TEST(default_environment, decodes_and_prepares)
{
    const scene::Image image = importer::default_environment();
    ASSERT_TRUE(image.format == scene::PixelFormat::RGBA32F);
    ASSERT_EQ(image.levels.size(), size_t{ 1 });
    ASSERT_EQ(image.levels[0].width, 1024u);
    ASSERT_EQ(image.levels[0].height, 512u);
    platform::ThreadPool pool(8);
    const prep::Environment env = prepare_ok(image, &pool);
    ASSERT_EQ(env.background.levels[0].width, 1024u);
    ASSERT_TRUE(luminance(prep::irradiance_at(env.irradiance, { 0.0f, 1.0f, 0.0f })) > 0.0f);
    ASSERT_TRUE(env.light_color.x >= 0.0f && env.light_color.y >= 0.0f && env.light_color.z >= 0.0f);
}
