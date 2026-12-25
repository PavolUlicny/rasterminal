#include "tests/test.h"

#include "src/import/environment.h"
#include "src/import/import.h"
#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/cube_map.h"
#include "src/prep/environment.h"
#include "src/prep/ggx.h"
#include "src/prep/panorama.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/spherical_harmonics.h"
#include "src/prep/texture_mips.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <thread>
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

    vec3 stored(const prep::Panorama &panorama, size_t level, uint32_t x, uint32_t y)
    {
        const prep::Panorama::Level &l = panorama.levels[level];
        return prep::rgb9e5_unpack(panorama.texels[l.first + (size_t{ y } * l.width) + x]);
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

    using Clock = std::chrono::steady_clock;

    double milliseconds(Clock::duration d)
    {
        return std::chrono::duration<double, std::milli>(d).count();
    }

    double median(std::vector<double> values)
    {
        std::ranges::sort(values);
        return values[values.size() / 2];
    }

    // Trilinear between the two levels around `lod`, clamped to the chain, from sample_cube's
    // bilinear reads.
    vec3 trilinear(const prep::FloatCube &cube, float lod, const vec3 &d)
    {
        const float clamped = std::clamp(lod, 0.0f, static_cast<float>(cube.levels.size() - 1));
        const float base = std::floor(clamped);
        const auto level = static_cast<size_t>(base);
        const vec3 fine = prep::sample_cube(cube, level, d);
        return clamped > base ? lerp(fine, prep::sample_cube(cube, level + 1, d), clamped - base) : fine;
    }

    // The source cube prepare_environment builds from an RGBA32F equirectangular image.
    prep::FloatCube source_cube(const scene::Image &image, platform::ThreadPool &pool)
    {
        prep::Equirect source;
        source.width = image.levels[0].width;
        source.height = image.levels[0].height;
        source.texels.resize(size_t{ source.width } * source.height);
        for (size_t i = 0; i < source.texels.size(); ++i)
        {
            std::array<float, 3> texel{};
            std::memcpy(texel.data(), image.levels[0].pixels.data() + (i * 16), sizeof(texel));
            source.texels[i] = { texel[0], texel[1], texel[2] };
        }
        prep::FloatCube cube = prep::equirect_to_cube(source, std::min(512U, source.width / 4), &pool);
        prep::build_cube_mips(cube, nullptr);
        return cube;
    }

    // Specular level `level` by the prefilter's scheme (GGX importance sampling, filtered
    // importance sampling, N.L weights) at `count` samples per texel, written independently of it.
    std::vector<vec3>
    reference_level(const prep::FloatCube &source, uint32_t level, uint32_t count, platform::ThreadPool &pool)
    {
        struct Sample
        {
            vec3 direction;
            float weight = 0.0f;
            float lod = 0.0f;
        };
        const float roughness = static_cast<float>(level) / static_cast<float>(prep::SPECULAR_LEVELS - 1);
        const float alpha = roughness * roughness;
        const auto source_size = static_cast<float>(source.size);
        const float source_texel = 4.0f * PI / (6.0f * source_size * source_size);
        std::vector<Sample> samples;
        for (uint32_t i = 0; i < count; ++i)
        {
            const vec3 h = prep::sample_ggx(prep::hammersley(i, count), alpha);
            const vec3 l = (h * (2.0f * h.z)) - vec3{ 0.0f, 0.0f, 1.0f };
            if (l.z > 0.0f)
            {
                const float pdf = prep::ggx_distribution(h.z, alpha) / 4.0f;
                const float solid_angle = 1.0f / (static_cast<float>(count) * pdf);
                samples.push_back(Sample{ normalize(l), l.z, 0.5f * std::log2(solid_angle / source_texel) });
            }
        }
        const uint32_t size = prep::SPECULAR_SIZE >> level;
        std::vector<vec3> out(size_t{ size } * size * 6);
        pool.parallel_for(
            size_t{ size } * 6, 1,
            [&](size_t begin, size_t end, size_t)
            {
                for (size_t row = begin; row < end; ++row)
                {
                    const auto face = static_cast<uint32_t>(row / size);
                    const auto y = static_cast<uint32_t>(row % size);
                    for (uint32_t x = 0; x < size; ++x)
                    {
                        const vec3 n = prep::cube_texel_direction(size, face, x, y);
                        const vec3 up = std::fabs(n.z) < 0.999f ? vec3{ 0, 0, 1 } : vec3{ 1, 0, 0 };
                        const vec3 tangent = normalize(cross(up, n));
                        const vec3 bitangent = cross(n, tangent);
                        vec3 sum;
                        float weight = 0.0f;
                        for (const Sample &s : samples)
                        {
                            const vec3 l =
                                (tangent * s.direction.x) + (bitangent * s.direction.y) + (n * s.direction.z);
                            sum += trilinear(source, s.lod, l) * s.weight;
                            weight += s.weight;
                        }
                        out[(row * size) + x] = sum / weight;
                    }
                }
            }
        );
        return out;
    }

    struct LevelError
    {
        double rms = 0.0; // of the relative luminance error
        double max = 0.0;
        size_t texels = 0;
    };

    // Relative luminance errors of the default environment's prefiltered levels 1 to 5 against
    // 1024-sample references, over texels brighter than 1% of the reference level's mean.
    std::vector<LevelError> default_environment_errors()
    {
        platform::ThreadPool pool(std::max(1U, std::thread::hardware_concurrency()));
        const scene::Image image = importer::default_environment();
        const prep::Environment env = prepare_ok(image, &pool);
        const prep::FloatCube source = source_cube(image, pool);
        std::vector<LevelError> errors;
        for (uint32_t level = 1; level < prep::SPECULAR_LEVELS; ++level)
        {
            const std::vector<vec3> got = stored_level(env.specular, level);
            const std::vector<vec3> reference = reference_level(source, level, 1024, pool);
            double mean = 0.0;
            for (const vec3 &r : reference)
            {
                mean += static_cast<double>(luminance(r));
            }
            mean /= static_cast<double>(reference.size());
            LevelError e;
            double squares = 0.0;
            for (size_t i = 0; i < reference.size(); ++i)
            {
                const auto want = static_cast<double>(luminance(reference[i]));
                if (want > 0.01 * mean)
                {
                    const double relative = std::fabs(static_cast<double>(luminance(got[i])) - want) / want;
                    squares += relative * relative;
                    e.max = std::max(e.max, relative);
                    ++e.texels;
                }
            }
            e.rms = std::sqrt(squares / static_cast<double>(e.texels));
            errors.push_back(e);
        }
        return errors;
    }

    // Milliseconds from the start of prepare_environment to each progress step, read by a
    // watcher thread so the timed code carries no instrumentation. Entry 0 is begin(), entry i
    // the i-th advance(); a step the watcher missed takes the time it was seen or the end.
    std::vector<double> progress_marks(const scene::Image &image, platform::ThreadPool &pool)
    {
        platform::Progress progress;
        std::atomic<bool> finished{ false };
        std::vector<Clock::time_point> marks;
        const Clock::time_point start = Clock::now();
        std::thread watcher(
            [&]
            {
                uint64_t seen = 0;
                bool begun = false;
                while (!finished.load(std::memory_order_acquire))
                {
                    const platform::Progress::Snapshot s = progress.snapshot();
                    const Clock::time_point now = Clock::now();
                    if (!begun && s.total > 0)
                    {
                        begun = true;
                        marks.push_back(now);
                    }
                    for (; begun && seen < s.done; ++seen)
                    {
                        marks.push_back(now);
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                }
            }
        );
        const platform::Expected<prep::Environment, std::string> env =
            prep::prepare_environment(image, &pool, &progress);
        const Clock::time_point end = Clock::now();
        finished.store(true, std::memory_order_release);
        watcher.join();
        ASSERT_TRUE(env.has_value());
        std::vector<double> out;
        for (size_t i = 0; i <= progress.snapshot().total; ++i)
        {
            out.push_back(milliseconds((i < marks.size() ? std::min(marks[i], end) : end) - start));
        }
        out.push_back(milliseconds(end - start));
        return out;
    }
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

// Odd face sizes down the chain (59, 29, 14, 7, 3, 1) and directions on every edge and corner
// put taps on all four sides of the border.
TEST(environment, bordered_reads_match_seam_reads)
{
    const prep::Equirect source = equirect(
        236, 118, [](const vec3 &d, uint32_t, uint32_t) { return vec3{ 1.0f + (d.x * d.y), 2.0f + d.z, 0.5f + d.y }; }
    );
    prep::FloatCube cube = prep::equirect_to_cube(source, 59, nullptr);
    prep::build_cube_mips(cube, nullptr);
    const prep::BorderedCube bordered = prep::add_borders(cube, 0, nullptr);
    std::vector<vec3> directions;
    for (const float a : { -1.0f, 0.0f, 1.0f })
    {
        for (const float b : { -1.0f, 0.0f, 1.0f })
        {
            for (const float c : { -1.0f, 0.0f, 1.0f })
            {
                if (a != 0.0f || b != 0.0f || c != 0.0f)
                {
                    directions.push_back(normalize(vec3{ a, b, c }));
                }
            }
        }
    }
    constexpr uint32_t SPIRAL = 2000;
    for (uint32_t i = 0; i < SPIRAL; ++i)
    {
        const float y = 1.0f - ((2.0f * (static_cast<float>(i) + 0.5f)) / static_cast<float>(SPIRAL));
        const float r = std::sqrt(1.0f - (y * y));
        const float phi = 2.39996323f * static_cast<float>(i);
        directions.emplace_back(r * std::cos(phi), y, r * std::sin(phi));
    }
    const auto last = static_cast<float>(cube.levels.size() - 1);
    for (const float lod : { 0.0f, 0.3f, 1.0f, 2.5f, 3.75f, last - 0.5f, last })
    {
        const float base = std::floor(lod);
        for (size_t first = 0; first < directions.size(); first += prep::LANES)
        {
            // A short last group repeats its first direction in the spare lanes.
            prep::Vec3Lanes lanes;
            for (size_t i = 0; i < prep::LANES; ++i)
            {
                const vec3 &d = directions[first + i < directions.size() ? first + i : first];
                lanes.x[i] = d.x;
                lanes.y[i] = d.y;
                lanes.z[i] = d.z;
            }
            const prep::Vec3Lanes got = prep::sample_bordered(bordered, static_cast<size_t>(base), lod - base, lanes);
            for (size_t i = 0; i < prep::LANES; ++i)
            {
                const vec3 d = { lanes.x[i], lanes.y[i], lanes.z[i] };
                assert_near({ got.x[i], got.y[i], got.z[i] }, trilinear(cube, lod, d), 1e-5f);
            }
        }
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
    ASSERT_EQ(env.background.levels.size(), size_t{ 7 });
    ASSERT_EQ(env.background.levels[0].width, 64u);
    for (const uint32_t word : env.background.texels)
    {
        assert_near(prep::rgb9e5_unpack(word), c, 2e-3f);
    }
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

// A sun in a sky over a black ground: the light takes the sun and little of the sky, so the
// ambient part still holds nearly the sky's irradiance on an upward surface, pi times its radiance.
TEST(environment, the_derived_light_leaves_the_sky_to_the_ambient_part)
{
    platform::ThreadPool pool(8);
    scene::Image image = float_image(
        128, 64, [](const vec3 &d, uint32_t, uint32_t) { return d.y > 0.0f ? vec3{ 1.0f, 1.0f, 1.0f } : vec3{}; }
    );
    set_float_texel(image, 80, 12, 5000.0f);
    const prep::Environment env = prepare_ok(image, &pool);
    ASSERT_TRUE(dot(env.light_direction, texel_direction(128, 64, 80, 12)) > 0.99f);
    const double sun = 5000.0 * (2.0 * std::numbers::pi / 128.0) *
                       (std::cos(std::numbers::pi * 12.0 / 64.0) - std::cos(std::numbers::pi * 13.0 / 64.0));
    const auto color = static_cast<double>(env.light_color.x);
    ASSERT_TRUE(color > 0.9 * sun && color < 1.2 * sun);
    const vec3 up = prep::irradiance_at(env.ambient, { 0.0f, 1.0f, 0.0f });
    ASSERT_TRUE(up.x > 0.8f * PI && up.x < 1.05f * PI);
    const vec3 toward = prep::irradiance_at(env.ambient, env.light_direction);
    ASSERT_TRUE(toward.x > 0.0f);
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

// The sun is above the half-float and RGB9E5 maximums: the stored images clamp it, the SH and the light keep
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

    ASSERT_NEAR(stored(bright.background, 0, 40, 10).x, prep::RGB9E5_MAX, 0.0);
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
        ASSERT_NEAR(stored(env.background, 0, 3, 3).x, linear, 1e-3);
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

// Rows far apart convert in different ranges on the pool; the error still names the first bad
// texel in row order.
TEST(environment, pool_reports_the_first_bad_texel)
{
    platform::ThreadPool pool(8);
    scene::Image image = float_image(256, 128, [](const vec3 &, uint32_t, uint32_t) { return vec3{ 1, 1, 1 }; });
    set_float_texel(image, 7, 120, -1.0f);
    set_float_texel(image, 9, 2, std::numeric_limits<float>::quiet_NaN());
    const auto error = [&]
    {
        const platform::Expected<prep::Environment, std::string> env = prep::prepare_environment(image, &pool, nullptr);
        ASSERT_FALSE(env.has_value());
        return env.error();
    };
    ASSERT_TRUE(error() == "environment texel (9, 2) is not finite");
    set_float_texel(image, 9, 2, 1.0f);
    ASSERT_TRUE(error() == "environment texel (7, 120) is negative");
}

// The background keeps the file's resolution, above any size it was once cut to, and a level 0
// texel is the file's.
TEST(environment, background_keeps_the_resolution_of_the_file)
{
    platform::ThreadPool pool(8);
    const auto checker = [](const vec3 &, uint32_t x, uint32_t y)
    { return (x + y) % 2 == 0 ? vec3{ 2.0f, 0.5f, 0.25f } : vec3{ 0.5f, 1.0f, 0.0f }; };
    const prep::Environment env = prepare_ok(float_image(3000, 1500, checker), &pool);
    const std::vector<prep::Panorama::Level> &levels = env.background.levels;
    // Odd sizes round down: 3000 by 1500 to 375 by 187 at level 3 and 1 by 1 at level 11.
    ASSERT_EQ(levels.size(), size_t{ 12 });
    size_t texels = 0;
    for (size_t k = 0; k < levels.size(); ++k)
    {
        ASSERT_EQ(levels[k].width, std::max(3000U >> k, 1U));
        ASSERT_EQ(levels[k].height, std::max(1500U >> k, 1U));
        ASSERT_EQ(levels[k].first, texels);
        texels += size_t{ levels[k].width } * levels[k].height;
    }
    ASSERT_EQ(env.background.texels.size(), texels);
    for (uint32_t i = 0; i < 1000; ++i)
    {
        const uint32_t x = (i * 7919) % 3000;
        const uint32_t y = (i * 104729) % 1500;
        assert_near(stored(env.background, 0, x, y), checker({}, x, y), 0.0f);
    }
    for (size_t k = 1; k < levels.size(); ++k)
    {
        // The checker's mean, within the format's step.
        assert_near(
            stored(env.background, k, levels[k].width / 3, levels[k].height / 2), { 1.25f, 0.75f, 0.125f }, 4e-3f
        );
    }
}

// A level's texel is the average of what it covers: four texels at the horizon, and near a pole
// the row's texels within a horizon texel's angle, but never more than halving had joined.
TEST(environment, background_levels_widen_toward_the_poles)
{
    constexpr uint32_t width = 256;
    constexpr uint32_t height = 128;
    // A vertical line, so a level's row shows the width it was averaged over.
    const prep::Environment env = prepare_ok(
        float_image(
            width, height,
            [](const vec3 &, uint32_t x, uint32_t) { return x == 128 ? vec3{ 1.0f, 1.0f, 1.0f } : vec3{}; }
        ),
        nullptr
    );
    for (uint32_t level = 1; level <= 4; ++level)
    {
        const prep::Panorama::Level &l = env.background.levels[level];
        for (uint32_t y = 0; y < l.height; ++y)
        {
            const double theta = std::numbers::pi * (y + 0.5) / l.height;
            const double box = std::min({ 1.0 / std::sin(theta), std::exp2(level), static_cast<double>(l.width) });
            double sum = 0.0;
            double peak = 0.0;
            uint32_t lit = 0;
            for (uint32_t x = 0; x < l.width; ++x)
            {
                const auto c = static_cast<double>(stored(env.background, level, x, y).x);
                sum += c;
                peak = std::max(peak, c);
                lit += c > 0.0 ? 1 : 0;
            }
            // Averaging along the row keeps the row's energy.
            ASSERT_NEAR(sum, std::exp2(-static_cast<double>(level)), 2e-3);
            ASSERT_NEAR(peak, std::exp2(-static_cast<double>(level)) / box, 2e-3 * peak);
            const double reach = std::ceil(((box - 1.0) * 0.5) - 1e-9);
            ASSERT_EQ(lit, static_cast<uint32_t>((2.0 * reach) + 1.0));
        }
    }
}

// The lighting of a file at least 4096 texels wide reads a halved level, so it still holds a single
// texel's energy, which point samples of the full file would mostly miss.
TEST(environment, large_file_light_keeps_a_single_texels_energy)
{
    platform::ThreadPool pool(8);
    constexpr uint32_t width = 4096;
    constexpr uint32_t height = 2048;
    prep::Equirect source{ width, height, std::vector<vec3>(size_t{ width } * height, vec3{ 0.1f, 0.1f, 0.1f }) };
    // Beside the texel that the source cube's bilinear reads would land on.
    constexpr uint32_t x = 2501;
    constexpr uint32_t y = 901;
    source.texels[(size_t{ y } * width) + x] = { 60000.0f, 60000.0f, 60000.0f };
    const prep::Environment env = prepare_ok(float_image(source), &pool);
    const double texel = (2.0 * std::numbers::pi / width) *
                         (std::cos(std::numbers::pi * y / height) - std::cos(std::numbers::pi * (y + 1.0) / height));
    const double want = 0.282095 * ((0.1 * 4.0 * std::numbers::pi) + (60000.0 * texel));
    ASSERT_NEAR(env.irradiance[0].x, want, 1e-3 * want);
    // Level 0 of the specular cube: the texel's energy over the whole sphere.
    double cube = 0.0;
    const uint32_t size = env.specular.levels[0].width;
    for (uint32_t face = 0; face < 6; ++face)
    {
        for (uint32_t t = 0; t < size; ++t)
        {
            for (uint32_t s = 0; s < size; ++s)
            {
                const double a = ((2.0 * (s + 0.5)) / size) - 1.0;
                const double b = ((2.0 * (t + 0.5)) / size) - 1.0;
                const double solid_angle = 4.0 / (size * size * std::pow(1.0 + (a * a) + (b * b), 1.5));
                cube += static_cast<double>(stored(env.specular, 0, face, s, t).x) * solid_angle;
            }
        }
    }
    ASSERT_NEAR(cube, (0.1 * 4.0 * std::numbers::pi) + (60000.0 * texel), 0.15 * 60000.0 * texel);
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

// The prefilter is deterministic, so these bounds are the measured errors of levels 1 to 5 with
// about 20% headroom: a speedup that adds noise or blur fails here. Levels 1 and 2 keep 64
// samples for time, which leaves them near 4% RMS.
TEST(default_environment, prefilter_stays_near_a_1024_sample_reference)
{
#ifdef NDEBUG
    constexpr std::array<LevelError, prep::SPECULAR_LEVELS - 1> BOUNDS = { {
        { .rms = 0.050, .max = 0.25 },
        { .rms = 0.041, .max = 0.17 },
        { .rms = 0.021, .max = 0.078 },
        { .rms = 0.012, .max = 0.038 },
        { .rms = 0.0077, .max = 0.033 },
    } };
    const std::vector<LevelError> errors = default_environment_errors();
    for (size_t i = 0; i < errors.size(); ++i)
    {
        if (errors[i].rms > BOUNDS[i].rms || errors[i].max > BOUNDS[i].max)
        {
            ASSERT_FAIL(
                "level " + std::to_string(i + 1) + ": RMS " + std::to_string(errors[i].rms) + ", max " +
                std::to_string(errors[i].max)
            );
        }
    }
#else
    SKIP("the references take about 130 million filtered reads; builds with NDEBUG run it");
#endif
}

// Decode plus prepare of the default environment at 16 threads and at 1, against a budget of
// 30 ms at 16, the stage split, and each prefiltered level's error against a 1024-sample
// reference. Prints only, and only with RASTERMINAL_TIMING set, since the medians take seconds.
// Minimums print beside the medians: other load on a shared machine moves them less. CPU time is
// std::clock, which is process time on POSIX.
TEST(default_environment, timing)
{
    if (std::getenv("RASTERMINAL_TIMING") == nullptr) // NOLINT(concurrency-mt-unsafe)
    {
        SKIP("set RASTERMINAL_TIMING to time decode and preparation");
    }
    constexpr size_t RUNS = 9;
    for (const size_t threads : { size_t{ 16 }, size_t{ 1 } })
    {
        platform::ThreadPool pool(threads);
        std::vector<double> decode;
        std::vector<double> prepare;
        std::vector<double> total;
        std::vector<double> cpu;
        for (size_t run = 0; run < RUNS; ++run)
        {
            const std::clock_t cpu_start = std::clock();
            const Clock::time_point start = Clock::now();
            const scene::Image image = importer::default_environment();
            const Clock::time_point decoded = Clock::now();
            const prep::Environment env = prepare_ok(image, &pool);
            const Clock::time_point end = Clock::now();
            cpu.push_back(1000.0 * static_cast<double>(std::clock() - cpu_start) / CLOCKS_PER_SEC);
            decode.push_back(milliseconds(decoded - start));
            prepare.push_back(milliseconds(end - decoded));
            total.push_back(milliseconds(end - start));
        }
        std::printf(
            "        pool %zu, median of %zu: decode %.1f ms, prepare %.1f ms, total %.1f ms, CPU %.1f ms\n", threads,
            RUNS, median(decode), median(prepare), median(total), median(cpu)
        );
        std::printf(
            "        pool %zu, minimum: decode %.1f ms, prepare %.1f ms, total %.1f ms, CPU %.1f ms\n", threads,
            std::ranges::min(decode), std::ranges::min(prepare), std::ranges::min(total), std::ranges::min(cpu)
        );
    }

    const scene::Image image = importer::default_environment();
    platform::ThreadPool pool(16);
    std::vector<std::vector<double>> marks(RUNS);
    for (std::vector<double> &m : marks)
    {
        m = progress_marks(image, pool);
    }
    const std::array<const char *, 11> stages = { "equirect conversion", "source cube and mips",    "SH and light",
                                                  "background chain",    "specular level 0",        "specular level 1",
                                                  "specular level 2",    "specular level 3",        "specular level 4",
                                                  "specular level 5",    "specular encode and rest" };
    ASSERT_EQ(marks[0].size(), stages.size());
    std::printf("        pool 16 stage split, median of %zu:\n", RUNS);
    for (size_t i = 0; i < stages.size(); ++i)
    {
        std::vector<double> spans(RUNS);
        for (size_t run = 0; run < RUNS; ++run)
        {
            spans[run] = marks[run][i] - (i == 0 ? 0.0 : marks[run][i - 1]);
        }
        std::printf("          %-30s %6.2f ms (minimum %.2f)\n", stages[i], median(spans), std::ranges::min(spans));
    }

    const std::vector<LevelError> errors = default_environment_errors();
    for (size_t i = 0; i < errors.size(); ++i)
    {
        std::printf(
            "        level %zu against 1024 samples: RMS %.3f%%, max %.3f%% over %zu texels\n", i + 1,
            100.0 * errors[i].rms, 100.0 * errors[i].max, errors[i].texels
        );
    }
}
