#include "src/prep/environment.h"

#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/cube_map.h"
#include "src/prep/ggx.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/spherical_harmonics.h"
#include "src/prep/texture_mips.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

// Results must not depend on the pool size; see the CMake note on these files.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace prep
{
    namespace
    {
        using platform::Unexpected;

        constexpr uint32_t MAX_SOURCE_FACE = 512;
        // GGX samples per texel for specular levels 1 to 5. Level 1 holds most of the texels and
        // sets the time; the rougher levels are small and noisy, so they take more samples.
        constexpr std::array<uint32_t, SPECULAR_LEVELS - 1> PREFILTER_SAMPLES = { 64, 64, 128, 256, 512 };
        static_assert((SPECULAR_SIZE >> (SPECULAR_LEVELS - 1)) % LANES == 0, "every specular row fills whole lanes");
        constexpr float HALF_MAX = 65504.0f;
        constexpr size_t RGBA16F_BYTES = 8;
        // Source reads per pool range.
        constexpr size_t PREFILTER_GRAIN_READS = 16384;
        constexpr size_t ENCODE_GRAIN_TEXELS = 16384;
        constexpr size_t CONVERT_GRAIN_TEXELS = 16384;
        constexpr const char *CANCELLED = "cancelled";

        const std::array<float, 256> &srgb8_table()
        {
            static const std::array<float, 256> table = []
            {
                std::array<float, 256> out{};
                for (size_t i = 0; i < out.size(); ++i)
                {
                    out[i] = srgb_to_linear(static_cast<float>(i) / 255.0f);
                }
                return out;
            }();
            return table;
        }

        uint16_t load16(const uint8_t *bytes)
        {
            uint16_t value = 0;
            std::memcpy(&value, bytes, sizeof(value));
            return value;
        }

        float load32f(const uint8_t *bytes)
        {
            float value = 0.0f;
            std::memcpy(&value, bytes, sizeof(value));
            return value;
        }

        // Checked before any comparison: MSVC's /fp:fast lets NaN pass one.
        bool valid_radiance(const vec3 &c, uint32_t x, uint32_t y, const char *what, std::string &error)
        {
            const char *problem = nullptr;
            if (!std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z))
            {
                problem = " is not finite";
            }
            else if (c.x < 0.0f || c.y < 0.0f || c.z < 0.0f)
            {
                problem = " is negative";
            }
            else
            {
                return true;
            }
            error = std::string(what) + " texel (" + std::to_string(x) + ", " + std::to_string(y) + ")" + problem;
            return false;
        }

        // Texel i of a decoded level as linear RGB; RGBA8 and RGBA16 are sRGB.
        vec3 linear_texel(const scene::Image &image, size_t i)
        {
            const uint8_t *p = image.levels[0].pixels.data();
            switch (image.format)
            {
            case scene::PixelFormat::RGBA8:
            {
                const std::array<float, 256> &table = srgb8_table();
                return { table[p[(i * 4) + 0]], table[p[(i * 4) + 1]], table[p[(i * 4) + 2]] };
            }
            case scene::PixelFormat::RGBA16:
                return { srgb_to_linear(static_cast<float>(load16(p + (i * 8) + 0)) / 65535.0f),
                         srgb_to_linear(static_cast<float>(load16(p + (i * 8) + 2)) / 65535.0f),
                         srgb_to_linear(static_cast<float>(load16(p + (i * 8) + 4)) / 65535.0f) };
            case scene::PixelFormat::RGBA32F:
                return { load32f(p + (i * 16) + 0), load32f(p + (i * 16) + 4), load32f(p + (i * 16) + 8) };
            }
            return {};
        }

        platform::Expected<Equirect, std::string> to_equirect(const scene::Image &image, platform::ThreadPool *pool)
        {
            if (image.levels.empty())
            {
                return Unexpected{ std::string("environment image is not decoded") };
            }
            const scene::ImageLevel &level = image.levels[0];
            if (level.width != size_t{ level.height } * 2)
            {
                return Unexpected{ "environment image is " + std::to_string(level.width) + " by " +
                                   std::to_string(level.height) +
                                   "; an equirectangular image is twice as wide as tall" };
            }
            if (level.width < 4)
            {
                return Unexpected{ std::string("environment image is smaller than 4 by 2") };
            }
            Equirect out;
            out.width = level.width;
            out.height = level.height;
            out.texels.resize(size_t{ level.width } * level.height);
            const size_t grain = std::max<size_t>(1, CONVERT_GRAIN_TEXELS / level.width);
            // One error per range; the lowest range's is the first bad texel in row order.
            std::vector<std::string> errors((level.height + grain - 1) / grain);
            const auto rows = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t y = begin; y < end; ++y)
                {
                    for (uint32_t x = 0; x < level.width; ++x)
                    {
                        const size_t i = (y * level.width) + x;
                        out.texels[i] = linear_texel(image, i);
                        if (!valid_radiance(
                                out.texels[i], x, static_cast<uint32_t>(y), "environment", errors[begin / grain]
                            ))
                        {
                            return;
                        }
                    }
                }
            };
            if (pool == nullptr)
            {
                for (size_t begin = 0; begin < level.height; begin += grain)
                {
                    rows(begin, std::min<size_t>(level.height, begin + grain), 0);
                }
            }
            else
            {
                pool->parallel_for(level.height, grain, rows);
            }
            const auto failed = std::ranges::find_if(errors, [](const std::string &e) { return !e.empty(); });
            if (failed != errors.end())
            {
                return Unexpected{ std::move(*failed) };
            }
            return out;
        }

        // Values above the half-float maximum clamp only here, in what is stored.
        void store_rgba16f(const vec3 &c, uint8_t *out)
        {
            const std::array<uint16_t, 4> half = { float_to_half(std::min(c.x, HALF_MAX)),
                                                   float_to_half(std::min(c.y, HALF_MAX)),
                                                   float_to_half(std::min(c.z, HALF_MAX)), float_to_half(1.0f) };
            std::memcpy(out, half.data(), sizeof(half));
        }

        void store_texels(const std::vector<vec3> &texels, uint8_t *out, platform::ThreadPool *pool)
        {
            const auto body = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t i = begin; i < end; ++i)
                {
                    store_rgba16f(texels[i], out + (i * RGBA16F_BYTES));
                }
            };
            if (pool == nullptr)
            {
                body(0, texels.size(), 0);
            }
            else
            {
                pool->parallel_for(texels.size(), ENCODE_GRAIN_TEXELS, body);
            }
        }

        // An RGBA16F cube of `levels` levels from `size` down, its texels sized and zero.
        PreparedImage cube_layout(uint32_t size, size_t levels)
        {
            PreparedImage image;
            image.format = TexelFormat::RGBA16F;
            image.layers = 6;
            image.linear = true;
            size_t offset = 0;
            for (size_t k = 0; k < levels; ++k)
            {
                const uint32_t level_size = std::max<uint32_t>(1, size >> k);
                image.levels.push_back(MipLevel{ level_size, level_size, offset });
                offset += size_t{ level_size } * level_size * 6 * RGBA16F_BYTES;
            }
            image.texels.resize(offset);
            return image;
        }

        PreparedImage encode_cube(const FloatCube &cube, platform::ThreadPool *pool)
        {
            PreparedImage image = cube_layout(cube.size, cube.levels.size());
            for (size_t k = 0; k < cube.levels.size(); ++k)
            {
                store_texels(cube.levels[k], image.texels.data() + image.levels[k].offset, pool);
            }
            return image;
        }

        struct PrefilterSample
        {
            vec3 direction;      // around +z, the normal
            float weight = 0.0f; // N.L
            // The lod, clamped to the source chain, as the level read and the fraction to the next.
            uint32_t level = 0;
            float fraction = 0.0f;
        };

        // With N = V = R every texel of a level sees the same samples in its own frame. Each
        // reads the source at the level whose texels match the sample's solid angle (Krivanek and
        // Colbert 2008, "Real-time Shading with Filtered Importance Sampling"), without the paper's
        // +1 level bias: it over-blurs here (level 1 against a 1024-sample reference: 10.8% RMS
        // luminance error with the bias on both sides, 4.2% without).
        std::vector<PrefilterSample> prefilter_samples(float roughness, uint32_t count, const FloatCube &source)
        {
            const float alpha = roughness * roughness;
            const float source_texel = 4.0f * std::numbers::pi_v<float> /
                                       (6.0f * static_cast<float>(source.size) * static_cast<float>(source.size));
            const auto last = static_cast<float>(source.levels.size() - 1);
            std::vector<PrefilterSample> samples;
            for (uint32_t i = 0; i < count; ++i)
            {
                const vec3 h = sample_ggx(hammersley(i, count), alpha);
                const vec3 l = (h * (2.0f * h.z)) - vec3{ 0.0f, 0.0f, 1.0f };
                if (l.z <= 0.0f)
                {
                    continue;
                }
                // pdf(L) = D(h) (N.H) / (4 V.H), and V.H = N.H here.
                const float pdf = ggx_distribution(h.z, alpha) / 4.0f;
                const float sample_angle = 1.0f / (static_cast<float>(count) * pdf);
                const float lod = std::clamp(0.5f * std::log2(sample_angle / source_texel), 0.0f, last);
                const float base = std::floor(lod);
                samples.push_back(PrefilterSample{ normalize(l), l.z, static_cast<uint32_t>(base), lod - base });
            }
            return samples;
        }

        void set_lane(Vec3Lanes &lanes, size_t i, const vec3 &v)
        {
            lanes.x[i] = v.x;
            lanes.y[i] = v.y;
            lanes.z[i] = v.z;
        }

        // Runs `first` and `second` at once, or one after the other without a pool.
        template <class First, class Second>
        void run_both(platform::ThreadPool *pool, const First &first, const Second &second)
        {
            const auto jobs = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t job = begin; job < end; ++job)
                {
                    if (job == 0)
                    {
                        first();
                    }
                    else
                    {
                        second();
                    }
                }
            };
            if (pool == nullptr)
            {
                jobs(0, 2, 0);
            }
            else
            {
                pool->parallel_for(2, 1, jobs);
            }
        }

        template <class Stopped>
        void for_cube_rows(
            platform::ThreadPool *pool, uint32_t size, size_t reads_per_texel, const Stopped &stopped, const auto &row
        )
        {
            const size_t count = size_t{ size } * 6;
            const auto body = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                if (stopped())
                {
                    return;
                }
                for (size_t r = begin; r < end; ++r)
                {
                    row(static_cast<uint32_t>(r / size), static_cast<uint32_t>(r % size));
                }
            };
            if (pool == nullptr)
            {
                body(0, count, 0);
            }
            else
            {
                pool->parallel_for(count, std::max<size_t>(1, PREFILTER_GRAIN_READS / (size * reads_per_texel)), body);
            }
        }

        // Specular level 0: the source resampled to SPECULAR_SIZE, a mirror's reflection.
        template <class Stopped>
        void prefilter_mirror(
            const FloatCube &source, platform::ThreadPool *pool, const Stopped &stopped, PreparedImage &out
        )
        {
            const uint32_t size = out.levels[0].width;
            uint8_t *texels = out.texels.data() + out.levels[0].offset;
            for_cube_rows(
                pool, size, 1, stopped,
                [&](uint32_t face, uint32_t y)
                {
                    uint8_t *row = texels + ((((size_t{ face } * size) + y) * size) * RGBA16F_BYTES);
                    for (uint32_t x0 = 0; x0 < size; x0 += LANES)
                    {
                        Vec3Lanes n;
                        for (size_t i = 0; i < LANES; ++i)
                        {
                            set_lane(n, i, cube_texel_direction(size, face, x0 + static_cast<uint32_t>(i), y));
                        }
                        const Vec3Lanes value = sample_cube(source, 0, n);
                        for (size_t i = 0; i < LANES; ++i)
                        {
                            store_rgba16f(vec3{ value.x[i], value.y[i], value.z[i] }, row + ((x0 + i) * RGBA16F_BYTES));
                        }
                    }
                }
            );
        }

        // A GGX level of the specular cube: each texel's weighted sum of `samples` in its frame.
        template <class Stopped>
        void prefilter_level(
            const BorderedCube &bordered,
            const std::vector<PrefilterSample> &samples,
            platform::ThreadPool *pool,
            const Stopped &stopped,
            const MipLevel &level,
            PreparedImage &out
        )
        {
            const uint32_t size = level.width;
            uint8_t *texels = out.texels.data() + level.offset;
            // The same sum for every texel, in the order a texel would add it.
            const float weight = std::accumulate(
                samples.begin(), samples.end(), 0.0f, [](float sum, const PrefilterSample &s) { return sum + s.weight; }
            );
            for_cube_rows(
                pool, size, std::max<size_t>(1, samples.size()), stopped,
                [&](uint32_t face, uint32_t y)
                {
                    uint8_t *row = texels + ((((size_t{ face } * size) + y) * size) * RGBA16F_BYTES);
                    // LANES texels at a time, each lane one texel's frame and sum.
                    for (uint32_t x0 = 0; x0 < size; x0 += LANES)
                    {
                        FrameLanes frame;
                        for (size_t i = 0; i < LANES; ++i)
                        {
                            const vec3 n = cube_texel_direction(size, face, x0 + static_cast<uint32_t>(i), y);
                            const vec3 up =
                                std::fabs(n.z) < 0.999f ? vec3{ 0.0f, 0.0f, 1.0f } : vec3{ 1.0f, 0.0f, 0.0f };
                            const vec3 tangent = normalize(cross(up, n));
                            set_lane(frame.normal, i, n);
                            set_lane(frame.tangent, i, tangent);
                            set_lane(frame.bitangent, i, cross(n, tangent));
                        }
                        Vec3Lanes sum;
                        for (const PrefilterSample &s : samples)
                        {
                            add_bordered(bordered, s.level, s.fraction, frame, s.direction, s.weight, sum);
                        }
                        for (size_t i = 0; i < LANES; ++i)
                        {
                            store_rgba16f(
                                vec3{ sum.x[i], sum.y[i], sum.z[i] } / weight, row + ((x0 + i) * RGBA16F_BYTES)
                            );
                        }
                    }
                }
            );
        }

        // The specular cube from a source cube with its mip chain, stored as RGBA16F: level 0
        // resampled to SPECULAR_SIZE, then one GGX level per roughness step. Returns false when
        // stopped.
        template <class Stopped>
        bool prefilter(
            FloatCube source,
            platform::ThreadPool *pool,
            platform::Progress *progress,
            const Stopped &stopped,
            PreparedImage &out
        )
        {
            // Level 0 is a mirror and takes no samples; GGX at alpha 0 has no finite pdf.
            std::vector<std::vector<PrefilterSample>> level_samples(SPECULAR_LEVELS);
            size_t first_read = source.levels.size() - 1;
            for (uint32_t k = 1; k < SPECULAR_LEVELS; ++k)
            {
                level_samples[k] = prefilter_samples(
                    static_cast<float>(k) / static_cast<float>(SPECULAR_LEVELS - 1), PREFILTER_SAMPLES[k - 1], source
                );
                for (const PrefilterSample &s : level_samples[k])
                {
                    first_read = std::min<size_t>(first_read, s.level);
                }
            }
            BorderedCube bordered;
            // Level 0 reads only the source and the later levels only the borders, so the source is
            // freed beside level 1.
            run_both(
                pool, [&] { bordered = add_borders(source, first_read, pool); },
                [&]
                {
                    out = cube_layout(SPECULAR_SIZE, SPECULAR_LEVELS);
                    prefilter_mirror(source, pool, stopped, out);
                }
            );
            const auto level_done = [&]
            {
                if (stopped())
                {
                    return false;
                }
                if (progress != nullptr)
                {
                    progress->advance();
                }
                return true;
            };
            if (!level_done())
            {
                return false;
            }
            for (uint32_t k = 1; k < SPECULAR_LEVELS; ++k)
            {
                const auto level = [&]
                { prefilter_level(bordered, level_samples[k], pool, stopped, out.levels[k], out); };
                if (k == 1)
                {
                    run_both(pool, [&] { std::vector<std::vector<vec3>>().swap(source.levels); }, level);
                }
                else
                {
                    level();
                }
                if (!level_done())
                {
                    return false;
                }
            }
            return true;
        }

        PreparedImage encode_background(const Equirect &source, platform::ThreadPool *pool)
        {
            const uint32_t width = std::min(source.width, BACKGROUND_MAX_WIDTH);
            const uint32_t height = width / 2;
            std::vector<vec3> resized;
            const std::vector<vec3> *texels = &source.texels;
            if (width != source.width)
            {
                resized.resize(size_t{ width } * height);
                box_resample(source.texels.data(), source.width, source.height, resized.data(), width, height);
                texels = &resized;
            }
            PreparedImage image;
            image.format = TexelFormat::RGBA16F;
            image.linear = true;
            image.levels.push_back(MipLevel{ width, height, 0 });
            image.texels.resize(texels->size() * RGBA16F_BYTES);
            store_texels(*texels, image.texels.data(), pool);
            return image;
        }

        void set_irradiance(Environment &env, const Sh9 &radiance, const std::vector<vec3> &grid)
        {
            env.irradiance = radiance;
            const DerivedLight light = derive_light(grid, radiance);
            if (light.found)
            {
                env.light_direction = light.direction;
                env.light_color = light.color;
            }
            env.ambient = light.ambient;
        }

        std::string light_name(const scene::ImageBasedLight &light)
        {
            return light.name.empty() ? std::string("EXT_lights_image_based light")
                                      : "EXT_lights_image_based light \"" + light.name + "\"";
        }

        // A face texel as linear radiance; see decode_ibl_level for the encodings.
        bool ibl_texel(const scene::Image &image, size_t i, vec3 &out, std::string &error)
        {
            const uint8_t *p = image.levels[0].pixels.data();
            std::array<float, 4> c{};
            switch (image.format)
            {
            case scene::PixelFormat::RGBA8:
                for (size_t k = 0; k < 4; ++k)
                {
                    c[k] = static_cast<float>(p[(i * 4) + k]) / 255.0f;
                }
                break;
            case scene::PixelFormat::RGBA16:
                for (size_t k = 0; k < 4; ++k)
                {
                    c[k] = static_cast<float>(load16(p + (i * 8) + (k * 2))) / 65535.0f;
                }
                break;
            case scene::PixelFormat::RGBA32F:
                out = { load32f(p + (i * 16) + 0), load32f(p + (i * 16) + 4), load32f(p + (i * 16) + 8) };
                return true;
            }
            if (image.source_channels == scene::SourceChannels::RGBA)
            {
                if (c[3] <= 0.0f)
                {
                    error = "has an RGBD texel with alpha 0";
                    return false;
                }
                out = vec3{ c[0], c[1], c[2] } / c[3];
                return true;
            }
            out = { srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]) };
            return true;
        }
    } // namespace

    platform::Expected<std::vector<vec3>, std::string>
    decode_ibl_level(const scene::Scene &scene, const std::array<uint32_t, 6> &faces, uint32_t &size)
    {
        size = 0;
        std::vector<vec3> texels;
        for (uint32_t f = 0; f < faces.size(); ++f)
        {
            const std::string name = "face image " + std::to_string(faces[f]);
            if (faces[f] >= scene.images.size() || scene.images[faces[f]].levels.empty())
            {
                return Unexpected{ name + " is not decoded" };
            }
            const scene::Image &image = scene.images[faces[f]];
            const scene::ImageLevel &level = image.levels[0];
            if (level.width != level.height || (f > 0 && level.width != size))
            {
                return Unexpected{ name + " is " + std::to_string(level.width) + " by " + std::to_string(level.height) +
                                   "; the faces of a level are equal squares" };
            }
            size = level.width;
            texels.resize(size_t{ size } * size * 6);
            for (uint32_t y = 0; y < size; ++y)
            {
                for (uint32_t x = 0; x < size; ++x)
                {
                    // The file stores each face flipped about its vertical axis.
                    const size_t stored = (size_t{ y } * size) + (size - 1 - x);
                    vec3 &out = texels[(((size_t{ f } * size) + y) * size) + x];
                    std::string error;
                    if (!ibl_texel(image, stored, out, error))
                    {
                        return Unexpected{ std::string(name).append(" ").append(error) };
                    }
                    if (!valid_radiance(out, size - 1 - x, y, name.c_str(), error))
                    {
                        return Unexpected{ std::move(error) };
                    }
                }
            }
        }
        return texels;
    }

    platform::Expected<Environment, std::string>
    prepare_environment(scene::Image equirect, platform::ThreadPool *pool, platform::Progress *progress)
    {
        const auto stopped = [progress] { return progress != nullptr && progress->cancelled(); };
        if (stopped())
        {
            return Unexpected{ std::string(CANCELLED) };
        }
        // The image dies with the temporary, once converted.
        platform::Expected<Equirect, std::string> source = to_equirect(std::exchange(equirect, {}), pool);
        if (!source)
        {
            return Unexpected{ std::move(source.error()) };
        }
        // Stages: the source cube, the background, SH, each specular level. Everything that reads
        // the equirect comes first, so it is freed before prefiltering allocates.
        if (progress != nullptr)
        {
            progress->begin("environment", SPECULAR_LEVELS + 3);
        }
        const auto advance = [progress]
        {
            if (progress != nullptr)
            {
                progress->advance();
            }
        };

        // The source cube beside the background, which share only the equirect they read.
        FloatCube cube;
        Environment env;
        run_both(
            pool,
            [&]
            {
                cube = equirect_to_cube(*source, std::min(MAX_SOURCE_FACE, source->width / 4), pool);
                build_cube_mips(cube, pool);
                advance();
            },
            [&]
            {
                env.background = encode_background(*source, pool);
                advance();
            }
        );
        // Called here, not in run_both: LTO inlines it here into this file's strict floating point,
        // and from a lambda it stays a fast-math call whose sums round differently.
        const std::vector<vec3> grid = sh_grid(*source);
        set_irradiance(env, project_grid(grid), grid);
        advance();
        std::vector<vec3>().swap(source->texels);

        if (stopped() || !prefilter(std::move(cube), pool, progress, stopped, env.specular))
        {
            return Unexpected{ std::string(CANCELLED) };
        }
        return env;
    }

    platform::Expected<Environment, std::string> prepare_image_based_light(
        const scene::Scene &scene,
        const scene::ImageBasedLight &light,
        platform::ThreadPool *pool,
        std::vector<std::string> &notes
    )
    {
        const std::string name = light_name(light);
        if (light.specular_images.empty())
        {
            return Unexpected{ name + " has no specular images" };
        }
        const auto finite = [](const vec3 &c)
        { return std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z); };
        if (!std::ranges::all_of(light.irradiance_coefficients, finite))
        {
            return Unexpected{ name + " has a non-finite irradiance coefficient" };
        }

        // Shipped levels are usable as stored only when they are exactly the levels prefiltering
        // would make.
        bool shipped = light.specular_images.size() == SPECULAR_LEVELS;
        for (size_t k = 0; shipped && k < SPECULAR_LEVELS; ++k)
        {
            for (const uint32_t index : light.specular_images[k])
            {
                const bool fits = index < scene.images.size() && !scene.images[index].levels.empty() &&
                                  scene.images[index].levels[0].width == (SPECULAR_SIZE >> k);
                shipped = shipped && fits;
            }
        }

        Environment env;
        FloatCube cube;
        const size_t decoded_levels = shipped ? SPECULAR_LEVELS : 1;
        for (size_t k = 0; k < decoded_levels; ++k)
        {
            uint32_t size = 0;
            platform::Expected<std::vector<vec3>, std::string> level =
                decode_ibl_level(scene, light.specular_images[k], size);
            if (!level)
            {
                return Unexpected{ name + ": " + level.error() };
            }
            if (k == 0)
            {
                cube.size = size;
            }
            cube.levels.push_back(std::move(*level));
        }
        // The derived light splits off the radiance the file ships; its SH are irradiance only.
        const std::vector<vec3> grid = sh_grid(cube);
        if (shipped)
        {
            env.specular = encode_cube(cube, pool);
        }
        else
        {
            notes.push_back(
                name + " has " + std::to_string(light.specular_images.size()) + " levels from " +
                std::to_string(cube.size) + ", not " + std::to_string(SPECULAR_LEVELS) + " from " +
                std::to_string(SPECULAR_SIZE) + "; level 0 was resampled to " + std::to_string(SPECULAR_SIZE) +
                " and prefiltered"
            );
            build_cube_mips(cube, pool);
            prefilter(std::move(cube), pool, nullptr, [] { return false; }, env.specular);
        }

        // The extension stores irradiance SH ("spherical harmonic coefficients for irradiance");
        // Babylon.js, where it originates, applies only the Lambert 1 / pi to them
        // (EXT_lights_image_based.pure.ts, convertIrradianceToLambertianRadiance), so they are
        // already cosine-convolved. Dividing by the per-band factors gives radiance SH.
        set_irradiance(env, deconvolve_cosine(light.irradiance_coefficients), grid);
        env.rotation = light.rotation;
        env.intensity = light.intensity;
        return env;
    }
} // namespace prep
