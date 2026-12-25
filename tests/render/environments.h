#pragma once

#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/platform/thread_pool.h"
#include "src/prep/cube_map.h"
#include "src/prep/environment.h"
#include "src/prep/panorama.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/image.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace render_test
{
    using Direction = std::array<double, 3>;
    using Radiance = std::array<double, 3>;

    // An equirectangular RGBA32F image `width` texels wide of the radiance `sky(direction)`,
    // prepared as an environment, with prep's orientation (+Y on the top row, +X at the horizontal
    // center).
    inline prep::Environment environment_of(
        const std::function<Radiance(const Direction &)> &sky, platform::ThreadPool &pool, uint32_t width = 128
    )
    {
        const uint32_t height = width / 2;
        const double pi = std::numbers::pi;
        scene::Image image;
        image.format = scene::PixelFormat::RGBA32F;
        image.levels.push_back({ width, height, std::vector<uint8_t>(size_t{ width } * height * 16) });
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const double theta = pi * (y + 0.5) / height;
                const double phi = 2.0 * pi * (((x + 0.5) / width) - 0.5);
                const Radiance c =
                    sky({ std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) });
                const std::array<float, 4> texel = { static_cast<float>(c[0]), static_cast<float>(c[1]),
                                                     static_cast<float>(c[2]), 1.0f };
                std::memcpy(image.levels[0].pixels.data() + (((size_t{ y } * width) + x) * 16), texel.data(), 16);
            }
        }
        platform::Expected<prep::Environment, std::string> prepared = prep::prepare_environment(image, &pool, nullptr);
        if (!prepared)
        {
            ASSERT_FAIL(prepared.error());
        }
        return std::move(*prepared);
    }

    // A background of the radiance `color(x, y)` per texel, with its whole mip chain.
    inline prep::Panorama
    panorama_of(uint32_t width, uint32_t height, const std::function<vec3(uint32_t, uint32_t)> &color)
    {
        prep::Equirect image{ width, height, std::vector<vec3>(size_t{ width } * height) };
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                image.texels[(size_t{ y } * width) + x] = color(x, y);
            }
        }
        prep::Panorama out = prep::panorama_layout(width, height);
        for (size_t level = 0; level < out.levels.size(); ++level)
        {
            if (level > 0)
            {
                image = prep::halve(image, nullptr);
            }
            prep::store_level(out, level, image, nullptr);
        }
        return out;
    }

    // `panorama` along `d`, a unit vector, in double: bilinear in the two levels around `level`,
    // wrapping in u and clamping in v.
    inline Radiance panorama_at(const prep::Panorama &panorama, const Direction &d, double level)
    {
        const double pi = std::numbers::pi;
        const double u = 0.5 + (std::atan2(d[2], d[0]) / (2.0 * pi));
        const double v = std::acos(std::clamp(d[1], -1.0, 1.0)) / pi;
        const auto bilinear = [&](size_t k)
        {
            const prep::Panorama::Level &l = panorama.levels[k];
            const double fx = (u * l.width) - 0.5;
            const double fy = (v * l.height) - 0.5;
            Radiance sum{};
            for (int64_t j = 0; j < 2; ++j)
            {
                for (int64_t i = 0; i < 2; ++i)
                {
                    const int64_t x = (static_cast<int64_t>(std::floor(fx)) + i + l.width) % l.width;
                    const int64_t y = std::clamp<int64_t>(static_cast<int64_t>(std::floor(fy)) + j, 0, l.height - 1);
                    const double ax = fx - std::floor(fx);
                    const double ay = fy - std::floor(fy);
                    const double weight = (i == 0 ? 1.0 - ax : ax) * (j == 0 ? 1.0 - ay : ay);
                    const vec3 c =
                        prep::rgb9e5_unpack(panorama.texels[l.first + static_cast<size_t>((y * l.width) + x)]);
                    sum[0] += weight * static_cast<double>(c.x);
                    sum[1] += weight * static_cast<double>(c.y);
                    sum[2] += weight * static_cast<double>(c.z);
                }
            }
            return sum;
        };
        const double clamped = std::clamp(level, 0.0, static_cast<double>(panorama.levels.size() - 1));
        const auto fine = static_cast<size_t>(clamped);
        const double fraction = clamped - static_cast<double>(fine);
        const Radiance a = bilinear(fine);
        const Radiance b = bilinear(std::min(fine + 1, panorama.levels.size() - 1));
        return { a[0] + ((b[0] - a[0]) * fraction), a[1] + ((b[1] - a[1]) * fraction),
                 a[2] + ((b[2] - a[2]) * fraction) };
    }

    // An environment of the same radiance in every direction: one of radiance 1, scaled by its intensity.
    // Preparing one takes longer than most tests that light a scene with it, so all of them share it.
    inline prep::Environment uniform_environment(float radiance, platform::ThreadPool &pool)
    {
        static const prep::Environment white =
            environment_of([](const Direction &) { return Radiance{ 1.0, 1.0, 1.0 }; }, pool, 64);
        prep::Environment out = white;
        out.intensity = radiance;
        return out;
    }

    // Sky light with a sun around the direction (0.3, 1, -0.4). Tests share it, as they do
    // uniform_environment.
    inline const prep::Environment &sun_environment()
    {
        static const prep::Environment environment = []
        {
            const double norm = std::sqrt((0.3 * 0.3) + 1.0 + (0.4 * 0.4));
            const Direction toward = { 0.3 / norm, 1.0 / norm, -0.4 / norm };
            const auto sky = [&](const Direction &d)
            {
                const double cosine = (d[0] * toward[0]) + (d[1] * toward[1]) + (d[2] * toward[2]);
                const double radiance = cosine > 0.97 ? 60.0 : 0.3 + (0.1 * d[1]);
                return Radiance{ radiance, radiance * 0.95, radiance * 0.9 };
            };
            platform::ThreadPool pool(4);
            return environment_of(sky, pool);
        }();
        return environment;
    }
} // namespace render_test
