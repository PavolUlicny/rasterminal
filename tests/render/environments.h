#pragma once

#include "src/platform/expected.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/scene/image.h"
#include "tests/test.h"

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

    // An environment of the same radiance in every direction.
    inline prep::Environment uniform_environment(float radiance, platform::ThreadPool &pool)
    {
        const auto r = static_cast<double>(radiance);
        return environment_of([r](const Direction &) { return Radiance{ r, r, r }; }, pool, 64);
    }
} // namespace render_test
