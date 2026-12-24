#pragma once

// The tests of the equirectangular background, which run alike on both backends
// (test_cpu_shading.cpp and test_gpu_shading.cpp): frames that show nothing else, against the
// background's mip chain read in double at the level each pixel's solid angle asks for.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "tests/render/environments.h"
#include "tests/render/refraction_cases.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <string>

namespace background_cases
{
    using refraction_cases::D3;
    using refraction_cases::Pixels;

    // An eye that looks down -Z, turned up by `pitch` and then left by `yaw`, radians.
    struct View
    {
        const char *name = "";
        uint32_t width = 0;
        uint32_t height = 0;
        double yfov = 1.0;
        double yaw = 0.0;
        double pitch = 0.0;

        [[nodiscard]] std::array<D3, 3> axes() const
        {
            const double cy = std::cos(yaw);
            const double sy = std::sin(yaw);
            const double cp = std::cos(pitch);
            const double sp = std::sin(pitch);
            return { D3{ cy, 0.0, -sy }, D3{ sy * sp, cp, cy * sp }, D3{ sy * cp, -sp, cy * cp } };
        }

        // The unit direction through render position (px, py), in pixels from the top left corner.
        [[nodiscard]] D3 direction(double px, double py) const
        {
            const double t = std::tan(yfov / 2.0);
            const double x = ((2.0 * px / width) - 1.0) * t * width / height;
            const double y = (1.0 - (2.0 * py / height)) * t;
            const auto [right, up, back] = axes();
            D3 d{};
            for (size_t c = 0; c < 3; ++c)
            {
                d.at(c) = (right.at(c) * x) + (up.at(c) * y) - back.at(c);
            }
            const double length = std::hypot(d[0], d[1], d[2]);
            return { d[0] / length, d[1] / length, d[2] / length };
        }

        // The solid angle of the pixel around (px, py), by differences of unit directions.
        [[nodiscard]] double solid_angle(double px, double py) const
        {
            constexpr double h = 0.01;
            const D3 left = direction(px - h, py);
            const D3 right = direction(px + h, py);
            const D3 above = direction(px, py - h);
            const D3 below = direction(px, py + h);
            const D3 u = { right[0] - left[0], right[1] - left[1], right[2] - left[2] };
            const D3 v = { below[0] - above[0], below[1] - above[1], below[2] - above[2] };
            return std::hypot(
                       (u[1] * v[2]) - (u[2] * v[1]), (u[2] * v[0]) - (u[0] * v[2]), (u[0] * v[1]) - (u[1] * v[0])
                   ) /
                   (4.0 * h * h);
        }
    };

    inline frame::FrameDesc frame_of(const View &view)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Environment;
        f.look.environment = 0;
        f.look.tone_mapper = frame::ToneMapper::None;
        frame::View &v = f.view;
        v.projection = perspective_reverse_z(
            static_cast<float>(view.yfov), static_cast<float>(view.width) / static_cast<float>(view.height), 0.01f
        );
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        const std::array<D3, 3> axes = view.axes();
        for (size_t k = 0; k < 3; ++k)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                v.inverse_view.m[k][c] = static_cast<float>(axes.at(k).at(c));
                v.view.m[c][k] = static_cast<float>(axes.at(k).at(c));
            }
        }
        v.znear = 0.01f;
        v.render_width = view.width;
        v.render_height = view.height;
        v.output_width = view.width;
        v.output_height = view.height;
        return f;
    }

    // Radiance unrelated between neighboring texels, in [0.1, 0.9], so a wrong level, texel or
    // weight shows.
    inline vec3 noise(uint32_t x, uint32_t y)
    {
        uint32_t h = (x * 73856093U) ^ (y * 19349663U);
        h = (h ^ (h >> 15U)) * 2246822519U;
        h = (h ^ (h >> 13U)) * 3266489917U;
        h ^= h >> 16U;
        const auto channel = [h](uint32_t shift)
        { return 0.1f + (0.8f * static_cast<float>((h >> shift) & 1023U) / 1023.0f); };
        return { channel(0), channel(10), channel(20) };
    }

    inline constexpr uint32_t PANORAMA_HEIGHT = 256;

    inline prep::PreparedScene noise_scene()
    {
        prep::PreparedScene scene;
        prep::Environment env;
        env.background = render_test::panorama_of(2 * PANORAMA_HEIGHT, PANORAMA_HEIGHT, noise);
        scene.environments.push_back(std::move(env));
        return scene;
    }

    // Every pixel shows the chain at its footprint's level, less the half level of
    // render::Background::equirect_level: magnified and minified, across the seam at -X, at both
    // poles, and in a wide view whose level changes from the center to the corners. `tolerance` is
    // in codes.
    inline void footprints(render::Backend &backend, int tolerance)
    {
        const double quarter = std::numbers::pi / 2.0;
        const prep::PreparedScene scene = noise_scene();
        const prep::Panorama &panorama = scene.environments[0].background;
        refraction_cases::upload(backend, scene);
        for (const View &view :
             { View{ "magnified", 80, 60, 0.2, 0.3, 0.2 }, View{ "minified", 80, 60, 2.0, 0.3, 0.2 },
               View{ "far minified", 24, 18, 1.6, -0.7, -0.4 }, View{ "magnified seam", 80, 60, 0.2, quarter, 0.1 },
               View{ "minified seam", 48, 36, 1.0, quarter, 0.0 }, View{ "magnified top", 80, 60, 0.2, 0.0, quarter },
               View{ "minified top", 48, 36, 1.2, 0.3, quarter },
               View{ "minified bottom", 48, 36, 1.2, 0.3, -quarter } })
        {
            const Pixels image = refraction_cases::pixels_of(backend.render(frame_of(view)));
            for (uint32_t y = 0; y < view.height; ++y)
            {
                for (uint32_t x = 0; x < view.width; ++x)
                {
                    const double texels =
                        std::sqrt(view.solid_angle(x + 0.5, y + 0.5)) * PANORAMA_HEIGHT / std::numbers::pi;
                    const D3 want =
                        render_test::panorama_at(panorama, view.direction(x + 0.5, y + 0.5), std::log2(texels) - 0.5);
                    refraction_cases::expect_codes(
                        image.at(x, y), want, tolerance,
                        std::string(view.name) + " at " + std::to_string(x) + "," + std::to_string(y)
                    );
                }
            }
        }
    }

    // The rays of an orthographic view are parallel, so every pixel shows the point ahead, from the
    // file's own texels.
    inline void orthographic(render::Backend &backend, int tolerance)
    {
        const prep::PreparedScene scene = noise_scene();
        refraction_cases::upload(backend, scene);
        const View view{ "orthographic", 40, 30, 1.0, 0.3, 0.2 };
        frame::FrameDesc f = frame_of(view);
        f.view.projection = orthographic_reverse_z(2.0f, 40.0f / 30.0f, 0.01f, 100.0f);
        const std::optional<mat4> inverse_projection = inverse(f.view.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        f.view.inverse_projection = *inverse_projection;
        const Pixels image = refraction_cases::pixels_of(backend.render(f));
        const D3 want = render_test::panorama_at(scene.environments[0].background, view.direction(20.0, 15.0), 0.0);
        for (uint32_t y = 0; y < view.height; ++y)
        {
            for (uint32_t x = 0; x < view.width; ++x)
            {
                refraction_cases::expect_codes(image.at(x, y), want, tolerance, view.name);
            }
        }
    }

    // A minified background, at a pole too, is closer to the average over each pixel than single samples of the
    // file are, which would also shimmer as the view turns.
    inline void minified_error(render::Backend &backend)
    {
        const prep::PreparedScene scene = noise_scene();
        const prep::Panorama &panorama = scene.environments[0].background;
        refraction_cases::upload(backend, scene);
        for (const View &view : { View{ "average", 40, 30, 1.6, 0.4, 0.3 },
                                  View{ "average at the top", 40, 30, 1.0, 0.4, std::numbers::pi / 2.0 } })
        {
            const Pixels image = refraction_cases::pixels_of(backend.render(frame_of(view)));
            constexpr uint32_t samples = 8;
            double shown = 0.0;
            double single = 0.0;
            for (uint32_t y = 0; y < view.height; ++y)
            {
                for (uint32_t x = 0; x < view.width; ++x)
                {
                    double average = 0.0;
                    for (uint32_t j = 0; j < samples; ++j)
                    {
                        for (uint32_t i = 0; i < samples; ++i)
                        {
                            const D3 d = view.direction(x + ((i + 0.5) / samples), y + ((j + 0.5) / samples));
                            average += render_test::panorama_at(panorama, d, 0.0)[1] / (samples * samples);
                        }
                    }
                    const double got = refraction_cases::decoded(image.at(x, y))[1];
                    const double sample = render_test::panorama_at(panorama, view.direction(x + 0.5, y + 0.5), 0.0)[1];
                    shown += (got - average) * (got - average);
                    single += (sample - average) * (sample - average);
                }
            }
            if (!(shown < 0.2 * single))
            {
                ASSERT_FAIL(
                    std::string(view.name) + ": squared error " + std::to_string(shown) + ", single samples " +
                    std::to_string(single)
                );
            }
        }
    }
} // namespace background_cases
