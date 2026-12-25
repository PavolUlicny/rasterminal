#include "src/render/background.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

namespace render
{
    namespace
    {
        using dvec3 = std::array<double, 3>;

        dvec3 sub(const dvec3 &a, const dvec3 &b)
        {
            return { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
        }

        vec3 narrow(const dvec3 &v)
        {
            return { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) };
        }

        // The point at NDC (x, y) and depth z, in camera space.
        dvec3 unproject(const mat4 &inverse_projection, double x, double y, double z)
        {
            const std::array<double, 4> ndc = { x, y, z, 1.0 };
            std::array<double, 4> p{};
            for (size_t r = 0; r < 4; ++r)
            {
                for (size_t c = 0; c < 4; ++c)
                {
                    p[r] += static_cast<double>(inverse_projection.m[c][r]) * ndc[c];
                }
            }
            return { p[0] / p[3], p[1] / p[3], p[2] / p[3] };
        }
    } // namespace

    EnvironmentSource environment_source(const prep::Environment &environment) noexcept
    {
        if (!environment.background.levels.empty())
        {
            return EnvironmentSource::Equirect;
        }
        return environment.specular.levels.empty() ? EnvironmentSource::None : EnvironmentSource::Cube;
    }

    Background background_of(
        const frame::FrameDesc &frame, EnvironmentSource source, float environment_intensity, uint32_t equirect_height
    )
    {
        const frame::Look &look = frame.look;
        Background out;
        out.top = look.background_colors[0];
        out.bottom = look.background_colors[1];
        out.tone_mapper = look.tone_mapper;
        out.source = source;
        out.scale = static_cast<float>(
            std::exp2(static_cast<double>(look.exposure)) * static_cast<double>(look.environment_intensity) *
            static_cast<double>(environment_intensity)
        );
        switch (look.background)
        {
        case frame::Background::Color:
            out.mode = BackgroundMode::Color;
            break;
        case frame::Background::Gradient:
            out.mode = BackgroundMode::Gradient;
            break;
        case frame::Background::Environment:
            out.mode = BackgroundMode::Environment;
            break;
        }
        if (look.transparent_background)
        {
            out.mode = BackgroundMode::Transparent;
        }

        const frame::View &view = frame.view;
        if (view.render_width == 0 || view.render_height == 0)
        {
            return out;
        }
        // The camera-space ray through a pixel center is affine in the pixel position for the
        // projections frame makes, so three rays give it everywhere. Two depths on the ray give
        // its direction for perspective (both on the line through the eye) and orthographic
        // (both on a line along -Z) alike; reverse-Z puts the near plane at 1.
        const double width = view.render_width;
        const double height = view.render_height;
        const auto ray = [&](double px, double py)
        {
            const double x = ((2.0 * px) / width) - 1.0;
            const double y = 1.0 - ((2.0 * py) / height);
            return sub(unproject(view.inverse_projection, x, y, 0.5), unproject(view.inverse_projection, x, y, 1.0));
        };
        // The rays are as long as the near plane is close, so they are scaled to unit length at
        // the image center: a tiny near plane would otherwise make them too short to normalize.
        const dvec3 center = ray(width * 0.5, height * 0.5);
        const double unit =
            1.0 / std::sqrt((center[0] * center[0]) + (center[1] * center[1]) + (center[2] * center[2]));
        const auto scaled = [unit](const dvec3 &v) { return dvec3{ v[0] * unit, v[1] * unit, v[2] * unit }; };
        const dvec3 at_origin = ray(0.0, 0.0);
        const std::array<dvec3, 3> camera = { scaled(at_origin), scaled(sub(ray(1.0, 0.0), at_origin)),
                                              scaled(sub(ray(0.0, 1.0), at_origin)) };

        // Camera to world (the inverse view's rotation), then world to environment (the inverse,
        // so the transpose, of the environment's rotation).
        std::array<dvec3, 3> environment{};
        for (size_t k = 0; k < 3; ++k)
        {
            dvec3 world{};
            for (size_t r = 0; r < 3; ++r)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    world[r] += static_cast<double>(view.inverse_view.m[c][r]) * camera[k][c];
                }
            }
            for (size_t r = 0; r < 3; ++r)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    environment[k][r] += static_cast<double>(frame.environment_rotation.m[r][c]) * world[c];
                }
            }
        }
        out.ray_origin = narrow(environment[0]);
        out.ray_x = narrow(environment[1]);
        out.ray_y = narrow(environment[2]);
        if (equirect_height > 0)
        {
            // The rays o + x px + y py of a pixel cover the solid angle |o . (x cross y)| / |ray|^3. An
            // orthographic view's are parallel and cover none; the floor keeps its level finite.
            const auto &[o, x, y] = environment;
            const double volume = (o[0] * ((x[1] * y[2]) - (x[2] * y[1]))) + (o[1] * ((x[2] * y[0]) - (x[0] * y[2]))) +
                                  (o[2] * ((x[0] * y[1]) - (x[1] * y[0])));
            const double pixel = std::sqrt(std::max(std::abs(volume), 1e-30));
            const double texel = std::numbers::pi / equirect_height;
            out.equirect_level = static_cast<float>(std::log2(pixel / texel) - 0.5);
        }
        return out;
    }
} // namespace render
