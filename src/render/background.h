#pragma once

// The per-frame values of the background, which pixels without geometry show, computed once on the
// host so the CPU and GPU backends start every pixel from the same floats.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"

#include <cstdint>

namespace render
{
    enum class BackgroundMode : uint8_t
    {
        Color,
        Gradient,
        Environment,
        Transparent, // alpha 0 and color 0 in every pixel
    };

    // Where an environment's background radiance comes from (prep::Environment).
    enum class EnvironmentSource : uint8_t
    {
        None, // no environment: zero radiance
        Equirect,
        Cube, // EXT_lights_image_based: specular level 0
    };

    [[nodiscard]] EnvironmentSource environment_source(const prep::Environment &environment) noexcept;

    struct Background
    {
        BackgroundMode mode = BackgroundMode::Color;
        vec3 top = { 0.0f, 0.0f, 0.0f }; // sRGB; the color, or the gradient's top
        vec3 bottom = { 0.0f, 0.0f, 0.0f };

        // The environment-space ray through render pixel center (px, py), unnormalized:
        // ray_origin + ray_x * px + ray_y * py. Rows run top to bottom.
        vec3 ray_origin = { 0.0f, 0.0f, -1.0f };
        vec3 ray_x = { 0.0f, 0.0f, 0.0f };
        vec3 ray_y = { 0.0f, 0.0f, 0.0f };
        // 2^EV times the look's and the environment's intensity, so the exposed radiance 2^EV L is
        // this times the environment's sample.
        float scale = 1.0f;
        // The mip level of the equirectangular background whose texels match a pixel's footprint where
        // the ray has length 1, less half a level: a trilinear read of the matching level blurs, and
        // half a level finer came closest to supersampled images.
        float equirect_level = 0.0f;
        frame::ToneMapper tone_mapper = frame::ToneMapper::KhronosNeutral;
        EnvironmentSource source = EnvironmentSource::None;
    };

    // `source` and `environment_intensity` describe frame.look.environment in the uploaded scene;
    // the source is None when the scene has no such environment. `equirect_height` is the height of
    // its background's level 0 as the backend holds it, 0 without one.
    [[nodiscard]] Background background_of(
        const frame::FrameDesc &frame, EnvironmentSource source, float environment_intensity, uint32_t equirect_height
    );
} // namespace render
