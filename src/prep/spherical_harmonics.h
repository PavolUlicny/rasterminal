#pragma once

// Order-2 spherical harmonics of environment radiance and the shadow light derived from them
// (PLAN 5.6.1 and 6.4).

#include "src/math/linalg.h"
#include "src/prep/cube_map.h"

#include <array>
#include <cstdint>
#include <numbers>
#include <vector>

namespace prep
{
    // Nine RGB coefficients in the order sh_basis gives.
    using Sh9 = std::array<vec3, 9>;

    // Real SH without the Condon-Shortley phase, Y00 = 0.282095, in the order Y00, Y1-1 (y),
    // Y10 (z), Y11 (x), Y2-2 (xy), Y2-1 (yz), Y20 (3z^2 - 1), Y21 (xz), Y22 (x^2 - y^2): the
    // order and signs of EXT_lights_image_based's irradianceCoefficients, as Babylon.js reads
    // them (SphericalHarmonics.FromArray). `d` is a unit vector.
    [[nodiscard]] std::array<float, 9> sh_basis(const vec3 &d);

    // The 64 by 32 grid of radiance the SH are projected from and the derived light is split off,
    // row-major from the +Y pole, texel centers at equal steps of latitude and longitude.
    inline constexpr uint32_t SH_WIDTH = 64;
    inline constexpr uint32_t SH_HEIGHT = 32;

    // An equirectangular image's box downsample to the grid.
    [[nodiscard]] std::vector<vec3> sh_grid(const Equirect &image);

    // A cube's level 0 read at the grid's texel centers.
    [[nodiscard]] std::vector<vec3> sh_grid(const FloatCube &cube);

    // The radiance SH of a grid, each texel weighted by its solid angle.
    [[nodiscard]] Sh9 project_grid(const std::vector<vec3> &grid);

    // Clamped-cosine convolution per band (Ramamoorthi and Hanrahan 2001, "An Efficient
    // Representation for Irradiance Environment Maps"): radiance SH times these is irradiance SH.
    // Environment SH are stored as radiance; the factors are applied only by convolve_cosine,
    // which irradiance_at calls, and removed by deconvolve_cosine for files that store irradiance.
    inline constexpr std::array<float, 3> COSINE_LOBE = { std::numbers::pi_v<float>,
                                                          2.0f * std::numbers::pi_v<float> / 3.0f,
                                                          std::numbers::pi_v<float> / 4.0f };

    [[nodiscard]] Sh9 convolve_cosine(const Sh9 &radiance);
    [[nodiscard]] Sh9 deconvolve_cosine(const Sh9 &irradiance);

    // Irradiance at the unit normal `n` from radiance SH.
    [[nodiscard]] vec3 irradiance_at(const Sh9 &radiance, const vec3 &n);

    // Radiance SH of a directional light of `color` arriving from the unit vector `direction`.
    [[nodiscard]] Sh9 directional_sh(const vec3 &direction, const vec3 &color);

    struct DerivedLight
    {
        bool found = false;
        vec3 direction = { 0.0f, 1.0f, 0.0f }; // toward the light
        vec3 color = { 0.0f, 0.0f, 0.0f };
        Sh9 ambient = {}; // radiance SH with the light's projection removed
    };

    // The shadow-casting part of an environment, split off its radiance `grid`: within 20 degrees
    // of the brightest texel, each texel's radiance above the environment's mean. The color is that
    // excess integrated over solid angle, the direction its luminance-weighted mean, and the
    // ambient part is `radiance` minus the excess's projection. Both parts are projections of
    // non-negative radiance, so a shadow from the light removes no more than the light brought.
    // An environment with nothing above its mean has no light.
    [[nodiscard]] DerivedLight derive_light(const std::vector<vec3> &grid, const Sh9 &radiance);
} // namespace prep
