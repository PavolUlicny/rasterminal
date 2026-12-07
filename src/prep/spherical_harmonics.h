#pragma once

// Order-2 spherical harmonics of environment radiance and the shadow light derived from them
// (PLAN 5.6.1 and 6.4).

#include "src/math/linalg.h"
#include "src/prep/cube_map.h"

#include <array>
#include <numbers>

namespace prep
{
    // Nine RGB coefficients in the order sh_basis gives.
    using Sh9 = std::array<vec3, 9>;

    // Real SH without the Condon-Shortley phase, Y00 = 0.282095, in the order Y00, Y1-1 (y),
    // Y10 (z), Y11 (x), Y2-2 (xy), Y2-1 (yz), Y20 (3z^2 - 1), Y21 (xz), Y22 (x^2 - y^2): the
    // order and signs of EXT_lights_image_based's irradianceCoefficients, as Babylon.js reads
    // them (SphericalHarmonics.FromArray). `d` is a unit vector.
    [[nodiscard]] std::array<float, 9> sh_basis(const vec3 &d);

    // The radiance SH of an equirectangular image, projected from its 64 by 32 box downsample with
    // each texel weighted by its solid angle.
    [[nodiscard]] Sh9 project_radiance(const Equirect &image);

    // Clamped-cosine convolution per band (Ramamoorthi and Hanrahan 2001, "An Efficient
    // Representation for Irradiance Environment Maps"): radiance SH times these is irradiance SH.
    // Environment SH are stored as radiance; the factors are applied only by convolve_cosine,
    // which irradiance_at calls, by the light fit in derive_light, and removed by
    // deconvolve_cosine for files that store irradiance.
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

    // Sloan 2008, "Stupid Spherical Harmonics (SH) Tricks": the direction is the luminance-weighted
    // order-1 coefficients, normalized; the color is the least-squares fit of a directional light
    // along it, measured on the irradiance (cosine-convolved) coefficients the shading sees, and
    // clamped at 0 per channel; the ambient part is the SH minus the light's projection, so the two
    // parts always sum to the input. An environment without an order-1 term has no light.
    [[nodiscard]] DerivedLight derive_light(const Sh9 &radiance);
} // namespace prep
