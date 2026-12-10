#include "src/prep/spherical_harmonics.h"

#include "src/math/linalg.h"
#include "src/prep/cube_map.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

// Results must not depend on inlining; see the CMake note on the environment files.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace prep
{
    namespace
    {
        constexpr uint32_t SH_WIDTH = 64;
        constexpr uint32_t SH_HEIGHT = 32;

        // Rec. 709 luminance weights for the light's direction.
        float luminance(const vec3 &c)
        {
            return (0.2126f * c.x) + (0.7152f * c.y) + (0.0722f * c.z);
        }

        // The band of coefficient k: 0, then three of band 1, then five of band 2.
        size_t band(size_t k)
        {
            return k == 0 ? 0 : (k < 4 ? 1 : 2);
        }
    } // namespace

    std::array<float, 9> sh_basis(const vec3 &d)
    {
        return { 0.282095f,
                 0.488603f * d.y,
                 0.488603f * d.z,
                 0.488603f * d.x,
                 1.092548f * d.x * d.y,
                 1.092548f * d.y * d.z,
                 0.315392f * ((3.0f * d.z * d.z) - 1.0f),
                 1.092548f * d.x * d.z,
                 0.546274f * ((d.x * d.x) - (d.y * d.y)) };
    }

    Sh9 project_radiance(const Equirect &image)
    {
        std::vector<vec3> small(size_t{ SH_WIDTH } * SH_HEIGHT);
        box_resample(image.texels.data(), image.width, image.height, small.data(), SH_WIDTH, SH_HEIGHT);

        constexpr float pi = std::numbers::pi_v<float>;
        // Each row sums into its own array and the rows add in order, so the result has one
        // summation order.
        std::array<std::array<double, 27>, SH_HEIGHT> rows{};
        for (uint32_t y = 0; y < SH_HEIGHT; ++y)
        {
            const float theta0 = pi * static_cast<float>(y) / static_cast<float>(SH_HEIGHT);
            const float theta1 = pi * static_cast<float>(y + 1) / static_cast<float>(SH_HEIGHT);
            const float theta = pi * (static_cast<float>(y) + 0.5f) / static_cast<float>(SH_HEIGHT);
            // Exact solid angle of a texel between two latitudes.
            const float solid_angle =
                (2.0f * pi / static_cast<float>(SH_WIDTH)) * (std::cos(theta0) - std::cos(theta1));
            std::array<double, 27> &sum = rows[y];
            for (uint32_t x = 0; x < SH_WIDTH; ++x)
            {
                const float phi = 2.0f * pi * (((static_cast<float>(x) + 0.5f) / static_cast<float>(SH_WIDTH)) - 0.5f);
                const vec3 d = { std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) };
                const std::array<float, 9> basis = sh_basis(d);
                const vec3 radiance = small[(size_t{ y } * SH_WIDTH) + x] * solid_angle;
                for (size_t k = 0; k < basis.size(); ++k)
                {
                    sum[(k * 3) + 0] += static_cast<double>(radiance.x * basis[k]);
                    sum[(k * 3) + 1] += static_cast<double>(radiance.y * basis[k]);
                    sum[(k * 3) + 2] += static_cast<double>(radiance.z * basis[k]);
                }
            }
        }
        std::array<double, 27> total{};
        for (const std::array<double, 27> &row : rows)
        {
            for (size_t i = 0; i < total.size(); ++i)
            {
                total[i] += row[i];
            }
        }
        Sh9 out;
        for (size_t k = 0; k < out.size(); ++k)
        {
            out[k] = { static_cast<float>(total[(k * 3) + 0]), static_cast<float>(total[(k * 3) + 1]),
                       static_cast<float>(total[(k * 3) + 2]) };
        }
        return out;
    }

    Sh9 convolve_cosine(const Sh9 &radiance)
    {
        Sh9 out;
        for (size_t k = 0; k < out.size(); ++k)
        {
            out[k] = radiance[k] * COSINE_LOBE[band(k)];
        }
        return out;
    }

    Sh9 deconvolve_cosine(const Sh9 &irradiance)
    {
        Sh9 out;
        for (size_t k = 0; k < out.size(); ++k)
        {
            out[k] = irradiance[k] / COSINE_LOBE[band(k)];
        }
        return out;
    }

    vec3 irradiance_at(const Sh9 &radiance, const vec3 &n)
    {
        const Sh9 irradiance = convolve_cosine(radiance);
        const std::array<float, 9> basis = sh_basis(n);
        vec3 out;
        for (size_t k = 0; k < basis.size(); ++k)
        {
            out += irradiance[k] * basis[k];
        }
        return out;
    }

    Sh9 directional_sh(const vec3 &direction, const vec3 &color)
    {
        const std::array<float, 9> basis = sh_basis(direction);
        Sh9 out;
        for (size_t k = 0; k < out.size(); ++k)
        {
            out[k] = color * basis[k];
        }
        return out;
    }

    DerivedLight derive_light(const Sh9 &radiance)
    {
        DerivedLight light;
        light.ambient = radiance;
        const vec3 order1 = { luminance(radiance[3]), luminance(radiance[1]), luminance(radiance[2]) };
        const float magnitude = order1.length();
        // A relative floor: a constant environment projects to rounding noise in band 1.
        if (!std::isfinite(magnitude) || !(magnitude > 1e-5f * std::fabs(luminance(radiance[0]))))
        {
            return light;
        }
        light.found = true;
        light.direction = order1 / magnitude;

        // Minimizes sum_k (A_k (R_k - c y_k))^2 per channel, with A the cosine factors of each
        // coefficient's band, R the radiance SH and y the basis at the light's direction.
        const std::array<float, 9> basis = sh_basis(light.direction);
        vec3 numerator;
        float denominator = 0.0f;
        for (size_t k = 0; k < basis.size(); ++k)
        {
            const float weight = COSINE_LOBE[band(k)] * COSINE_LOBE[band(k)];
            numerator += radiance[k] * (weight * basis[k]);
            denominator += weight * basis[k] * basis[k];
        }
        const vec3 fit = numerator / denominator;
        light.color = { std::max(fit.x, 0.0f), std::max(fit.y, 0.0f), std::max(fit.z, 0.0f) };
        const Sh9 projection = directional_sh(light.direction, light.color);
        for (size_t k = 0; k < light.ambient.size(); ++k)
        {
            light.ambient[k] = radiance[k] - projection[k];
        }
        return light;
    }
} // namespace prep
