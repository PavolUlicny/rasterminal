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
        constexpr float PI = std::numbers::pi_v<float>;

        // The derived light's cone around the brightest grid texel, cos 20 degrees: wide enough for
        // a large studio softbox; a sun's excess sits within a texel or two of its peak.
        constexpr float LIGHT_CONE_COS = 0.9396926f;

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

        vec3 grid_direction(uint32_t x, uint32_t y)
        {
            const float theta = PI * (static_cast<float>(y) + 0.5f) / static_cast<float>(SH_HEIGHT);
            const float phi = 2.0f * PI * (((static_cast<float>(x) + 0.5f) / static_cast<float>(SH_WIDTH)) - 0.5f);
            return { std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) };
        }

        // Exact solid angle of a grid texel in row y, between two latitudes.
        float grid_solid_angle(uint32_t y)
        {
            const float theta0 = PI * static_cast<float>(y) / static_cast<float>(SH_HEIGHT);
            const float theta1 = PI * static_cast<float>(y + 1) / static_cast<float>(SH_HEIGHT);
            return (2.0f * PI / static_cast<float>(SH_WIDTH)) * (std::cos(theta0) - std::cos(theta1));
        }

        // Per-row sums of each texel's radiance times its solid angle times the basis, added in row
        // order at the end, so the result has one summation order.
        using RowSums = std::array<std::array<double, 27>, SH_HEIGHT>;

        void add_texel(std::array<double, 27> &sum, const vec3 &weighted, const vec3 &d)
        {
            const std::array<float, 9> basis = sh_basis(d);
            for (size_t k = 0; k < basis.size(); ++k)
            {
                sum[(k * 3) + 0] += static_cast<double>(weighted.x * basis[k]);
                sum[(k * 3) + 1] += static_cast<double>(weighted.y * basis[k]);
                sum[(k * 3) + 2] += static_cast<double>(weighted.z * basis[k]);
            }
        }

        Sh9 sh_of(const RowSums &rows)
        {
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

    std::vector<vec3> sh_grid(const Equirect &image)
    {
        std::vector<vec3> grid(size_t{ SH_WIDTH } * SH_HEIGHT);
        box_resample(image.texels.data(), image.width, image.height, grid.data(), SH_WIDTH, SH_HEIGHT);
        return grid;
    }

    std::vector<vec3> sh_grid(const FloatCube &cube)
    {
        std::vector<vec3> grid(size_t{ SH_WIDTH } * SH_HEIGHT);
        for (uint32_t y = 0; y < SH_HEIGHT; ++y)
        {
            for (uint32_t x = 0; x < SH_WIDTH; ++x)
            {
                grid[(size_t{ y } * SH_WIDTH) + x] = sample_cube(cube, 0, grid_direction(x, y));
            }
        }
        return grid;
    }

    Sh9 project_grid(const std::vector<vec3> &grid)
    {
        RowSums rows{};
        for (uint32_t y = 0; y < SH_HEIGHT; ++y)
        {
            const float solid_angle = grid_solid_angle(y);
            for (uint32_t x = 0; x < SH_WIDTH; ++x)
            {
                add_texel(rows[y], grid[(size_t{ y } * SH_WIDTH) + x] * solid_angle, grid_direction(x, y));
            }
        }
        return sh_of(rows);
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

    DerivedLight derive_light(const std::vector<vec3> &grid, const Sh9 &radiance)
    {
        DerivedLight light;
        light.ambient = radiance;
        std::array<double, 3> mean{};
        size_t peak = 0;
        float brightest = -1.0f;
        for (uint32_t y = 0; y < SH_HEIGHT; ++y)
        {
            const float solid_angle = grid_solid_angle(y);
            for (uint32_t x = 0; x < SH_WIDTH; ++x)
            {
                const size_t i = (size_t{ y } * SH_WIDTH) + x;
                const vec3 &v = grid[i];
                mean[0] += static_cast<double>(v.x * solid_angle);
                mean[1] += static_cast<double>(v.y * solid_angle);
                mean[2] += static_cast<double>(v.z * solid_angle);
                if (luminance(v) > brightest)
                {
                    brightest = luminance(v);
                    peak = i;
                }
            }
        }
        const double sphere = 4.0 * std::numbers::pi;
        const vec3 floor = { static_cast<float>(mean[0] / sphere), static_cast<float>(mean[1] / sphere),
                             static_cast<float>(mean[2] / sphere) };
        const vec3 toward_peak =
            grid_direction(static_cast<uint32_t>(peak % SH_WIDTH), static_cast<uint32_t>(peak / SH_WIDTH));

        RowSums rows{};
        std::array<double, 3> color{};
        std::array<double, 3> toward{};
        for (uint32_t y = 0; y < SH_HEIGHT; ++y)
        {
            const float solid_angle = grid_solid_angle(y);
            for (uint32_t x = 0; x < SH_WIDTH; ++x)
            {
                const vec3 d = grid_direction(x, y);
                if (dot(d, toward_peak) < LIGHT_CONE_COS)
                {
                    continue;
                }
                const vec3 &v = grid[(size_t{ y } * SH_WIDTH) + x];
                const vec3 excess = vec3{ std::max(v.x - floor.x, 0.0f), std::max(v.y - floor.y, 0.0f),
                                          std::max(v.z - floor.z, 0.0f) } *
                                    solid_angle;
                add_texel(rows[y], excess, d);
                color[0] += static_cast<double>(excess.x);
                color[1] += static_cast<double>(excess.y);
                color[2] += static_cast<double>(excess.z);
                const auto weight = static_cast<double>(luminance(excess));
                toward[0] += weight * static_cast<double>(d.x);
                toward[1] += weight * static_cast<double>(d.y);
                toward[2] += weight * static_cast<double>(d.z);
            }
        }
        const vec3 c = { static_cast<float>(color[0]), static_cast<float>(color[1]), static_cast<float>(color[2]) };
        // A relative floor: a constant environment leaves rounding noise above its mean.
        if (!(luminance(c) > 1e-4f * luminance(floor) * static_cast<float>(sphere)))
        {
            return light;
        }
        light.found = true;
        light.color = c;
        light.direction = normalize(vec3{ static_cast<float>(toward[0]), static_cast<float>(toward[1]),
                                          static_cast<float>(toward[2]) });
        const Sh9 projection = sh_of(rows);
        for (size_t k = 0; k < light.ambient.size(); ++k)
        {
            light.ambient[k] = radiance[k] - projection[k];
        }
        return light;
    }
} // namespace prep
