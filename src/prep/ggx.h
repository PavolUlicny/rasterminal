#pragma once

// GGX importance sampling shared by the specular prefilter and the BRDF table. Alpha is the
// squared perceptual roughness, as glTF defines it.

#include "src/math/linalg.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace prep
{
    // Point i of the n-point Hammersley set: (i / n, the base-2 radical inverse of i).
    inline vec2 hammersley(uint32_t i, uint32_t n)
    {
        uint32_t bits = i;
        bits = (bits << 16U) | (bits >> 16U);
        bits = ((bits & 0x55555555U) << 1U) | ((bits & 0xAAAAAAAAU) >> 1U);
        bits = ((bits & 0x33333333U) << 2U) | ((bits & 0xCCCCCCCCU) >> 2U);
        bits = ((bits & 0x0F0F0F0FU) << 4U) | ((bits & 0xF0F0F0F0U) >> 4U);
        bits = ((bits & 0x00FF00FFU) << 8U) | ((bits & 0xFF00FF00U) >> 8U);
        return { static_cast<float>(i) / static_cast<float>(n), static_cast<float>(bits) * 0x1p-32f };
    }

    // A half vector distributed as D(h) (h.z), around +z.
    inline vec3 sample_ggx(vec2 xi, float alpha)
    {
        const float a2 = alpha * alpha;
        const float phi = 2.0f * std::numbers::pi_v<float> * xi.x;
        const float cos_theta = std::sqrt((1.0f - xi.y) / (1.0f + ((a2 - 1.0f) * xi.y)));
        const float sin_theta = std::sqrt(std::max(0.0f, 1.0f - (cos_theta * cos_theta)));
        return { sin_theta * std::cos(phi), sin_theta * std::sin(phi), cos_theta };
    }

    inline float ggx_distribution(float n_dot_h, float alpha)
    {
        const float a2 = alpha * alpha;
        const float f = (n_dot_h * n_dot_h * (a2 - 1.0f)) + 1.0f;
        return a2 / (std::numbers::pi_v<float> * f * f);
    }
} // namespace prep
