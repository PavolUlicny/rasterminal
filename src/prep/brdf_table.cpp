#include "src/prep/environment.h"

#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/ggx.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

// Shares GGX sampling with environment.cpp; see the CMake note on these files.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace prep
{
    namespace
    {
        constexpr uint32_t BRDF_SAMPLES = 256;

        // Smith GGX height-correlated visibility, G / (4 N.L N.V), exact rather than the
        // k = alpha / 2 Schlick form (Heitz 2014, "Understanding the Masking-Shadowing Function in
        // Microfacet-Based BRDFs"; the glTF Sample Viewer's V_GGX).
        float visibility(float n_dot_v, float n_dot_l, float alpha)
        {
            const float a2 = alpha * alpha;
            const float ggx_v = n_dot_l * std::sqrt((n_dot_v * n_dot_v * (1.0f - a2)) + a2);
            const float ggx_l = n_dot_v * std::sqrt((n_dot_l * n_dot_l * (1.0f - a2)) + a2);
            const float sum = ggx_v + ggx_l;
            return sum > 0.0f ? 0.5f / sum : 0.0f;
        }

        // The GGX half vectors of one roughness, the same for every N.V.
        using HalfVectors = std::array<vec3, BRDF_SAMPLES>;

        // The split-sum integral of the specular BRDF times N.L over GGX-sampled half vectors,
        // separated into the factors of F0 and of 1 (Karis 2013, "Real Shading in Unreal Engine 4").
        // Each sample weighs V(l) (V.H) (N.L) / (N.H), the BRDF over its pdf D (N.H) / (4 V.H).
        std::array<float, 2> integrate(float n_dot_v, float alpha, const HalfVectors &halves)
        {
            const vec3 v = { std::sqrt(std::max(0.0f, 1.0f - (n_dot_v * n_dot_v))), 0.0f, n_dot_v };
            float scale = 0.0f;
            float bias = 0.0f;
            for (const vec3 &h : halves)
            {
                const float v_dot_h = dot(v, h);
                const vec3 l = (h * (2.0f * v_dot_h)) - v;
                if (l.z <= 0.0f || v_dot_h <= 0.0f)
                {
                    continue;
                }
                const float weight = visibility(n_dot_v, l.z, alpha) * v_dot_h * l.z / h.z;
                const float fresnel = std::pow(1.0f - v_dot_h, 5.0f);
                scale += (1.0f - fresnel) * weight;
                bias += fresnel * weight;
            }
            return { 4.0f * scale / static_cast<float>(BRDF_SAMPLES), 4.0f * bias / static_cast<float>(BRDF_SAMPLES) };
        }

        std::shared_ptr<const PreparedImage> compute(platform::ThreadPool *pool)
        {
            auto image = std::make_shared<PreparedImage>();
            image->format = TexelFormat::RGBA16F;
            image->linear = true;
            image->levels.push_back(MipLevel{ BRDF_TABLE_SIZE, BRDF_TABLE_SIZE, 0 });
            image->texels.resize(size_t{ BRDF_TABLE_SIZE } * BRDF_TABLE_SIZE * 8);
            uint8_t *texels = image->texels.data();
            const auto rows = [texels](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t y = begin; y < end; ++y)
                {
                    const float roughness = (static_cast<float>(y) + 0.5f) / static_cast<float>(BRDF_TABLE_SIZE);
                    const float alpha = roughness * roughness;
                    HalfVectors halves;
                    for (uint32_t i = 0; i < BRDF_SAMPLES; ++i)
                    {
                        halves.at(i) = sample_ggx(hammersley(i, BRDF_SAMPLES), alpha);
                    }
                    for (size_t x = 0; x < BRDF_TABLE_SIZE; ++x)
                    {
                        const float n_dot_v = (static_cast<float>(x) + 0.5f) / static_cast<float>(BRDF_TABLE_SIZE);
                        const std::array<float, 2> entry = integrate(n_dot_v, alpha, halves);
                        const std::array<uint16_t, 4> half = { float_to_half(entry[0]), float_to_half(entry[1]),
                                                               float_to_half(0.0f), float_to_half(1.0f) };
                        std::memcpy(texels + (((y * BRDF_TABLE_SIZE) + x) * 8), half.data(), sizeof(half));
                    }
                }
            };
            if (pool == nullptr)
            {
                rows(0, BRDF_TABLE_SIZE, 0);
            }
            else
            {
                pool->parallel_for(BRDF_TABLE_SIZE, 1, rows);
            }
            return image;
        }
    } // namespace

    std::shared_ptr<const PreparedImage> brdf_table(platform::ThreadPool *pool)
    {
        static const std::shared_ptr<const PreparedImage> table = compute(pool);
        return table;
    }
} // namespace prep
