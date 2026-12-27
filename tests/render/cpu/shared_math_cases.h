#pragma once

// The shared-math test cases, in one place for both halves of the test: the CPU half
// (test_shared_math.cpp) and the GPU half (test_gpu_shared_math.cpp, through
// src/render/shaders/shared_math_check.slang) evaluate every function on the same inputs and
// compare it with the same double reference, each within its own bounds. Include it in a source
// compiled without fast math (tests/CMakeLists.txt).

#include "tests/render/cpu/probes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace shared_math_cases
{
    using render::cpu::checks::SHARED_INPUTS;
    using render::cpu::checks::SharedFn;
    // One element's arguments in render::cpu::checks::SharedArrays' channel order.
    using Input = std::array<float, SHARED_INPUTS>;
    using Color = std::array<float, 3>;
    using DColor = std::array<double, 3>;

    constexpr size_t RANDOM_INPUTS = 10000;

    // Inputs drawn uniformly from [lo, hi], or uniformly in log2 from [lo, hi] with lo > 0.
    struct Domain
    {
        double lo = 0.0;
        double hi = 1.0;
        bool log_scale = false;
    };

    struct Case
    {
        SharedFn fn = SharedFn::TonemapNone;
        std::string_view name;
        // Channels read and written (render::cpu::checks::SharedArrays).
        int inputs = 1;
        int outputs = 1;
        // Channel k draws from domains[k], or every channel from `domain` when domains is empty.
        Domain domain;
        std::span<const Domain> domains;
        // A result passes when |got - want| <= abs_bound + rel_bound |want|. A NaN reference needs
        // a NaN result, and a reference beyond the float range needs the infinity it rounds to.
        double abs_bound = 0.0;
        double rel_bound = 0.0;
        // Inputs every run includes ahead of the random ones.
        std::span<const Input> edges;
        // The same form for the GPU half, where the Slang built-ins replace the polynomials.
        double gpu_abs_bound = 0.0;
        double gpu_rel_bound = 0.0;
    };

    constexpr float INF = std::numeric_limits<float>::infinity();
    constexpr float NAN_F = std::numeric_limits<float>::quiet_NaN();
    constexpr float DENORM_MIN = std::numeric_limits<float>::denorm_min();
    constexpr float FLT_MIN_NORMAL = std::numeric_limits<float>::min();
    constexpr float FLT_MAX_F = std::numeric_limits<float>::max();

    // The knees (0.0031308 encoded and 0.04045 decoded) and the ends of [0, 1], with values just
    // either side of the knees.
    constexpr std::array<Input, 11> SRGB_ENCODE_EDGES = { {
        { 0.0f, 0.0f, 0.0f },
        { -0.0f, 0.0f, 0.0f },
        { DENORM_MIN, 0.0f, 0.0f },
        { 1e-30f, 0.0f, 0.0f },
        { 0.0031307999f, 0.0f, 0.0f },
        { 0.0031308f, 0.0f, 0.0f },
        { 0.0031308001f, 0.0f, 0.0f },
        { 0.5f, 0.0f, 0.0f },
        { 0.99999994f, 0.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f },
        { 2.0f, 0.0f, 0.0f },
    } };
    constexpr std::array<Input, 9> SRGB_DECODE_EDGES = { {
        { 0.0f, 0.0f, 0.0f },
        { -0.0f, 0.0f, 0.0f },
        { DENORM_MIN, 0.0f, 0.0f },
        { 0.040449996f, 0.0f, 0.0f },
        { 0.04045f, 0.0f, 0.0f },
        { 0.040450003f, 0.0f, 0.0f },
        { 0.5f, 0.0f, 0.0f },
        { 0.99999994f, 0.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f },
    } };
    // Black, white, grays at the Neutral compression start and AgX's clamp ends, saturated
    // colors, Neutral's 0.08 offset knee, and the half-float maximum.
    constexpr std::array<Input, 14> TONEMAP_EDGES = { {
        { 0.0f, 0.0f, 0.0f },
        { 1.0f, 1.0f, 1.0f },
        { 0.18f, 0.18f, 0.18f },
        { 0.76f, 0.76f, 0.76f },
        { 0.8f, 0.8f, 0.8f },
        { 0.0799f, 0.3f, 0.6f },
        { 0.08f, 0.3f, 0.6f },
        { 1.0f, 0.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f },
        { 0.0f, 0.0f, 1.0f },
        { 1e-10f, 1e-10f, 1e-10f },
        { 0.0001f, 2.0f, 50.0f },
        { 16.0f, 16.0f, 16.0f },
        { 65504.0f, 65504.0f, 65504.0f },
    } };
    // Where 2^x leaves the normal range, turns subnormal, rounds to 0 and overflows; infinities
    // and NaN.
    constexpr std::array<Input, 19> EXP2_EDGES = { {
        { 0.0f, 0.0f, 0.0f },    { -0.0f, 0.0f, 0.0f },      { 1.0f, 0.0f, 0.0f },    { -1.0f, 0.0f, 0.0f },
        { 0.5f, 0.0f, 0.0f },    { -0.5f, 0.0f, 0.0f },      { -126.0f, 0.0f, 0.0f }, { -127.0f, 0.0f, 0.0f },
        { -149.0f, 0.0f, 0.0f }, { -149.5f, 0.0f, 0.0f },    { -150.5f, 0.0f, 0.0f }, { -200.0f, 0.0f, 0.0f },
        { 127.0f, 0.0f, 0.0f },  { 127.99999f, 0.0f, 0.0f }, { 128.0f, 0.0f, 0.0f },  { 200.0f, 0.0f, 0.0f },
        { INF, 0.0f, 0.0f },     { -INF, 0.0f, 0.0f },       { NAN_F, 0.0f, 0.0f },
    } };
    // Zeros, subnormals, the reduction's sqrt(1/2) boundary, values near 1, the ends of the float
    // range, and inputs outside the domain.
    constexpr std::array<Input, 16> LOG2_EDGES = { {
        { 0.0f, 0.0f, 0.0f },
        { -0.0f, 0.0f, 0.0f },
        { DENORM_MIN, 0.0f, 0.0f },
        { 1e-40f, 0.0f, 0.0f },
        { FLT_MIN_NORMAL, 0.0f, 0.0f },
        { 0.70710677f, 0.0f, 0.0f },
        { 0.7071068f, 0.0f, 0.0f },
        { 0.99999994f, 0.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f },
        { 1.0000001f, 0.0f, 0.0f },
        { 2.0f, 0.0f, 0.0f },
        { FLT_MAX_F, 0.0f, 0.0f },
        { INF, 0.0f, 0.0f },
        { -1.0f, 0.0f, 0.0f },
        { -INF, 0.0f, 0.0f },
        { NAN_F, 0.0f, 0.0f },
    } };
    // The exponents the shared files use, zero bases, and exact powers of two.
    constexpr std::array<Input, 9> POW_EDGES = { {
        { 0.0f, 2.2f, 0.0f },
        { 0.0f, 2.4f, 0.0f },
        { 0.5f, 1.0f / 2.4f, 0.0f },
        { 1.0f, 3.0f, 0.0f },
        { 2.0f, 3.0f, 0.0f },
        { 64.0f, 2.0f, 0.0f },
        { 0.25f, -2.0f, 0.0f },
        { 0.18f, 2.2f, 0.0f },
        { 100.0f, -3.0f, 0.0f },
    } };

    // Shading inputs. Dots in [0, 1] with n_dot_v from 1e-4, alpha from alpha_of(0) = 9e-4,
    // roughness from 0 (the clamp), ior in [1, 3].
    constexpr std::array<Input, 3> IOR_EDGES = { { { 1.0f }, { 1.5f }, { 3.0f } } };
    constexpr std::array<Domain, 2> GGX_DOMAINS = { { { 0.0, 1.0, false }, { 9e-4, 1.0, false } } };
    // The peak at the smallest alpha, where n_dot_h^2 (alpha^2 - 1) + 1 cancels to alpha^2.
    constexpr std::array<Input, 7> GGX_EDGES = { {
        { 0.0f, 9e-4f },
        { 1.0f, 9e-4f },
        { 0.99999994f, 9e-4f },
        { 0.5f, 9e-4f },
        { 1.0f, 1.0f },
        { 0.0f, 1.0f },
        { 0.3f, 0.2f },
    } };
    constexpr std::array<Domain, 3> SMITH_DOMAINS = { {
        { 0.0, 1.0, false },
        { 1e-4, 1.0, false },
        { 9e-4, 1.0, false },
    } };
    // Both dots 0 has a zero denominator, which callers never pass but the select covers.
    constexpr std::array<Input, 6> SMITH_EDGES = { {
        { 0.0f, 0.0f, 0.5f },
        { 0.0f, 1e-4f, 9e-4f },
        { 1.0f, 1.0f, 9e-4f },
        { 1.0f, 1e-4f, 1.0f },
        { 1.0f, 1.0f, 1.0f },
        { 0.5f, 0.5f, 9e-4f },
    } };
    constexpr std::array<Input, 6> FRESNEL_EDGES = { {
        { 0.04f, 0.04f, 0.04f, 0.0f },
        { 0.04f, 0.04f, 0.04f, 1.0f },
        { 1.0f, 1.0f, 1.0f, 0.0f },
        { 0.0f, 0.0f, 0.0f, 0.5f },
        { 0.0f, 0.5f, 1.0f, 0.99999994f },
        { 0.0f, 0.5f, 1.0f, 1e-7f },
    } };
    constexpr std::array<Input, 7> ALPHA_EDGES = { {
        { 0.0f },
        { 0.0299f },
        { 0.03f },
        { 0.0301f },
        { 0.5f },
        { 0.99999994f },
        { 1.0f },
    } };
    // base color, the metal's F0, metallic, F0, specular weight, lobe, n_dot_l, v_dot_h, diffuse weight.
    constexpr std::array<Domain, 15> BRDF_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 1e-6, 1e6, true },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
    } };
    // No light, the mirror peak on a dielectric and a metal, a grazing view, the smallest lobe just off its
    // peak, F0 0, no diffuse lobe (full transmission), a channel of F0 that leaves nothing underneath, a
    // half-metal with a colored F0, a metal F0 of its own and half the weight, and no specular lobe.
    constexpr std::array<Input, 10> BRDF_EDGES = { {
        { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.04f, 0.04f, 0.04f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f },
        { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f, 0.04f, 0.04f, 0.04f, 1.0f, 98000.0f, 1.0f, 1.0f, 1.0f },
        { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.04f, 0.04f, 0.04f, 1.0f, 98000.0f, 1.0f, 1.0f, 1.0f },
        { 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.25f, 0.25f, 0.25f, 1.0f, 0.1f, 1e-3f, 0.0f, 1.0f },
        { 0.9f, 0.6f, 0.3f, 0.9f, 0.6f, 0.3f, 1.0f, 0.04f, 0.04f, 0.04f, 1.0f, 10000.0f, 0.7f, 0.7f, 1.0f },
        { 0.2f, 0.4f, 0.8f, 0.2f, 0.4f, 0.8f, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.3f, 0.5f, 0.7f, 1.0f },
        { 0.9f, 0.6f, 0.3f, 0.9f, 0.6f, 0.3f, 0.0f, 0.04f, 0.04f, 0.04f, 1.0f, 0.3f, 0.7f, 0.7f, 0.0f },
        { 0.9f, 0.6f, 0.3f, 0.9f, 0.6f, 0.3f, 0.0f, 1.0f, 0.5f, 0.0f, 1.0f, 0.3f, 0.7f, 0.7f, 1.0f },
        { 0.9f, 0.6f, 0.3f, 0.1f, 0.7f, 1.0f, 0.5f, 0.2f, 0.1f, 0.04f, 0.5f, 0.3f, 0.7f, 0.1f, 1.0f },
        { 0.9f, 0.6f, 0.3f, 0.9f, 0.6f, 0.3f, 0.0f, 0.2f, 0.1f, 0.04f, 0.0f, 0.3f, 0.7f, 0.1f, 1.0f },
    } };
    // Diffuse light as a share of irradiance / pi, the metal's F0, metallic, roughness, F0, specular weight, N.V, BRDF
    // table scale and bias, prefiltered radiance, irradiance, the diffuse lobe's weight. prep's table has scale in
    // [0.019, 1], bias in [0, 0.98] and their sum Ess in [0.31, 1]. The box keeps Ess in [0.3, 1], where every term is
    // positive: above 1, Ems and the diffuse weight turn negative and cancel the rest, which no table entry does. The
    // edges add the table's corners. Radiance reaches the half-float maximum, irradiance pi times it.
    constexpr std::array<Domain, 22> IBL_DOMAINS = { {
        { 0.0, 1.0, false },      { 0.0, 1.0, false },     { 0.0, 1.0, false },      { 0.0, 1.0, false },
        { 0.0, 1.0, false },      { 0.0, 1.0, false },     { 0.0, 1.0, false },      { 0.03, 1.0, false },
        { 0.0, 1.0, false },      { 0.0, 1.0, false },     { 0.0, 1.0, false },      { 0.0, 1.0, false },
        { 1e-4, 1.0, false },     { 0.3, 0.7, false },     { 0.0, 0.3, false },      { 1e-3, 65504.0, true },
        { 1e-3, 65504.0, true },  { 1e-3, 65504.0, true }, { 1e-3, 205786.0, true }, { 1e-3, 205786.0, true },
        { 1e-3, 205786.0, true }, { 0.0, 1.0, false },
    } };
    // A white metal and a white dielectric in a uniform environment of radiance 1, the table's
    // corners at grazing and normal view, Ess = 1 (no multiple scattering), zero radiance, no
    // diffuse lobe (full transmission), and a colored F0 at full, half (on a half-metal with a metal F0 of
    // its own) and no weight.
    constexpr float PI_F = std::numbers::pi_v<float>;
    constexpr std::array<Input, 10> IBL_EDGES = { {
        { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.04f, 0.04f, 0.04f,
          1.0f, 0.5f, 0.6f, 0.2f, 1.0f, 1.0f, 1.0f, PI_F, PI_F,  PI_F,  1.0f },
        { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.5f, 0.04f, 0.04f, 0.04f,
          1.0f, 0.5f, 0.6f, 0.2f, 1.0f, 1.0f, 1.0f, PI_F, PI_F,  PI_F,  1.0f },
        { 1.0f, 1.0f,  1.0f,    1.0f,   1.0f, 1.0f, 1.0f, 1.0f, 0.04f, 0.04f, 0.04f,
          1.0f, 1e-4f, 0.0194f, 0.294f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,  7.0f,  1.0f },
        { 32752.0f, 13100.8f, 6550.4f, 0.5f, 0.2f,     0.1f,     0.5f,     0.03f,     0.25f,     0.25f,     0.25f,
          1.0f,     1.0f,     1.0f,    0.0f, 65504.0f, 65504.0f, 65504.0f, 205786.0f, 205786.0f, 205786.0f, 1.0f },
        { 0.5f, 0.2f, 0.1f, 0.5f, 0.2f, 0.1f, 0.5f, 0.7f, 0.0f, 0.0f, 0.0f,
          1.0f, 0.3f, 0.5f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 1.0f },
        { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.2f, 0.04f, 0.04f, 0.04f,
          1.0f, 0.8f, 0.5f, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,  0.0f,  1.0f },
        { 0.5f, 0.2f, 0.1f, 0.5f, 0.2f, 0.1f, 0.0f, 0.5f, 0.04f, 0.04f, 0.04f,
          1.0f, 0.5f, 0.6f, 0.2f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f,  6.0f,  0.0f },
        { 0.5f, 0.2f, 0.1f, 0.5f, 0.2f, 0.1f, 0.0f, 0.5f, 1.0f, 0.5f, 0.0f,
          1.0f, 0.5f, 0.6f, 0.2f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 1.0f },
        { 0.5f, 0.2f, 0.1f, 0.1f, 0.7f, 1.0f, 0.5f, 0.5f, 0.2f, 0.1f, 0.04f,
          0.5f, 0.5f, 0.6f, 0.2f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 1.0f },
        { 0.5f, 0.2f, 0.1f, 0.5f, 0.2f, 0.1f, 0.0f, 0.5f, 0.2f, 0.1f, 0.04f,
          0.0f, 0.5f, 0.6f, 0.2f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 1.0f },
    } };
    // An sh_irradiance input: c0 and c2 (the Y10 term) on every channel, the normal (0, 0, nz).
    constexpr Input sh_edge(float c0, float c2, float nz)
    {
        Input v{};
        for (size_t k = 0; k < 3; ++k)
        {
            v[k] = c0;
            v[6 + k] = c2;
        }
        v[29] = nz;
        return v;
    }
    // sh_irradiance is linear in the coefficients, so its error at unit scale, where they are
    // drawn, bounds its error at every scale. The normal's components are drawn independently:
    // the polynomial is compared as written and needs no unit vector for that. The edges are
    // constant radiance, a Y10 term along the normal, the same below zero (clamped), and zero.
    constexpr std::array<Input, 4> SH_EDGES = {
        sh_edge(1.0f, 0.0f, 1.0f),
        sh_edge(1.0f, 1.0f, 1.0f),
        sh_edge(0.0f, -1.0f, 1.0f),
        sh_edge(0.0f, 0.0f, 0.0f),
    };
    // Distances from 1e-4 to 1e6; range 0 is an unbounded light.
    constexpr std::array<Domain, 2> RANGE_DOMAINS = { { { 1e-4, 1e6, true }, { 1e-4, 1e6, true } } };
    constexpr std::array<Input, 9> RANGE_EDGES = { {
        { 0.0f, 0.0f },
        { 1e6f, 0.0f },
        { 0.0f, 10.0f },
        { 5.0f, 10.0f },
        { 9.999999f, 10.0f },
        { 10.0f, 10.0f },
        { 20.0f, 10.0f },
        { 1e6f, 1e-4f },
        { 1e6f, 1e6f },
    } };
    // The decay kind as a float, truncated by the caller: 0 to 3 equally often.
    constexpr std::array<Domain, 2> DECAY_DOMAINS = { { { 1e-4, 1e6, true }, { 0.0, 3.999, false } } };
    constexpr std::array<Input, 12> DECAY_EDGES = { {
        { 0.0f, 0.0f },
        { 0.0f, 1.0f },
        { 0.0f, 2.0f },
        { 0.0f, 3.0f },
        { 1e-4f, 3.0f },
        { 1.0f, 1.0f },
        { 1.0f, 2.0f },
        { 1.0f, 3.0f },
        { 0.5f, 2.0f },
        { 1e6f, 1.0f },
        { 1e6f, 2.0f },
        { 1e6f, 3.0f },
    } };
    constexpr std::array<Domain, 4> ATTENUATION_DOMAINS = { {
        { 1e-4, 1e6, true },
        { 0.0, 2.0, false },
        { 0.0, 2.0, false },
        { 0.0, 2.0, false },
    } };
    // A zero denominator, constant only, a typical triple far away, and quadratic only near.
    constexpr std::array<Input, 4> ATTENUATION_EDGES = { {
        { 0.0f, 0.0f, 0.0f, 0.0f },
        { 1.0f, 1.0f, 0.0f, 0.0f },
        { 1e6f, 1.0f, 0.09f, 0.032f },
        { 1e-4f, 0.0f, 0.0f, 1.0f },
    } };
    // cos_angle, cos_outer, cos_inner. Half the random cones have the inner cosine below the
    // outer one, which spot_cone treats as a step.
    constexpr std::array<Domain, 3> SPOT_DOMAINS = { {
        { -1.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
    } };
    // Inside, outside, both edges, between, equal cones either side of and at the edge, and
    // swapped cones.
    constexpr std::array<Input, 9> SPOT_EDGES = { {
        { 1.0f, 0.7f, 0.9f },
        { 0.5f, 0.7f, 0.9f },
        { 0.7f, 0.7f, 0.9f },
        { 0.9f, 0.7f, 0.9f },
        { 0.8f, 0.7f, 0.9f },
        { 0.71f, 0.7f, 0.7f },
        { 0.7f, 0.7f, 0.7f },
        { 0.69f, 0.7f, 0.7f },
        { 0.8f, 0.9f, 0.7f },
    } };
    constexpr std::array<Domain, 2> POW_DOMAINS = { { { 1e-4, 1e2, true }, { -1.5, 1.5, false } } };

    // diffuse, F0, roughness, n_dot_l, n_dot_v, n_dot_h, v_dot_h.
    constexpr std::array<Domain, 11> BRDF_SPECULAR_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 1e-4, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
    } };
    // No light, the smallest lobe's peak, a white F0 (no diffuse), a black one, F0 channels at
    // both ends near v_dot_h = 0, and a gray F0 of f0_from_ior(3) = 0.25 with c_diff 0.75, where
    // only the intended differences from brdf_direct at metallic 0 remain.
    constexpr std::array<Input, 6> BRDF_SPECULAR_EDGES = { {
        { 1.0f, 1.0f, 1.0f, 0.04f, 0.04f, 0.04f, 0.0f, 0.0f, 1e-4f, 0.0f, 0.0f },
        { 0.5f, 0.5f, 0.5f, 0.04f, 0.04f, 0.04f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f },
        { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.7f, 0.7f, 0.99999994f, 0.7f },
        { 0.8f, 0.6f, 0.4f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1e-4f, 0.5f, 0.0f },
        { 0.2f, 0.4f, 0.8f, 1.0f, 0.0f, 0.5f, 0.3f, 0.5f, 0.5f, 0.9f, 1e-3f },
        { 1.0f, 1.0f, 1.0f, 0.25f, 0.25f, 0.25f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f },
    } };
    // diffuse, F0, roughness, N.V, BRDF table scale and bias, prefiltered radiance, irradiance,
    // in IBL_DOMAINS' ranges.
    constexpr std::array<Domain, 16> IBL_SPECULAR_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.03, 1.0, false },
        { 1e-4, 1.0, false },
        { 0.3, 0.7, false },
        { 0.0, 0.3, false },
        { 1e-3, 65504.0, true },
        { 1e-3, 65504.0, true },
        { 1e-3, 65504.0, true },
        { 1e-3, 205786.0, true },
        { 1e-3, 205786.0, true },
        { 1e-3, 205786.0, true },
    } };
    // Black and white F0 in a uniform environment of radiance 1, the table's corners, the
    // largest radiance, zero radiance, and the equivalence with ibl_radiance at metallic 0: a
    // gray F0 of f0_from_ior(3) = 0.25 with c_diff (0.75, 0.375, 0.1875).
    constexpr std::array<Input, 6> IBL_SPECULAR_EDGES = { {
        { 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.6f, 0.2f, 1.0f, 1.0f, 1.0f, PI_F, PI_F, PI_F },
        { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.5f, 0.6f, 0.2f, 1.0f, 1.0f, 1.0f, PI_F, PI_F, PI_F },
        { 1.0f, 1.0f, 1.0f, 0.04f, 0.04f, 0.04f, 1.0f, 1e-4f, 0.0194f, 0.294f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f },
        { 0.5f, 0.2f, 0.1f, 1.0f, 0.5f, 0.0f, 0.03f, 1.0f, 1.0f, 0.0f, 65504.0f, 65504.0f, 65504.0f, 205786.0f,
          205786.0f, 205786.0f },
        { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.2f, 0.8f, 0.5f, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
        { 1.0f, 0.5f, 0.25f, 0.25f, 0.25f, 0.25f, 0.7f, 0.3f, 0.5f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f },
    } };
    // n, t, w, texel, scale. n and t are unnormalized and not orthogonal; w covers [-1, 1] for
    // the bitangent's length as well as its sign. A scale applies to x and y alike, and a negative
    // one stands for a flipped green channel.
    constexpr std::array<Domain, 11> NORMAL_DOMAINS = { {
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { -4.0, 4.0, false },
    } };
    // The flat texel with w = 1 and w = -1 at scale 1 and 4, scale 0 under a tilted texel, a
    // tangent parallel to n and a zero one (degenerate frames), a texel mapping to the zero
    // vector, a unit frame with a negative scale, and the texel's corners. Each of the first five
    // and the zero vector's gives normalize(n).
    constexpr std::array<Input, 9> NORMAL_EDGES = { {
        { 0.3f, -0.5f, 2.0f, 1.5f, 0.2f, 0.4f, 1.0f, 0.5f, 0.5f, 1.0f, 1.0f },
        { 0.3f, -0.5f, 2.0f, 1.5f, 0.2f, 0.4f, -1.0f, 0.5f, 0.5f, 1.0f, 4.0f },
        { 0.3f, -0.5f, 2.0f, 1.5f, 0.2f, 0.4f, 1.0f, 0.9f, 0.1f, 0.7f, 0.0f },
        { 0.3f, -0.5f, 2.0f, 0.6f, -1.0f, 4.0f, 1.0f, 0.6f, 0.1f, 0.2f, 1.0f },
        { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.2f, 0.8f, 0.3f, 1.0f },
        { 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f, 0.5f, 1.0f },
        { 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, -1.0f, 0.75f, 0.25f, 0.9f, -2.0f },
        { 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f },
        { 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f },
    } };
    // occlusion, strength: no occlusion, no strength, full occlusion at full strength, halfway.
    constexpr std::array<Input, 5> OCCLUSION_EDGES = { {
        { 1.0f, 0.0f },
        { 1.0f, 1.0f },
        { 0.0f, 0.0f },
        { 0.0f, 1.0f },
        { 0.5f, 0.5f },
    } };
    // factor, source, vertex alpha: opaque, and each one transparent alone.
    constexpr std::array<Input, 5> OPACITY_EDGES = { {
        { 1.0f, 1.0f, 1.0f },
        { 0.0f, 1.0f, 1.0f },
        { 1.0f, 0.0f, 1.0f },
        { 1.0f, 1.0f, 0.0f },
        { 0.5f, 0.5f, 0.5f },
    } };
    // Lit radiance up to the half-float maximum, the lightmap texel in [0, 1].
    constexpr std::array<Domain, 6> LIGHTMAP_DOMAINS = { {
        { 1e-3, 65504.0, true },
        { 1e-3, 65504.0, true },
        { 1e-3, 65504.0, true },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
    } };
    constexpr std::array<Input, 4> LIGHTMAP_EDGES = { {
        { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f },
        { 65504.0f, 65504.0f, 65504.0f, 1.0f, 1.0f, 1.0f },
        { 65504.0f, 65504.0f, 65504.0f, 0.0f, 0.0f, 0.0f },
        { 1.0f, 2.0f, 3.0f, 0.5f, 0.25f, 0.125f },
    } };

    // full, ambient, vis. The whole irradiance is the ambient part plus the derived light's, so
    // it is at least the ambient part.
    constexpr std::array<Domain, 7> SPLIT_DOMAINS = { {
        { 1e2, 205786.0, true },
        { 1e2, 205786.0, true },
        { 1e2, 205786.0, true },
        { 1e-3, 1e2, true },
        { 1e-3, 1e2, true },
        { 1e-3, 1e2, true },
        { 0.0, 1.0, false },
    } };
    // Fully shadowed and fully lit, no light (full equal to ambient), a black environment.
    constexpr std::array<Input, 4> SPLIT_EDGES = { {
        { 4.0f, 5.0f, 6.0f, 1.0f, 2.0f, 3.0f, 0.0f },
        { 4.0f, 5.0f, 6.0f, 1.0f, 2.0f, 3.0f, 1.0f },
        { 1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f, 0.5f },
        { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f },
    } };
    // The four comparison results at either end with the fraction at the texel corners and
    // between them.
    // A row of four 0 or 1 comparisons and the fractional position: all lit sums to 3 at any f.
    constexpr std::array<Input, 5> ROW_EDGES = { {
        { 0.0f, 0.0f, 0.0f, 0.0f, 0.5f },
        { 1.0f, 1.0f, 1.0f, 1.0f, 0.3f },
        { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f },
        { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f },
        { 1.0f, 0.0f, 1.0f, 0.0f, 0.25f },
    } };
    // Four rows, each in [0, 3], and the fractional position; all lit filters to exactly 1.
    constexpr std::array<Domain, 5> FILTER_DOMAINS = {
        { { 0.0, 3.0, false }, { 0.0, 3.0, false }, { 0.0, 3.0, false }, { 0.0, 3.0, false }, { 0.0, 1.0, false } }
    };
    constexpr std::array<Input, 3> FILTER_EDGES = { {
        { 0.0f, 0.0f, 0.0f, 0.0f, 0.5f },
        { 3.0f, 3.0f, 3.0f, 3.0f, 0.7f },
        { 3.0f, 0.0f, 3.0f, 0.0f, 0.25f },
    } };
    // n_dot_l over [0, 1] and a map depth per texel from a 2048 map down to far finer ones.
    constexpr std::array<Domain, 2> BIAS_DOMAINS = { { { 0.0, 1.0, false }, { 1e-9, 1.0 / 2048.0, true } } };
    // Facing the light, grazing, facing away, and the slope cap's angle, tan = 2.
    constexpr std::array<Input, 5> BIAS_EDGES = { {
        { 1.0f, 1.0f / 2048.0f },
        { 0.0f, 1.0f / 2048.0f },
        { -0.5f, 1.0f / 2048.0f },
        { 0.4472136f, 1.0f / 2048.0f },
        { 0.5f, 0.0f },
    } };
    constexpr std::array<Input, 2> OFFSET_EDGES = { { { 0.0f }, { 1.0f } } };
    constexpr std::array<Input, 3> WEIGHT_EDGES = { {
        { 0.0f, 0.0f, 0.0f },
        { 1.0f, 1.0f, 1.0f },
        { 205786.0f, 0.0f, 205786.0f },
    } };
    // ao, the occluded indirect and direct parts and the unoccluded total, the parts together at
    // most the total.
    constexpr std::array<Domain, 4> GROUND_DOMAINS = {
        { { 0.0, 1.0, false }, { 0.0, 1e2, false }, { 0.0, 1e2, false }, { 2e2, 1e3, false } }
    };
    // No light (total 0), fully lit, fully shadowed, no AO under direct light, and the smallest and
    // largest totals.
    constexpr std::array<Input, 6> GROUND_EDGES = { {
        { 0.5f, 0.0f, 0.0f, 0.0f },
        { 1.0f, 1.0f, 2.0f, 3.0f },
        { 1.0f, 0.0f, 0.0f, 3.0f },
        { 0.0f, 1.0f, 2.0f, 3.0f },
        { 0.7f, 1e-30f, 0.0f, 1e-30f },
        { 0.7f, 205786.0f, 0.0f, 205786.0f },
    } };
    // Horizon cosines just past 1 in magnitude clamp; 0 and the ends are the polynomial's anchors.
    constexpr std::array<Input, 6> ACOS_EDGES = { {
        { -1.0f },
        { 1.0f },
        { 0.0f },
        { 1.0000001f },
        { -1.0000001f },
        { 0.5f },
    } };
    // Distance and effect radius: inside the falloff, at its start, at the radius and beyond.
    constexpr std::array<Domain, 2> FALLOFF_DOMAINS = { { { 0.0, 2.0, false }, { 0.01, 1.0, false } } };
    constexpr std::array<Input, 4> FALLOFF_EDGES = { {
        { 0.0f, 1.0f },
        { 0.385f, 1.0f },
        { 1.0f, 1.0f },
        { 3.0f, 1.0f },
    } };
    // Current horizon, lowest horizon and sample cosine in [-1, 1], weight in [0, 1].
    constexpr std::array<Domain, 4> HORIZON_DOMAINS = {
        { { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { 0.0, 1.0, false } }
    };
    constexpr std::array<Input, 3> HORIZON_EDGES = { {
        { -1.0f, -1.0f, 1.0f, 0.0f },
        { -1.0f, -1.0f, 1.0f, 1.0f },
        { 0.5f, -1.0f, 0.2f, 1.0f },
    } };
    // Step, steps, slice and the noise as the backends pass them: steps above the step index,
    // small integers, noise in [0, 1).
    constexpr std::array<Domain, 5> STEP_DOMAINS = {
        { { 0.0, 4.0, false }, { 4.0, 8.0, false }, { 0.0, 8.0, false }, { 0.0, 1.0, false }, { 0.0, 0.5, false } }
    };
    constexpr std::array<Input, 3> STEP_EDGES = { {
        { 0.0f, 2.0f, 0.0f, 0.0f, 0.0f },
        { 1.0f, 2.0f, 1.0f, 0.9f, 0.05f },
        { 3.0f, 4.0f, 2.0f, 0.5f, 0.1f },
    } };
    // cos n in [0, 1] with its signed sin, the projected length and both horizon cosines.
    constexpr std::array<Domain, 5> SLICE_DOMAINS = {
        { { 0.0, 1.0, false }, { -1.0, 1.0, false }, { 0.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false } }
    };
    // Open slices (each horizon at its lowest, cos(n +- pi/2)) for n = 0, 0.3 and -1.2, a fully
    // closed one, and horizons past 1 from rounding.
    constexpr std::array<Input, 5> SLICE_EDGES = { {
        { 1.0f, 0.0f, 1.0f, 0.0f, 0.0f },
        { 0.9553365f, 0.2955202f, 1.0f, -0.2955202f, 0.2955202f },
        { 0.3623578f, -0.9320391f, 0.5f, 0.9320391f, -0.9320391f },
        { 1.0f, 0.0f, 1.0f, 1.0f, 1.0f },
        { 1.0f, 0.0f, 1.0f, 1.0000001f, -1.0000001f },
    } };
    // Slice sums, slice counts and screen radii in pixels, the fade active below 10.
    constexpr std::array<Domain, 3> VISIBILITY_DOMAINS = {
        { { 0.0, 4.0, false }, { 1.0, 4.0, false }, { 0.0, 40.0, false } }
    };
    // Fully open, fully closed (clamped to the floor), a negative sum and a tiny radius.
    constexpr std::array<Input, 4> VISIBILITY_EDGES = { {
        { 2.0f, 2.0f, 20.0f },
        { 0.0f, 2.0f, 20.0f },
        { -0.01f, 1.0f, 20.0f },
        { 1.0f, 2.0f, 0.0f },
    } };
    // Plane distance and center view depth.
    constexpr std::array<Domain, 2> EDGE_DOMAINS = { { { -0.1, 0.1, false }, { 0.01, 10.0, true } } };
    constexpr std::array<Input, 3> EDGE_WEIGHT_EDGES = { {
        { 0.0f, 1.0f },
        { 0.00275f, 1.0f },
        { 0.02f, 1.0f },
    } };
    // Unit normals: the octants' corners and axes, a fold edge (z = 0) with both signs of zero,
    // the pole below and a normal in the lower octants. Then what normalizing leaves of vectors too
    // short or too long for it.
    constexpr std::array<Input, 13> OCT_ENCODE_EDGES = { {
        { 0.0f, 0.0f, 1.0f },
        { 0.0f, 0.0f, -1.0f },
        { 1.0f, 0.0f, 0.0f },
        { 0.0f, -1.0f, 0.0f },
        { 0.70710677f, -0.70710677f, 0.0f },
        { -0.0f, 0.70710677f, -0.70710677f },
        { 0.6f, -0.48f, -0.64f },
        { 0.0f, 0.0f, 0.0f },
        { -0.0f, 0.0f, -0.0f },
        { 0.0f, 0.0f, -3.0f },
        { -1e30f, 1e30f, -1e30f },
        { 0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f },
        { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::quiet_NaN() },
    } };
    // Squared lengths: both ends of what can be normalized and what lies past them.
    constexpr std::array<Domain, 1> NORMAL_USABLE_DOMAINS = { { { 1e-37, 1e-35, true } } };
    constexpr std::array<Input, 8> NORMAL_USABLE_EDGES = { {
        { 0.0f },
        { 1e-36f },
        { 1.0000001e-36f },
        { 1.0f },
        { 9.9999e37f },
        { 1e38f },
        { std::numeric_limits<float>::infinity() },
        { std::numeric_limits<float>::quiet_NaN() },
    } };
    // Octahedral coordinates: the center, the corners of the square (the pole below) and points
    // in the outer triangles.
    constexpr std::array<Input, 5> OCT_DECODE_EDGES = { {
        { 0.0f, 0.0f },
        { 1.0f, 0.0f },
        { -1.0f, 1.0f },
        { 0.75f, 0.75f },
        { -0.9f, -0.6f },
    } };
    // FXAA lumas in their 3x3 order (m, n, s, e, w, nw, ne, sw, se). The range's inputs sit in
    // [0.4, 0.6], where both sides of its threshold are common.
    constexpr std::array<Domain, 5> FXAA_RANGE_DOMAINS = {
        { { 0.4, 0.6, false }, { 0.4, 0.6, false }, { 0.4, 0.6, false }, { 0.4, 0.6, false }, { 0.4, 0.6, false } }
    };
    // Flat, a dark step under the floor, a step at and just under the relative threshold of a
    // bright neighbor, and full contrast.
    constexpr std::array<Input, 5> FXAA_RANGE_EDGES = { {
        { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f },
        { 0.0f, 0.08f, 0.0f, 0.0f, 0.0f },
        { 1.0f, 0.834f, 1.0f, 1.0f, 1.0f },
        { 1.0f, 0.835f, 1.0f, 1.0f, 1.0f },
        { 0.0f, 1.0f, 0.0f, 0.0f, 0.0f },
    } };
    // A horizontal step (the north row lit), a vertical one (the west column lit), a diagonal
    // tie and flat.
    constexpr std::array<Input, 4> FXAA_ORIENTATION_EDGES = { {
        { 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f },
        { 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f },
        { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f },
        { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f },
    } };
    constexpr std::array<Domain, 10> FXAA_SUBPIXEL_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0833, 1.0, false },
    } };
    // A lone bright pixel (the full blend), a center at its block's mean (none) and a deviation
    // past the range (clamped). The bounds scale with 1 / range, which magnifies the mean's
    // rounding up to 12 times at the smallest range.
    constexpr std::array<Input, 3> FXAA_SUBPIXEL_EDGES = { {
        { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f },
        { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.2f },
        { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f },
    } };
    // Distances to the two ends, their lumas and the center's, each less the pair mean, and the
    // subpixel blend.
    constexpr std::array<Domain, 6> FXAA_OFFSET_DOMAINS = { {
        { 1.0, 33.0, false },
        { 1.0, 33.0, false },
        { -0.5, 0.5, false },
        { -0.5, 0.5, false },
        { -0.5, 0.5, false },
        { 0.0, 0.75, false },
    } };
    // The nearer end crossing the mean (a shift), not crossing it (the subpixel blend only), equal
    // distances (the far end decides), and a zero end luma, which counts as not below the mean.
    constexpr std::array<Input, 4> FXAA_OFFSET_EDGES = { {
        { 1.0f, 3.0f, -0.2f, 0.2f, 0.1f, 0.0f },
        { 1.0f, 3.0f, 0.2f, -0.2f, 0.1f, 0.05f },
        { 2.0f, 2.0f, 0.2f, -0.2f, 0.1f, 0.0f },
        { 1.0f, 3.0f, 0.0f, 0.2f, -0.1f, 0.0f },
    } };

    // A linear display value and an 8-bit noise texel.
    constexpr std::array<Domain, 2> DITHER_DOMAINS = { { { 0.0, 1.0, false }, { 0.0, 255.0, false } } };
    // Black and white at both noise ends, which stay exact, values outside [0, 1], which saturate
    // clamps, and mid gray.
    constexpr std::array<Input, 7> DITHER_EDGES = { {
        { 0.0f, 0.0f },
        { 0.0f, 255.0f },
        { 1.0f, 0.0f },
        { 1.0f, 255.0f },
        { -1.0f, 255.0f },
        { 2.0f, 0.0f },
        { 0.5f, 127.0f },
    } };

    // Normal, view, the key, fill and rim directions and up, then ambient visibility. The vectors
    // need not be unit: the reference follows the same formula.
    constexpr std::array<Domain, 19> STUDIO_DOMAINS = { {
        { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false },
        { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false },
        { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false },
        { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { 0.0, 1.0, false },
    } };
    // Every light facing the normal and the eye; the key straight behind the eye's direction (l + v
    // is 0); grazing view; and a normal facing away from the up.
    constexpr std::array<Input, 4> STUDIO_EDGES = { {
        { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f,
          1.0f },
        { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -1.0f, 0.6f, 0.0f, 0.8f, 0.0f, 0.6f, -0.8f, 0.0f, 1.0f, 0.0f,
          0.5f },
        { 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, -0.6f, 0.6f, 0.52915f, 0.6f, 0.0f, 0.8f, 0.0f, 0.6f, -0.8f, 0.0f, 1.0f,
          0.0f, 1.0f },
        { 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, -0.6f, 0.6f, 0.52915f, 0.6f, 0.0f, 0.8f, 0.0f, 0.6f, -0.8f, 0.0f, 1.0f,
          0.0f, 0.0f },
    } };
    // Texel centers inside, on and outside the unit disc.
    constexpr std::array<Input, 4> MATCAP_NORMAL_EDGES = { {
        { 0.5f, 0.5f },
        { 1.0f, 0.5f },
        { 0.0f, 0.0f },
        { 1.2f, -0.2f },
    } };
    // UV position, then the footprint in UV units: from a texel of a 4096 texture to whole cells.
    constexpr std::array<Domain, 4> CHECKER_DOMAINS = { {
        { -2.0, 2.0, false },
        { -2.0, 2.0, false },
        { 1.0 / 4096.0, 2.0, true },
        { 1.0 / 4096.0, 2.0, true },
    } };
    // A cell's center with no footprint (the floor), a cell corner, and a footprint of whole
    // periods, which averages to the mean.
    constexpr std::array<Input, 3> CHECKER_EDGES = { {
        { 0.0625f, 0.0625f, 0.0f, 0.0f },
        { 0.125f, 0.125f, 0.01f, 0.01f },
        { 0.3f, 0.7f, 0.25f, 0.25f },
    } };
    constexpr std::array<Input, 3> NORMAL_VIEW_EDGES = { {
        { 0.0f, 0.0f, 1.0f },
        { -1.0f, 0.0f, 0.0f },
        { 2.0f, -2.0f, 0.0f },
    } };
    // A barycentric and its two screen derivatives.
    constexpr std::array<Domain, 3> BARYCENTRIC_DOMAINS = { {
        { -0.1, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
    } };
    // On the edge, a pixel past it, and flat derivatives, which the floor keeps finite.
    constexpr std::array<Input, 3> BARYCENTRIC_EDGES = { {
        { 0.0f, 0.1f, 0.0f },
        { -0.05f, 0.1f, 0.2f },
        { 0.5f, 0.0f, 0.0f },
    } };
    // A distance and a half width in render pixels.
    constexpr std::array<Domain, 2> LINE_DOMAINS = { { { 0.0, 10.0, false }, { 0.0, 8.0, false } } };
    constexpr std::array<Input, 3> LINE_EDGES = { {
        { 0.0f, 0.5f },
        { 1.0f, 0.5f },
        { 0.5f, 0.5f },
    } };

    // Transmission. Roughness and ior as materials have them.
    constexpr std::array<Domain, 2> APPLY_IOR_DOMAINS = { { { 0.0, 1.0, false }, { 0.0, 3.0, false } } };
    constexpr std::array<Input, 5> APPLY_IOR_EDGES = { {
        { 0.5f, 1.0f },
        { 0.5f, 1.25f },
        { 0.5f, 1.5f },
        { 1.0f, 0.0f },
        { 0.3f, 3.0f },
    } };
    // base color, transmission, metallic, roughness, ior, F0, specular weight, n, v, l. The random lobes are wide
    // (alpha at least 0.16): the vectors are not unit, and near the peak of a narrow lobe the rounding of n.h moves D
    // by more than any useful bound.
    constexpr std::array<Domain, 20> BTDF_DOMAINS = { {
        { 0.0, 1.0, false },  { 0.0, 1.0, false },  { 0.0, 1.0, false },  { 0.0, 1.0, false },  { 0.0, 1.0, false },
        { 0.4, 1.0, false },  { 1.5, 3.0, false },  { 0.0, 1.0, false },  { 0.0, 1.0, false },  { 0.0, 1.0, false },
        { 0.0, 1.0, false },  { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false },
        { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false }, { -1.0, 1.0, false },
    } };
    // The light straight behind the surface, so its mirror image is the view direction, at ior 1
    // (no lobe) and 0 (Fresnel 1); a half vector that vanishes; the light in front; a rough lobe seen off
    // its peak; a metal; a colored F0 at half weight; and ior 0 with no weight, which leaves all the light.
    constexpr std::array<Input, 8> BTDF_EDGES = { {
        { 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
          1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -1.0f },
        { 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.5f, 0.0f, 1.0f, 1.0f, 1.0f,
          1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -1.0f },
        { 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.5f, 1.5f, 0.04f, 0.04f, 0.04f,
          1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f,  0.0f,  1.0f },
        { 0.5f, 0.5f, 0.5f, 1.0f, 0.0f, 0.5f, 1.5f, 0.04f, 0.04f, 0.04f,
          1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.6f, 0.8f, 0.0f,  -0.6f, 0.8f },
        { 0.9f, 0.5f, 0.1f, 0.7f, 0.2f, 0.6f, 1.5f, 0.04f, 0.04f, 0.04f,
          1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.6f, 0.8f, 0.0f,  0.0f,  -1.0f },
        { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 1.5f, 0.04f, 0.04f, 0.04f,
          1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f,  0.0f,  -1.0f },
        { 0.9f, 0.5f, 0.1f, 1.0f, 0.0f, 0.6f, 1.5f, 0.2f, 0.1f, 0.04f,
          0.5f, 0.0f, 0.0f, 1.0f, 0.0f, 0.6f, 0.8f, 0.0f, 0.0f, -1.0f },
        { 0.9f, 0.5f, 0.1f, 1.0f, 0.0f, 0.6f, 0.0f, 1.0f, 0.5f, 0.2f,
          0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.6f, 0.8f, 0.0f, 0.0f, -1.0f },
    } };
    // color, distance, x.
    constexpr std::array<Domain, 5> VOLUME_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.01, 100.0, true },
        { 0.0, 10.0, false },
    } };
    // A black channel through some and no volume; distance 0 and infinity, which mean no
    // attenuation; x = 0; and x / d past the float range.
    constexpr std::array<Input, 7> VOLUME_EDGES = { {
        { 0.0f, 0.5f, 1.0f, 1.0f, 1.0f },
        { 0.0f, 0.5f, 1.0f, 1.0f, 0.0f },
        { 0.0f, 0.5f, 1.0f, 0.0f, 1.0f },
        { 0.0f, 0.5f, 1.0f, INF, 1.0f },
        { 0.25f, 0.5f, 1.0f, 2.0f, 4.0f },
        { 0.0f, 0.5f, 1.0f, 2e-38f, 1e4f },
        { 0.0f, 0.5f, 1.0f, -1.0f, 1.0f },
    } };
    // n, v, ior.
    constexpr std::array<Domain, 7> REFRACTION_DOMAINS = { {
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { 1.0, 3.0, false },
    } };
    // Normal incidence, 45 degrees at ior 1 and 1.5, ior 0, and total internal reflection.
    constexpr std::array<Input, 5> REFRACTION_EDGES = { {
        { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.5f },
        { 0.0f, 0.0f, 1.0f, 0.70710677f, 0.0f, 0.70710677f, 1.0f },
        { 0.0f, 0.0f, 1.0f, 0.70710677f, 0.0f, 0.70710677f, 1.5f },
        { 0.0f, 0.0f, 1.0f, 0.70710677f, 0.0f, 0.70710677f, 0.0f },
        { 0.0f, 0.0f, 1.0f, 0.70710677f, 0.0f, 0.70710677f, 0.5f },
    } };
    // thickness, the cofactor rows, det, d; the cofactors are not those of any one matrix, which
    // the formula does not need.
    constexpr std::array<Domain, 14> THICKNESS_DOMAINS = { {
        { 0.0, 2.0, false },
        { -2.0, 2.0, false },
        { -2.0, 2.0, false },
        { -2.0, 2.0, false },
        { -2.0, 2.0, false },
        { -2.0, 2.0, false },
        { -2.0, 2.0, false },
        { -2.0, 2.0, false },
        { -2.0, 2.0, false },
        { -2.0, 2.0, false },
        { -4.0, 4.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
    } };
    // The identity, uniform scale 2 (cofactor 4, det 8), a mirror, an axis flattened along and
    // across the ray, and a zero direction.
    constexpr std::array<Input, 6> THICKNESS_EDGES = { {
        { 0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.6f, 0.8f },
        { 0.5f, 4.0f, 0.0f, 0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f, 4.0f, 8.0f, 0.0f, 0.6f, 0.8f },
        { 0.5f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f, 0.0f },
        { 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f },
        { 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f },
        { 0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f },
    } };
    // RGB9E5 radiance over the whole format, from below its smallest step past its largest value.
    constexpr std::array<Domain, 3> RGB9E5_DOMAINS = { {
        { 0x1.0p-30, 0x1.0p17, true },
        { 0x1.0p-30, 0x1.0p17, true },
        { 0x1.0p-30, 0x1.0p17, true },
    } };
    // Black; NaN, negative values and infinity; the largest value and past it; powers of two; the
    // carry into the next exponent; the smallest step and half of it; a channel below the step of
    // a much larger one.
    constexpr std::array<Input, 13> RGB9E5_EDGES = { {
        { 0.0f, 0.0f, 0.0f },
        { NAN_F, -1.0f, 2.0f },
        { -INF, INF, 0.5f },
        { 65408.0f, 65504.0f, 1e6f },
        { 1.0f, 0.5f, 0.25f },
        { 0x1.0p15f, 0x1.0p-8f, 0x1.0p-16f },
        { 0x1.0p-17f, 0x1.0p-20f, 0x1.0p-24f },
        { 0.99999994f, 0.5f, 0.0f },
        { 511.75f, 1.0f, 0.0f },
        { 0x1.0p-24f, 0x1.0p-25f, 0x1.8p-25f },
        { 1000.0f, 0.01f, 3.0f },
        { 0.1f, 0.2f, 0.3f },
        { -0.0f, 1e-40f, 7.0f },
    } };
    // A packed word as its low and high 16 bits.
    constexpr std::array<Domain, 2> WORD_DOMAINS = { { { 0.0, 65535.0, false }, { 0.0, 65535.0, false } } };
    // Zero, every bit set, each field's top alone.
    constexpr std::array<Input, 5> WORD_EDGES = { {
        { 0.0f, 0.0f },
        { 65535.0f, 65535.0f },
        { 511.0f, 0.0f },
        { 0.0f, 32768.0f },
        { 0.0f, 63.0f },
    } };
    constexpr std::array<Domain, 3> UNORM10_DOMAINS = { {
        { -0.1, 1.1, false },
        { -0.1, 1.1, false },
        { -0.1, 1.1, false },
    } };
    // The ends, past them, NaN, and codes' halfway points.
    constexpr std::array<Input, 5> UNORM10_EDGES = { {
        { 0.0f, 1.0f, 0.5f },
        { -1.0f, 2.0f, NAN_F },
        { 0.5f / 1023.0f, 1.5f / 1023.0f, 1022.5f / 1023.0f },
        { INF, -INF, 0.25f },
        { 0.49999997f / 1023.0f, 0.75f, 0.999f },
    } };
    // Transmission roughness, width over 1024 and the top level.
    constexpr std::array<Domain, 3> LOD_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.1, 16.0, true },
        { 0.0, 15.0, false },
    } };
    // Smooth glass, a full blur at 1024 wide, the clamp at the top and a top of 0.
    constexpr std::array<Input, 5> LOD_EDGES = { {
        { 0.0f, 1.0f, 10.0f },
        { 0.0f, 3.75f, 11.0f },
        { 1.0f, 1.0f, 10.0f },
        { 1.0f, 3.75f, 11.0f },
        { 1.0f, 1.0f, 0.0f },
    } };
    // ior and dispersion.
    constexpr std::array<Domain, 2> SPREAD_DOMAINS = { { { 0.0, 3.0, false }, { 0.0, 20.0, false } } };
    constexpr std::array<Input, 3> SPREAD_EDGES = { { { 1.5f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } } };
    constexpr std::array<Domain, 1> SPAN_DOMAINS = { { { 0.01, 4000.0, true } } };
    // Both ends of the fade, each count's last span and the first of the next, and where the blur starts.
    constexpr std::array<Input, 11> SPAN_EDGES = { {
        { 0.0f },
        { 0.25f },
        { 0.5f },
        { 8.0f },
        { 8.001f },
        { 12.0f },
        { 16.0f },
        { 20.0f },
        { 20.001f },
        { 24.0f },
        { 48.0f },
    } };
    // A sample's number and the count.
    constexpr std::array<Domain, 2> SAMPLE_DOMAINS = { { { 0.0, 7.0, false }, { 8.0, 24.0, false } } };
    constexpr std::array<Input, 4> SAMPLE_EDGES = { {
        { 0.0f, 8.0f },
        { 7.0f, 8.0f },
        { 11.0f, 24.0f },
        { 23.0f, 24.0f },
    } };
    // red, blue and the position.
    constexpr std::array<Domain, 3> SPECTRUM_DOMAINS = { {
        { -100.0, 100.0, false },
        { -100.0, 100.0, false },
        { -2.0, 2.0, false },
    } };
    constexpr std::array<Input, 3> SPECTRUM_EDGES = { {
        { -3.0f, 5.0f, -1.0f },
        { -3.0f, 5.0f, 0.0f },
        { -3.0f, 5.0f, 1.0f },
    } };
    // A level-0 position, a level and the level's size.
    constexpr std::array<Domain, 3> POSITION_DOMAINS = { {
        { -4.0, 4100.0, false },
        { 0.0, 15.99, false },
        { 1.0, 4096.0, false },
    } };
    // Both ends of an odd level, the last texel center of a 1-texel level, and a position the
    // scaled size would put past the last center.
    constexpr std::array<Input, 5> POSITION_EDGES = { {
        { 0.0f, 1.0f, 3.0f },
        { 6.0f, 1.0f, 3.0f },
        { 100.0f, 7.0f, 1.0f },
        { 6.75f, 1.0f, 3.0f },
        { 2.5f, 2.0f, 1.0f },
    } };
    constexpr std::array<Domain, 14> BILINEAR_DOMAINS = { {
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 10.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
    } };
    // Each corner's own position, and equal corners.
    constexpr std::array<Input, 3> BILINEAR_EDGES = { {
        { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 0.0f, 0.0f },
        { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 1.0f, 1.0f },
        { 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 0.3f, 0.7f },
    } };
    constexpr std::array<Input, 2> TENT_EDGES = { {
        { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f },
        { 8.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 8.0f },
    } };
    // Node depth, sample depth, a perspective projection's terms (a = 0, c = 1: view depth
    // b / (d + e)) and eps 1e-3 of the node's view depth.
    constexpr std::array<Domain, 8> GUARD_DOMAINS = { {
        { 1e-3, 1.0, true },
        { 0.0, 1.0, false },
        { 0.0, 0.0, false },
        { 0.01, 1.0, false },
        { 1.0, 1.0, false },
        { 0.0, 1e-3, false },
        { 1e-3, 1e-3, false },
        { 0.0, 0.0, false },
    } };
    // Far content under the infinite perspective (view depth 0.1 / d) and an orthographic view
    // (view depth 10 - 10 d, eps 1e-3); content behind, level with, just in front of and well in
    // front of the node.
    constexpr std::array<Input, 7> GUARD_EDGES = { {
        { 0.01f, 0.0f, 0.0f, 0.1f, 1.0f, 0.0f, 1e-3f, 0.0f },
        { 0.01f, 0.005f, 0.0f, 0.1f, 1.0f, 0.0f, 1e-3f, 0.0f },
        { 0.01f, 0.01f, 0.0f, 0.1f, 1.0f, 0.0f, 1e-3f, 0.0f },
        { 0.01f, 0.0100005f, 0.0f, 0.1f, 1.0f, 0.0f, 1e-3f, 0.0f },
        { 0.01f, 0.02f, 0.0f, 0.1f, 1.0f, 0.0f, 1e-3f, 0.0f },
        { 0.5f, 0.0f, -1.0f, 1.0f, 0.0f, 0.1f, 0.0f, 1e-3f },
        { 0.5f, 0.50005f, -1.0f, 1.0f, 0.0f, 0.1f, 0.0f, 1e-3f },
    } };
    // roughness, F0, specular weight, N.V, BRDF table scale and bias, in IBL_DOMAINS' ranges.
    constexpr std::array<Domain, 8> REMAINDER_DOMAINS = { {
        { 0.03, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 1e-4, 1.0, false },
        { 0.3, 0.7, false },
        { 0.0, 0.3, false },
    } };
    // F0 0, Ess = 1 at grazing view, the table's smallest Ess, a colored F0, and no specular lobe.
    constexpr std::array<Input, 5> REMAINDER_EDGES = { {
        { 0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.6f, 0.2f },
        { 0.03f, 0.04f, 0.04f, 0.04f, 1.0f, 1e-4f, 0.7f, 0.3f },
        { 1.0f, 0.25f, 0.25f, 0.25f, 1.0f, 1.0f, 0.3f, 0.0f },
        { 0.5f, 0.1f, 0.3f, 0.2f, 0.5f, 0.5f, 0.6f, 0.2f },
        { 0.5f, 1.0f, 1.0f, 1.0f, 0.0f, 0.5f, 0.6f, 0.2f },
    } };

    // The clearcoat factor, F0 and N.V.
    constexpr std::array<Domain, 3> COAT_WEIGHT_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 1e-4, 1.0, false },
    } };
    // Head on and grazing at ior 1.5, no coat, and ior 0's F0.
    constexpr std::array<Input, 4> COAT_WEIGHT_EDGES = { {
        { 1.0f, 0.04f, 1.0f },
        { 1.0f, 0.04f, 1e-4f },
        { 0.0f, 0.04f, 0.5f },
        { 0.5f, 1.0f, 0.5f },
    } };
    // Roughness, N.L, N.V and N.H.
    constexpr std::array<Domain, 4> COAT_DIRECT_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 1e-4, 1.0, false },
        { 0.0, 1.0, false },
    } };
    // The peak of the smoothest lobe, a light behind the coat, and the roughest.
    constexpr std::array<Input, 3> COAT_DIRECT_EDGES = { {
        { 0.0f, 0.5f, 0.5f, 1.0f },
        { 0.5f, 0.0f, 0.5f, 0.7f },
        { 1.0f, 1.0f, 1.0f, 1.0f },
    } };
    // Roughness, N.V, N.L and N.H.
    constexpr std::array<Domain, 4> SHEEN_DIRECT_DOMAINS = { {
        { 0.0, 1.0, false },
        { 1e-4, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
    } };
    // The least roughness across the surface and just off it, a light behind the surface and one on the
    // horizon, both sides of the shadowing's middle, and a half vector along the normal.
    constexpr std::array<Input, 7> SHEEN_DIRECT_EDGES = { {
        { 0.0f, 1e-4f, 1e-4f, 0.0f },
        { 0.07f, 0.1f, 0.1f, 0.1f },
        { 0.5f, 1e-4f, 0.0f, 0.5f },
        { 1.0f, 1e-4f, 1e-7f, 0.5f },
        { 0.5f, 0.5f, 0.49999997f, 0.5f },
        { 0.5f, 0.49999997f, 0.5f, 0.5f },
        { 1.0f, 1.0f, 1.0f, 1.0f },
    } };
    constexpr std::array<Domain, 2> SHEEN_ALBEDO_DOMAINS = { { { 0.0, 1.0, false }, { 1e-4, 1.0, false } } };
    // Where the fit reaches 1, and the corners.
    constexpr std::array<Input, 5> SHEEN_ALBEDO_EDGES = { {
        { 0.0f, 1e-4f },
        { 0.07f, 0.02f },
        { 0.0f, 1.0f },
        { 1.0f, 1e-4f },
        { 1.0f, 1.0f },
    } };
    // Black, and each channel the strongest.
    constexpr std::array<Input, 5> SHEEN_TRANSMITTANCE_EDGES = { {
        { 0.0f, 0.0f, 0.0f, 1.0f },
        { 1.0f, 1.0f, 1.0f, 1.0f },
        { 0.9f, 0.4f, 0.8f, 0.5f },
        { 0.2f, 0.9f, 0.8f, 0.5f },
        { 0.2f, 0.4f, 0.9f, 0.5f },
    } };
    // The ends, and zero.
    constexpr std::array<Input, 4> HALF_TURN_EDGES = { { { -0.5f }, { 0.0f }, { 1e-6f }, { 0.5f } } };
    // Quarters of a turn, both signs, and a whole number far out.
    constexpr std::array<Input, 7> TURN_EDGES = {
        { { 0.0f }, { 0.25f }, { 0.5f }, { 0.75f }, { 1.0f }, { -0.25f }, { 1e6f } }
    };
    // The film's ior and thickness, roughness, N.V, the film's factor, the base's F0 and its specular weight.
    // At more grazing views the F0 is a small difference divided by a small one.
    constexpr std::array<Domain, 9> FILM_DOMAINS = { {
        { 1.0, 3.0, false },
        { 0.0, 1500.0, false },
        { 0.0, 1.0, false },
        { 0.1, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
    } };
    // No thickness, a film of air, no film, one far too thick for color, a white metal and a base without
    // reflection, reflectances around the film's own under it, and no specular weight. Last, a base of the
    // film's own index, where rounding must not decide the sign of the interference.
    constexpr std::array<Input, 11> FILM_EDGES = { {
        { 1.3f, 0.0f, 0.0f, 1.0f, 1.0f, 0.04f, 0.04f, 0.04f, 1.0f },
        { 1.0f, 400.0f, 0.5f, 0.5f, 1.0f, 0.04f, 0.5f, 0.9f, 1.0f },
        { 1.3f, 400.0f, 0.5f, 0.5f, 0.0f, 0.04f, 0.5f, 0.9f, 0.5f },
        { 1.5f, 1e6f, 0.2f, 0.7f, 1.0f, 0.04f, 0.5f, 0.9f, 1.0f },
        { 1.3f, 300.0f, 0.1f, 0.8f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f },
        { 1.5f, 300.0f, 0.0f, 0.6f, 1.0f, 0.039f, 0.0401f, 0.041f, 1.0f },
        { 1.3f, 500.0f, 0.3f, 0.6f, 0.5f, 0.04f, 0.2f, 0.9f, 0.0f },
        { 1.5f, 300.0f, 0.1f, 0.3f, 1.0f, 0.04f, 0.04f, 0.04f, 1.0f },
        { 1.65f, 300.0f, 0.1f, 0.3f, 1.0f, 0.0601637593f, 0.0601637593f, 0.0601637593f, 1.0f },
        { 1.7f, 300.0f, 0.1f, 0.3f, 1.0f, 0.0672153635f, 0.0672153635f, 0.0672153635f, 1.0f },
        { 1.75f, 300.0f, 0.1f, 0.3f, 1.0f, 0.0743801653f, 0.0743801653f, 0.0743801653f, 1.0f },
    } };
    // The roughness, the strength and a scene::AnisotropyRule, which the formula takes as the nearest whole.
    constexpr std::array<Domain, 3> STRETCH_DOMAINS = {
        { { 0.0, 1.0, false }, { 0.0, 1.0, false }, { 0.0, 2.4, false } }
    };
    // Every rule at the ends of the strength on a smooth and a rough surface.
    constexpr std::array<Input, 9> STRETCH_EDGES = { {
        { 0.0f, 0.0f, 0.0f },
        { 0.0f, 0.0f, 1.0f },
        { 0.0f, 0.0f, 2.0f },
        { 0.0f, 1.0f, 0.0f },
        { 0.0f, 1.0f, 1.0f },
        { 0.0f, 1.0f, 2.0f },
        { 1.0f, 1.0f, 0.0f },
        { 1.0f, 1.0f, 1.0f },
        { 1.0f, 1.0f, 2.0f },
    } };
    // The normal, the frame's normal, tangent and handedness, and the direction in it. Normals and tangents
    // keep apart, where the direction in the surface would be a small difference.
    constexpr std::array<Domain, 12> TANGENT_DOMAINS = { {
        { -0.3, 0.3, false },
        { -0.3, 0.3, false },
        { 0.5, 1.0, false },
        { -0.3, 0.3, false },
        { -0.3, 0.3, false },
        { 0.5, 1.0, false },
        { 0.5, 1.0, false },
        { -0.3, 0.3, false },
        { -0.3, 0.3, false },
        { -1.0, 1.0, false },
        { 0.1, 1.0, false },
        { -1.0, 1.0, false },
    } };
    // No tangent, on a normal along z and on one along x, no direction, and a tangent along the normal.
    constexpr std::array<Input, 4> TANGENT_EDGES = { {
        { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f },
        { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f },
        { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f },
    } };
    // The stretch, and the directions to the eye and the light, whose lengths do not count.
    constexpr std::array<Domain, 9> STRETCHED_LOBE_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 2.4, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { 0.02, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -0.2, 1.0, false },
    } };
    // The peak of the smoothest lobe and of a stretched one, an eye behind the surface, and light from exactly
    // behind the eye, from the surface's back.
    constexpr std::array<Input, 4> STRETCHED_LOBE_EDGES = { {
        { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f },
        { 0.0f, 1.0f, 1.0f, 0.6f, 0.0f, 0.8f, -0.6f, 0.0f, 0.8f },
        { 0.4f, 0.8f, 0.0f, 0.6f, 0.6f, -0.1f, -0.6f, 0.2f, 0.8f },
        { 0.4f, 0.8f, 0.0f, 0.6f, 0.0f, 0.8f, -0.6f, 0.0f, -0.8f },
    } };
    // The stretch and the direction to the eye.
    constexpr std::array<Domain, 6> ARC_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 2.4, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { 0.02, 1.0, false },
    } };
    // No stretch, the most samples, and an eye behind the surface along and across the tangent.
    constexpr std::array<Input, 5> ARC_EDGES = { {
        { 0.5f, 0.0f, 0.0f, 0.3f, 0.2f, 1.0f },
        { 0.3f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f },
        { 0.1f, 1.0f, 1.0f, 0.5f, 0.1f, 1.0f },
        { 0.3f, 0.7f, 0.0f, 1.0f, 0.0f, -0.1f },
        { 0.3f, 0.7f, 0.0f, 0.0f, 1.0f, -0.1f },
    } };
    // A black, a white and a colored coat, and one that reflects everything.
    constexpr std::array<Input, 4> COAT_TRANSMITTANCE_EDGES = { {
        { 0.0f, 0.0f, 0.0f, 1.0f, 0.04f },
        { 1.0f, 1.0f, 1.0f, 1.0f, 0.04f },
        { 0.2f, 0.4f, 0.8f, 0.5f, 0.5f },
        { 0.2f, 0.4f, 0.8f, 1.0f, 1.0f },
    } };
    // The octants, the axes, both sides of the reduction's bound tan(pi / 8), a texel from the
    // seam, and magnitudes far apart.
    constexpr std::array<Input, 17> ARC_TANGENT_EDGES = { {
        { 0.0f, 0.0f },
        { 0.0f, 1.0f },
        { 0.0f, -1.0f },
        { 1.0f, 0.0f },
        { -1.0f, 0.0f },
        { 1.0f, 1.0f },
        { 1.0f, -1.0f },
        { -1.0f, 1.0f },
        { -1.0f, -1.0f },
        { 0.41421354f, 1.0f },
        { 0.4142136f, 1.0f },
        { -1.0f, 0.4142136f },
        { 1e-4f, -1.0f },
        { -1e-4f, -1.0f },
        { 1e-30f, -1.0f },
        { 1e-30f, 1.0f },
        { 1.0f, 1e-30f },
    } };
    // The axes, both poles with a trace of a horizontal part, both sides of the seam at -X, and rays
    // far from unit length.
    constexpr std::array<Input, 13> EQUIRECT_UV_EDGES = { {
        { 1.0f, 0.0f, 0.0f },
        { -1.0f, 0.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f },
        { 0.0f, -1.0f, 0.0f },
        { 0.0f, 0.0f, 1.0f },
        { 0.0f, 0.0f, -1.0f },
        { 1.0f, 1.0f, 1.0f },
        { 1e-4f, 1.0f, -1e-4f },
        { -1e-4f, -1.0f, 1e-4f },
        { -1.0f, 0.1f, 1e-4f },
        { -1.0f, 0.1f, -1e-4f },
        { 1e4f, -2e4f, 3e4f },
        { -1e-4f, 2e-4f, -3e-4f },
    } };
    // A ray through a wide view and the level of its center.
    constexpr std::array<Domain, 4> EQUIRECT_LEVEL_DOMAINS = { {
        { -8.0, 8.0, false },
        { -8.0, 8.0, false },
        { -8.0, 8.0, false },
        { -50.0, 14.0, false },
    } };
    constexpr std::array<Input, 3> EQUIRECT_LEVEL_EDGES = { {
        { 0.0f, 0.0f, -1.0f, 0.0f },
        { 0.0f, 0.0f, -1.0f, 3.25f },
        { 1.0f, -1.0f, -1.0f, -0.5f },
    } };

    // Color, roughness, then the directions to the eye and to the light over a surface facing +Z. The edges
    // are a white and a black surface, no roughness, both directions along the normal, a light behind the
    // eye at grazing angles and one opposite it.
    constexpr std::array<Domain, 10> ROUGH_COLOR_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { 0.02, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { 0.02, 1.0, false },
    } };
    constexpr std::array<Input, 7> ROUGH_COLOR_EDGES = { {
        { 1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.0f, 0.5f, 0.0f, 0.5f, 0.5f },
        { 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.5f, 0.0f, 0.5f, 0.5f },
        { 0.8f, 0.5f, 0.3f, 0.0f, 0.5f, 0.0f, 0.5f, 0.6f, 0.2f, 0.5f },
        { 0.8f, 0.5f, 0.3f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f },
        { 0.8f, 0.5f, 0.3f, 1.0f, 1.0f, 0.0f, 0.02f, 1.0f, 0.0f, 0.02f },
        { 0.8f, 0.5f, 0.3f, 1.0f, 1.0f, 0.0f, 0.02f, -1.0f, 0.0f, 0.02f },
        { 7.0f, 6.0f, 1.5f, 1.0f, 0.5f, 0.0f, 0.5f, 0.0f, 0.5f, 0.5f },
    } };
    constexpr std::array<Input, 4> ROUGH_EVEN_EDGES = { {
        { 1.0f, 1.0f, 1.0f, 1.0f, 1e-4f },
        { 0.8f, 0.5f, 0.3f, 0.0f, 0.5f },
        { 0.8f, 0.5f, 0.3f, 1.0f, 1.0f },
        { 7.0f, 6.0f, 1.5f, 1.0f, 0.5f },
    } };
    // As SH_EDGES, with the directions to normalize: constant radiance seen along the normal and across
    // it, and a term along each.
    constexpr Input rough_sh_edge(size_t term, const std::array<float, 3> &v)
    {
        Input x{};
        x[term * 3] = 1.0f;
        x[29] = 1.0f;
        x[30] = v[0];
        x[31] = v[1];
        x[32] = v[2];
        return x;
    }
    constexpr std::array<Input, 5> ROUGH_SH_EDGES = {
        rough_sh_edge(0, { 0.0f, 0.0f, 1.0f }), rough_sh_edge(0, { 1.0f, 0.0f, 0.0f }),
        rough_sh_edge(2, { 0.6f, 0.0f, 0.8f }), rough_sh_edge(3, { 1.0f, 0.0f, 0.0f }),
        rough_sh_edge(8, { 1.0f, 0.0f, 0.0f }),
    };
    // Color, roughness, N.V, irradiance and what the lobe adds to it, at most as large and of either sign.
    constexpr std::array<Domain, 11> ROUGH_RADIANCE_DOMAINS = { {
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 1e-4, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { 0.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
        { -1.0, 1.0, false },
    } };
    constexpr std::array<Input, 2> ROUGH_RADIANCE_EDGES = { {
        { 0.8f, 0.5f, 0.3f, 1.0f, 0.5f, 0.5f, 0.5f, 0.5f, -0.6f, 0.0f, 0.4f },
        { 1.0f, 1.0f, 1.0f, 0.0f, 0.5f, 1.0f, 0.5f, 0.0f, 1.0f, 1.0f, 1.0f },
    } };

    // CPU bounds: exp2's and log2's are the polynomials' (shared_math_body.h). pow's follows from
    // them for |y log2 x| up to 20, as over its domain here: 2^(y log2 x (1 + e)) is off by a
    // factor of about 1 + ln(2) |y log2 x| e. The others are the largest error seen on x86-64,
    // rounded up: absolute for results within [-1, 1] and for sh_irradiance (see SH_EDGES), relative
    // for results that span orders of magnitude. AgX's is the largest absolute one, because the
    // terms of its contrast polynomial reach about 40 near 1 and cancel to a result below 1.
    // brdf_direct's is the largest relative one: near v_dot_h = 0 the diffuse weight 1 - fd
    // cancels to about (1 - F0) 5 v_dot_h.
    // GPU bounds: the largest errors lavapipe, RADV, NVIDIA and KosmicKrisp showed, rounded up by
    // about half, except log2's, which is Vulkan's stated precision (2^-21 absolute in [0.5, 2],
    // 3 ulp elsewhere).
    inline const std::array<Case, 100> &cases()
    {
        static const std::array<Case, 100> all = { {
            { SharedFn::SrgbEncode,
              "srgb_encode",
              1,
              1,
              { 0.0, 1.0, false },
              {},
              2e-7,
              0.0,
              SRGB_ENCODE_EDGES,
              3e-7,
              0.0 },
            { SharedFn::SrgbDecode,
              "srgb_decode",
              1,
              1,
              { 0.0, 1.0, false },
              {},
              3e-7,
              0.0,
              SRGB_DECODE_EDGES,
              6e-7,
              0.0 },
            { SharedFn::TonemapKhronosNeutral,
              "tonemap_khronos_neutral",
              3,
              3,
              { 1e-6, 1e3, true },
              {},
              2e-7,
              0.0,
              TONEMAP_EDGES,
              2e-7,
              0.0 },
            { SharedFn::TonemapAgx, "tonemap_agx", 3, 3, { 1e-6, 1e3, true }, {}, 3e-5, 0.0, TONEMAP_EDGES, 4e-5, 0.0 },
            { SharedFn::TonemapAces,
              "tonemap_aces",
              3,
              3,
              { 1e-6, 1e3, true },
              {},
              5e-7,
              0.0,
              TONEMAP_EDGES,
              6e-7,
              0.0 },
            { SharedFn::TonemapNone, "tonemap_none", 3, 3, { 0.0, 2.0, false }, {}, 0.0, 0.0, TONEMAP_EDGES, 0.0, 0.0 },
            { SharedFn::Exp2, "exp2", 1, 1, { -150.0, 128.0, false }, {}, 1.5e-45, 1.1e-7, EXP2_EDGES, 1.5e-45, 4e-7 },
            { SharedFn::Log2, "log2", 1, 1, { 1e-45, 3e38, true }, {}, 7.1e-8, 7.1e-8, LOG2_EDGES, 4.8e-7, 3.6e-7 },
            { SharedFn::Pow, "pow", 2, 1, {}, POW_DOMAINS, 0.0, 2e-6, POW_EDGES, 0.0, 3e-6 },
            { SharedFn::F0FromIor, "f0_from_ior", 1, 1, { 1.0, 3.0, false }, {}, 3e-8, 0.0, IOR_EDGES, 8e-8, 0.0 },
            { SharedFn::GgxDistribution, "ggx_distribution", 2, 1, {}, GGX_DOMAINS, 0.0, 4e-7, GGX_EDGES, 0.0, 6e-7 },
            { SharedFn::SmithVisibility,
              "smith_visibility",
              3,
              1,
              {},
              SMITH_DOMAINS,
              0.0,
              2e-7,
              SMITH_EDGES,
              0.0,
              3e-7 },
            { SharedFn::FresnelSchlick,
              "fresnel_schlick",
              4,
              3,
              { 0.0, 1.0, false },
              {},
              3e-7,
              0.0,
              FRESNEL_EDGES,
              3.5e-7,
              0.0 },
            { SharedFn::AlphaOf, "alpha_of", 1, 1, { 0.0, 1.0, false }, {}, 0.0, 8e-8, ALPHA_EDGES, 0.0, 9e-8 },
            { SharedFn::BrdfDirect, "brdf_direct", 15, 3, {}, BRDF_DOMAINS, 0.0, 1e-4, BRDF_EDGES, 0.0, 1.4e-4 },
            { SharedFn::IblRadiance, "ibl_radiance", 22, 3, {}, IBL_DOMAINS, 0.0, 3e-6, IBL_EDGES, 0.0, 3e-6 },
            { SharedFn::ShIrradiance,
              "sh_irradiance",
              30,
              3,
              { -1.0, 1.0, false },
              {},
              6e-7,
              0.0,
              SH_EDGES,
              8e-7,
              0.0 },
            { SharedFn::RangeWindow, "range_window", 2, 1, {}, RANGE_DOMAINS, 2e-7, 0.0, RANGE_EDGES, 5.5e-7, 0.0 },
            { SharedFn::DecayFalloff, "decay_falloff", 2, 1, {}, DECAY_DOMAINS, 0.0, 2e-7, DECAY_EDGES, 0.0, 2e-7 },
            { SharedFn::AttenuationFalloff,
              "attenuation_falloff",
              4,
              1,
              {},
              ATTENUATION_DOMAINS,
              0.0,
              2e-7,
              ATTENUATION_EDGES,
              0.0,
              2.5e-7 },
            { SharedFn::SpotCone, "spot_cone", 3, 1, {}, SPOT_DOMAINS, 4e-7, 0.0, SPOT_EDGES, 4e-7, 0.0 },
            // Near v_dot_h = 0 the diffuse weight 1 - F cancels, and a driver that fuses F's
            // multiply-add (Vulkan allows it; KosmicKrisp does) moves it by an ulp of 1. Times
            // c_diff / pi that is up to 2e-8 absolute, so the GPU bound allows a few such ulps.
            { SharedFn::BrdfDirectSpecular,
              "brdf_direct_specular",
              11,
              3,
              {},
              BRDF_SPECULAR_DOMAINS,
              0.0,
              2.5e-5,
              BRDF_SPECULAR_EDGES,
              1e-7,
              2.5e-5 },
            { SharedFn::IblRadianceSpecular,
              "ibl_radiance_specular",
              16,
              3,
              {},
              IBL_SPECULAR_DOMAINS,
              0.0,
              1.8e-6,
              IBL_SPECULAR_EDGES,
              0.0,
              1.8e-6 },
            { SharedFn::NormalMapped,
              "normal_mapped",
              11,
              3,
              {},
              NORMAL_DOMAINS,
              8.5e-7,
              0.0,
              NORMAL_EDGES,
              1.2e-6,
              0.0 },
            { SharedFn::OcclusionWeight,
              "occlusion_weight",
              2,
              1,
              { 0.0, 1.0, false },
              {},
              1.1e-7,
              0.0,
              OCCLUSION_EDGES,
              1.1e-7,
              0.0 },
            { SharedFn::ResolvedOpacity,
              "resolved_opacity",
              3,
              1,
              { 0.0, 1.0, false },
              {},
              8.5e-8,
              0.0,
              OPACITY_EDGES,
              8.5e-8,
              0.0 },
            { SharedFn::LightmapResult,
              "lightmap_result",
              6,
              3,
              {},
              LIGHTMAP_DOMAINS,
              0.0,
              9e-8,
              LIGHTMAP_EDGES,
              0.0,
              9e-8 },
            { SharedFn::SplitIrradiance,
              "split_irradiance",
              7,
              3,
              {},
              SPLIT_DOMAINS,
              0.0,
              1.5e-7,
              SPLIT_EDGES,
              0.0,
              2.2e-7 },
            { SharedFn::ShadowRow, "shadow_row", 5, 1, { 0.0, 1.0, false }, {}, 4.8e-7, 0.0, ROW_EDGES, 4.8e-7, 0.0 },
            { SharedFn::ShadowFilter,
              "shadow_filter",
              5,
              1,
              {},
              FILTER_DOMAINS,
              1.6e-7,
              0.0,
              FILTER_EDGES,
              1.6e-7,
              0.0 },
            { SharedFn::ShadowDepthBias,
              "shadow_depth_bias",
              2,
              1,
              {},
              BIAS_DOMAINS,
              0.0,
              1.8e-7,
              BIAS_EDGES,
              0.0,
              2.8e-7 },
            { SharedFn::ShadowNormalOffset,
              "shadow_normal_offset",
              1,
              1,
              { 1e-6, 1e4, true },
              {},
              0.0,
              6e-8,
              OFFSET_EDGES,
              0.0,
              9e-8 },
            { SharedFn::GroundWeight,
              "ground_weight",
              3,
              1,
              { 1e-3, 205786.0, true },
              {},
              0.0,
              1.7e-7,
              WEIGHT_EDGES,
              0.0,
              2.3e-7 },
            // The quotient of a rounded sum near 0.5: up to five ulps on the GPU.
            { SharedFn::GroundShadow,
              "ground_shadow",
              4,
              1,
              {},
              GROUND_DOMAINS,
              1.5e-7,
              0.0,
              GROUND_EDGES,
              1.5e-7,
              0.0 },
            // Against acos itself: the bound is Abramowitz and Stegun's 6.8e-5.
            { SharedFn::AoAcos, "ao_acos", 1, 1, { -1.0, 1.0, false }, {}, 7e-5, 0.0, ACOS_EDGES, 7e-5, 0.0 },
            { SharedFn::AoFalloff, "ao_falloff", 2, 1, {}, FALLOFF_DOMAINS, 4e-7, 0.0, FALLOFF_EDGES, 4e-7, 0.0 },
            { SharedFn::AoHorizon, "ao_horizon", 4, 1, {}, HORIZON_DOMAINS, 2e-7, 0.0, HORIZON_EDGES, 2e-7, 0.0 },
            // The GPU may fuse the jitter's multiply and add, which moves it by an
            // ulp of up to 40 and the share by up to 2t/steps times that.
            { SharedFn::AoStepShare, "ao_step_share", 5, 1, {}, STEP_DOMAINS, 2e-6, 1e-6, STEP_EDGES, 4e-6, 1e-6 },
            // Against XeGTAO's integral with exact angles: the arc cosine's error dominates.
            { SharedFn::AoSlice, "ao_slice", 5, 1, {}, SLICE_DOMAINS, 1e-4, 0.0, SLICE_EDGES, 1e-4, 0.0 },
            { SharedFn::AoVisibility,
              "ao_visibility",
              3,
              1,
              {},
              VISIBILITY_DOMAINS,
              1e-7,
              3e-6,
              VISIBILITY_EDGES,
              1e-7,
              6e-6 },
            { SharedFn::AoEdgeWeight,
              "ao_edge_weight",
              2,
              1,
              {},
              EDGE_DOMAINS,
              6e-7,
              0.0,
              EDGE_WEIGHT_EDGES,
              6e-7,
              0.0 },
            // Encode: the integer grid's half step on top of the arithmetic. Decode: unit length
            // from inputs anywhere in the square.
            { SharedFn::AoOctEncode,
              "ao_oct_encode",
              3,
              2,
              { -1.0, 1.0, false },
              {},
              1.6e-5,
              0.0,
              OCT_ENCODE_EDGES,
              1.6e-5,
              0.0 },
            { SharedFn::AoOctDecode,
              "ao_oct_decode",
              2,
              3,
              { -1.0, 1.0, false },
              {},
              4e-7,
              0.0,
              OCT_DECODE_EDGES,
              6e-7,
              0.0 },
            { SharedFn::NormalUsable,
              "normal_usable",
              1,
              1,
              {},
              NORMAL_USABLE_DOMAINS,
              0.0,
              0.0,
              NORMAL_USABLE_EDGES,
              0.0,
              0.0 },
            { SharedFn::FxaaLuma, "fxaa_luma", 3, 1, { 0.0, 1.0, false }, {}, 2e-7, 0.0, {}, 2e-7, 0.0 },
            { SharedFn::FxaaRange, "fxaa_range", 5, 1, {}, FXAA_RANGE_DOMAINS, 6e-8, 0.0, FXAA_RANGE_EDGES, 6e-8, 0.0 },
            { SharedFn::FxaaOrientation,
              "fxaa_orientation",
              9,
              1,
              { 0.0, 1.0, false },
              {},
              2e-6,
              0.0,
              FXAA_ORIENTATION_EDGES,
              3e-6,
              0.0 },
            { SharedFn::FxaaSubpixel,
              "fxaa_subpixel",
              10,
              1,
              {},
              FXAA_SUBPIXEL_DOMAINS,
              2e-6,
              0.0,
              FXAA_SUBPIXEL_EDGES,
              3e-6,
              0.0 },
            { SharedFn::FxaaOffset,
              "fxaa_offset",
              6,
              1,
              {},
              FXAA_OFFSET_DOMAINS,
              2e-7,
              0.0,
              FXAA_OFFSET_EDGES,
              4e-7,
              0.0 },
            // A code is a floor, so an error in the encode below a step can still move it by one
            // where the floor's argument lies near a whole number.
            { SharedFn::EncodeUnorm8Dithered,
              "encode_unorm8_dithered",
              2,
              1,
              {},
              DITHER_DOMAINS,
              1.0,
              0.0,
              DITHER_EDGES,
              1.0,
              0.0 },
            // Codes are floors, as for encode_unorm8_dithered.
            { SharedFn::Unorm8Code, "unorm8_code", 1, 1, { -0.5, 1.5, false }, {}, 1.0, 0.0, {}, 1.0, 0.0 },
            { SharedFn::DitherCode, "dither_code", 2, 1, {}, DITHER_DOMAINS, 1.0, 0.0, DITHER_EDGES, 1.0, 0.0 },
            { SharedFn::StudioTerms, "studio_terms", 19, 2, {}, STUDIO_DOMAINS, 1e-6, 1e-5, STUDIO_EDGES, 1e-6, 1e-5 },
            // z is the square root of 1 - r^2, which near the rim takes the root of r^2's rounding.
            { SharedFn::MatcapNormal,
              "matcap_normal",
              2,
              3,
              { -0.2, 1.2, false },
              {},
              5e-4,
              0.0,
              MATCAP_NORMAL_EDGES,
              5e-4,
              0.0 },
            { SharedFn::MatcapUv, "matcap_uv", 3, 2, { -1.0, 1.0, false }, {}, 1e-7, 0.0, {}, 1e-7, 0.0 },
            // The filter divides the rounding of positions near 2 by footprints down to 0.001 cells.
            { SharedFn::UvCheckerColor,
              "uv_checker_color",
              4,
              3,
              {},
              CHECKER_DOMAINS,
              5e-4,
              0.0,
              CHECKER_EDGES,
              5e-4,
              0.0 },
            { SharedFn::NormalViewColor,
              "normal_view_color",
              3,
              3,
              { -1.0, 1.0, false },
              {},
              1e-6,
              0.0,
              NORMAL_VIEW_EDGES,
              1e-6,
              0.0 },
            { SharedFn::EdgeDistance,
              "edge_distance",
              3,
              1,
              {},
              BARYCENTRIC_DOMAINS,
              0.0,
              1e-6,
              BARYCENTRIC_EDGES,
              0.0,
              1e-6 },
            // The rounding of a sum of operands up to 8.
            { SharedFn::LineCoverage, "line_coverage", 2, 1, {}, LINE_DOMAINS, 1e-6, 0.0, LINE_EDGES, 1e-6, 0.0 },
            { SharedFn::ApplyIorToRoughness,
              "apply_ior_to_roughness",
              2,
              1,
              {},
              APPLY_IOR_DOMAINS,
              0.0,
              1e-7,
              APPLY_IOR_EDGES,
              0.0,
              1e-7 },
            // Relative to the lobe, except where the weight cancels to near 0.
            { SharedFn::TransmissionBtdf,
              "transmission_btdf",
              20,
              3,
              {},
              BTDF_DOMAINS,
              1e-6,
              1e-4,
              BTDF_EDGES,
              2e-6,
              1.5e-4 },
            // The GPU's exp2 and log2 are coarser than the CPU's polynomials.
            { SharedFn::VolumeAttenuation,
              "volume_attenuation",
              5,
              3,
              {},
              VOLUME_DOMAINS,
              1.5e-7,
              0.0,
              VOLUME_EDGES,
              2e-5,
              0.0 },
            { SharedFn::RefractionDirection,
              "refraction_direction",
              7,
              3,
              {},
              REFRACTION_DOMAINS,
              1.5e-6,
              0.0,
              REFRACTION_EDGES,
              1.5e-6,
              0.0 },
            { SharedFn::WorldThickness,
              "world_thickness",
              14,
              1,
              {},
              THICKNESS_DOMAINS,
              0.0,
              6e-7,
              THICKNESS_EDGES,
              0.0,
              6e-7 },
            // The packing is exact: every product scales by a power of two or rounds as the
            // reference does.
            { SharedFn::Rgb9e5Pack, "rgb9e5_pack", 3, 2, {}, RGB9E5_DOMAINS, 0.0, 0.0, RGB9E5_EDGES, 0.0, 0.0 },
            { SharedFn::Rgb9e5Unpack, "rgb9e5_unpack", 2, 3, {}, WORD_DOMAINS, 0.0, 0.0, WORD_EDGES, 0.0, 0.0 },
            { SharedFn::Unorm10x3Pack, "unorm10x3_pack", 3, 2, {}, UNORM10_DOMAINS, 0.0, 0.0, UNORM10_EDGES, 0.0, 0.0 },
            // One rounding of the product.
            { SharedFn::Unorm10x3Unpack, "unorm10x3_unpack", 2, 3, {}, WORD_DOMAINS, 0.0, 6e-8, WORD_EDGES, 0.0, 6e-8 },
            { SharedFn::BackdropLod, "backdrop_lod", 3, 1, {}, LOD_DOMAINS, 2e-6, 0.0, LOD_EDGES, 4e-6, 0.0 },
            // The rounding of p + 0.5 and of the result, positions up to 4100.
            { SharedFn::BackdropPosition,
              "backdrop_position",
              3,
              1,
              {},
              POSITION_DOMAINS,
              1e-4,
              0.0,
              POSITION_EDGES,
              1e-4,
              0.0 },
            { SharedFn::BackdropBilinear,
              "backdrop_bilinear",
              14,
              3,
              {},
              BILINEAR_DOMAINS,
              1.5e-6,
              0.0,
              BILINEAR_EDGES,
              2.5e-6,
              0.0 },
            { SharedFn::TentCombine,
              "tent_combine",
              12,
              3,
              { 0.0, 100.0, false },
              {},
              0.0,
              2.5e-7,
              TENT_EDGES,
              0.0,
              2.5e-7 },
            // A view depth's rounding over eps, 1e-3 of it.
            { SharedFn::DepthGuard, "depth_guard", 8, 1, {}, GUARD_DOMAINS, 2e-4, 0.0, GUARD_EDGES, 2e-4, 0.0 },
            // Within [0, 1]: one minus terms up to 1.
            { SharedFn::DielectricRemainder,
              "dielectric_remainder",
              8,
              1,
              {},
              REMAINDER_DOMAINS,
              3e-6,
              0.0,
              REMAINDER_EDGES,
              3e-6,
              0.0 },
            { SharedFn::CoatWeight,
              "coat_weight",
              3,
              1,
              {},
              COAT_WEIGHT_DOMAINS,
              0.0,
              1e-6,
              COAT_WEIGHT_EDGES,
              0.0,
              1e-6 },
            { SharedFn::CoatDirect,
              "coat_direct",
              4,
              1,
              {},
              COAT_DIRECT_DOMAINS,
              0.0,
              1e-6,
              COAT_DIRECT_EDGES,
              0.0,
              1e-6 },
            // Within [0, 1]: one minus terms up to 1.
            { SharedFn::CoatTransmittance,
              "coat_transmittance",
              5,
              3,
              { 0.0, 1.0, false },
              {},
              2.5e-7,
              0.0,
              COAT_TRANSMITTANCE_EDGES,
              2.5e-7,
              0.0 },
            // Rounding of the ratio, the polynomial and the added multiple of pi / 4.
            { SharedFn::ArcTangent2,
              "arc_tangent2",
              2,
              1,
              { -1.0, 1.0, false },
              {},
              0.0,
              4e-7,
              ARC_TANGENT_EDGES,
              0.0,
              8e-7 },
            // The bound that shared/equirect.slang states, and twice it for the GPU's division and
            // square root.
            { SharedFn::EquirectUv,
              "equirect_uv",
              3,
              2,
              { -1.0, 1.0, false },
              {},
              2e-7,
              0.0,
              EQUIRECT_UV_EDGES,
              4e-7,
              0.0 },
            { SharedFn::EquirectLevel,
              "equirect_level",
              4,
              1,
              {},
              EQUIRECT_LEVEL_DOMAINS,
              4e-6,
              0.0,
              EQUIRECT_LEVEL_EDGES,
              6e-6,
              0.0 },
            { SharedFn::SpecularLobe,
              "specular_lobe",
              4,
              1,
              {},
              COAT_DIRECT_DOMAINS,
              0.0,
              1e-6,
              COAT_DIRECT_EDGES,
              0.0,
              1e-6 },
            // The powers and exponentials carry the error of logarithms up to 100 and 25.
            { SharedFn::SheenDirect,
              "sheen_direct",
              4,
              1,
              {},
              SHEEN_DIRECT_DOMAINS,
              1e-6,
              1e-5,
              SHEEN_DIRECT_EDGES,
              1e-6,
              2.2e-5 },
            { SharedFn::SheenAlbedo,
              "sheen_albedo",
              2,
              1,
              {},
              SHEEN_ALBEDO_DOMAINS,
              1e-6,
              1e-6,
              SHEEN_ALBEDO_EDGES,
              1e-6,
              3e-6 },
            { SharedFn::SheenTransmittance,
              "sheen_transmittance",
              4,
              1,
              { 0.0, 1.0, false },
              {},
              1.5e-7,
              0.0,
              SHEEN_TRANSMITTANCE_EDGES,
              1.5e-7,
              0.0 },
            { SharedFn::SineOfHalfTurns,
              "sine_of_half_turns",
              1,
              1,
              { -0.5, 0.5, false },
              {},
              2.5e-7,
              0.0,
              HALF_TURN_EDGES,
              2.5e-7,
              0.0 },
            { SharedFn::CosineOfTurns,
              "cosine_of_turns",
              1,
              1,
              { -8.0, 8.0, false },
              {},
              1e-6,
              0.0,
              TURN_EDGES,
              1e-6,
              0.0 },
            { SharedFn::FilmF0, "film_f0", 8, 3, {}, FILM_DOMAINS, 6e-5, 0.0, FILM_EDGES, 6e-5, 0.0 },
            { SharedFn::FilmDielectricF0,
              "film_dielectric_f0",
              9,
              3,
              {},
              FILM_DOMAINS,
              6e-5,
              0.0,
              FILM_EDGES,
              6e-5,
              0.0 },
            { SharedFn::StretchOf, "stretch_of", 3, 3, {}, STRETCH_DOMAINS, 0.0, 3e-7, STRETCH_EDGES, 0.0, 3e-7 },
            { SharedFn::StretchTangent,
              "stretch_tangent",
              12,
              3,
              {},
              TANGENT_DOMAINS,
              4e-7,
              0.0,
              TANGENT_EDGES,
              4e-7,
              0.0 },
            { SharedFn::StretchedLobe,
              "stretched_lobe",
              9,
              1,
              {},
              STRETCHED_LOBE_DOMAINS,
              0.0,
              2.2e-5,
              STRETCHED_LOBE_EDGES,
              0.0,
              3.2e-5 },
            { SharedFn::ArcMean, "arc_mean", 6, 3, {}, ARC_DOMAINS, 2.6e-6, 0.0, ARC_EDGES, 3e-6, 0.0 },
            { SharedFn::RoughDiffuseColor,
              "rough_diffuse_color",
              10,
              3,
              {},
              ROUGH_COLOR_DOMAINS,
              1e-6,
              1e-6,
              ROUGH_COLOR_EDGES,
              1e-6,
              1e-6 },
            { SharedFn::RoughDiffuseEven,
              "rough_diffuse_even",
              5,
              3,
              { 0.0, 1.0, false },
              {},
              5e-7,
              0.0,
              ROUGH_EVEN_EDGES,
              5e-7,
              3e-7 },
            { SharedFn::RoughShIrradiance,
              "rough_sh_irradiance",
              33,
              3,
              { -1.0, 1.0, false },
              {},
              2e-6,
              0.0,
              ROUGH_SH_EDGES,
              2e-6,
              0.0 },
            { SharedFn::RoughDiffuseRadiance,
              "rough_diffuse_radiance",
              11,
              3,
              {},
              ROUGH_RADIANCE_DOMAINS,
              5e-7,
              0.0,
              ROUGH_RADIANCE_EDGES,
              5e-7,
              0.0 },
            { SharedFn::DispersionSpread,
              "dispersion_spread",
              2,
              1,
              {},
              SPREAD_DOMAINS,
              1.5e-7,
              1e-6,
              SPREAD_EDGES,
              1.5e-7,
              1e-6 },
            { SharedFn::SpectrumSampling,
              "spectrum_sampling",
              1,
              3,
              {},
              SPAN_DOMAINS,
              2e-6,
              0.0,
              SPAN_EDGES,
              2e-6,
              0.0 },
            { SharedFn::SpectrumColor, "spectrum_color", 2, 3, {}, SAMPLE_DOMAINS, 4e-7, 0.0, SAMPLE_EDGES, 4e-7, 0.0 },
            { SharedFn::SpectrumOffset,
              "spectrum_offset",
              3,
              1,
              {},
              SPECTRUM_DOMAINS,
              5e-5,
              0.0,
              SPECTRUM_EDGES,
              5e-5,
              0.0 },
        } };
        return all;
    }

    // splitmix64, so every platform and both halves draw the same inputs.
    struct Rng
    {
        uint64_t state = 0x2545f4914f6cdd1dull;
        double unit() noexcept
        {
            uint64_t z = state += 0x9e3779b97f4a7c15ull;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            z ^= z >> 31;
            return static_cast<double>(z >> 11) * 0x1.0p-53;
        }
    };

    inline float sample(const Domain &d, Rng &rng)
    {
        const double u = rng.unit();
        if (d.log_scale)
        {
            const double lo = std::log2(d.lo);
            return static_cast<float>(std::exp2(lo + (u * (std::log2(d.hi) - lo))));
        }
        return static_cast<float>(d.lo + (u * (d.hi - d.lo)));
    }

    // The edges, then RANDOM_INPUTS random inputs.
    inline std::vector<Input> inputs(const Case &c)
    {
        std::vector<Input> all(c.edges.begin(), c.edges.end());
        Rng rng;
        for (size_t i = 0; i < RANDOM_INPUTS; ++i)
        {
            Input v{};
            for (size_t ch = 0; ch < static_cast<size_t>(c.inputs); ++ch)
            {
                v[ch] = sample(c.domains.empty() ? c.domain : c.domains[ch], rng);
            }
            if (c.fn == SharedFn::IblRadiance)
            {
                // The diffuse light is a color's share of the irradiance. Drawn on its own it could be thousands of
                // times the rest, and then the rounding of its weight, a difference near 0, would be all there is.
                for (size_t ch = 0; ch < 3; ++ch)
                {
                    v[ch] *= v[18 + ch] / PI_F;
                }
            }
            all.push_back(v);
        }
        return all;
    }

    // The double references, the formulas of the shared files with every constant as written.
    namespace reference
    {
        inline double dot(const DColor &a, const DColor &b)
        {
            return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
        }
        inline DColor mul(const std::array<DColor, 3> &rows, const DColor &v)
        {
            return { dot(rows[0], v), dot(rows[1], v), dot(rows[2], v) };
        }
        inline double clamp01(double x)
        {
            return std::clamp(x, 0.0, 1.0);
        }

        inline double srgb_encode(double x)
        {
            return x <= 0.0031308 ? x * 12.92 : (1.055 * std::pow(x, 1.0 / 2.4)) - 0.055;
        }
        inline double srgb_decode(double x)
        {
            return x <= 0.04045 ? x / 12.92 : std::pow((x + 0.055) / 1.055, 2.4);
        }

        inline DColor khronos_neutral(const DColor &color)
        {
            constexpr double start = 0.76;
            constexpr double desaturation = 0.15;
            const double x = std::min({ color[0], color[1], color[2] });
            const double offset = x < 0.08 ? x - (6.25 * x * x) : 0.04;
            DColor c = { color[0] - offset, color[1] - offset, color[2] - offset };
            const double peak = std::max({ c[0], c[1], c[2] });
            if (peak < start)
            {
                return c;
            }
            const double d = 1.0 - start;
            const double new_peak = 1.0 - (d * d / (peak + d - start));
            const double g = 1.0 - (1.0 / ((desaturation * (peak - new_peak)) + 1.0));
            for (double &ch : c)
            {
                const double scaled = ch * (new_peak / peak);
                ch = scaled + ((new_peak - scaled) * g);
            }
            return c;
        }

        inline DColor agx(const DColor &color)
        {
            constexpr double min_ev = -12.47393;
            constexpr double max_ev = 4.026069;
            DColor c =
                mul({ { { 0.6274, 0.3293, 0.0433 }, { 0.0691, 0.9195, 0.0113 }, { 0.0164, 0.0880, 0.8956 } } }, color);
            c =
                mul({ { { 0.856627153315983, 0.0951212405381588, 0.0482516061458583 },
                        { 0.137318972929847, 0.761241990602591, 0.101439036467562 },
                        { 0.11189821299995, 0.0767994186031903, 0.811302368396859 } } },
                    c);
            for (double &x : c)
            {
                x = clamp01((std::log2(std::max(x, 1e-10)) - min_ev) / (max_ev - min_ev));
                const double x2 = x * x;
                const double x4 = x2 * x2;
                x = (15.5 * x4 * x2) - (40.14 * x4 * x) + (31.96 * x4) - (6.868 * x2 * x) + (0.4298 * x2) +
                    (0.1191 * x) - 0.00232;
            }
            c =
                mul({ { { 1.1271005818144368, -0.11060664309660323, -0.016493938717834573 },
                        { -0.1413297634984383, 1.157823702216272, -0.016493938717834257 },
                        { -0.14132976349843826, -0.11060664309660294, 1.2519364065950405 } } },
                    c);
            for (double &x : c)
            {
                x = std::pow(std::max(x, 0.0), 2.2);
            }
            c =
                mul({ { { 1.6605, -0.5876, -0.0728 }, { -0.1246, 1.1329, -0.0083 }, { -0.0182, -0.1006, 1.1187 } } },
                    c);
            return { clamp01(c[0]), clamp01(c[1]), clamp01(c[2]) };
        }

        inline DColor aces(const DColor &color)
        {
            DColor c =
                mul({ { { 0.59719, 0.35458, 0.04823 }, { 0.07600, 0.90834, 0.01566 }, { 0.02840, 0.13383, 0.83777 } } },
                    color);
            for (double &v : c)
            {
                v = ((v * (v + 0.0245786)) - 0.000090537) / ((v * ((0.983729 * v) + 0.4329510)) + 0.238081);
            }
            c =
                mul({ { { 1.60475, -0.53108, -0.07367 },
                        { -0.10208, 1.10813, -0.00605 },
                        { -0.00327, -0.07276, 1.07602 } } },
                    c);
            return { clamp01(c[0]), clamp01(c[1]), clamp01(c[2]) };
        }

        // Shading, from the sources the shared files name, with the clamps written as the callers'
        // contract states them.
        constexpr double PI = std::numbers::pi;

        inline double f0_from_ior(double ior)
        {
            const double r = (ior - 1.0) / (ior + 1.0);
            return r * r;
        }
        inline double alpha_of(double roughness)
        {
            const double r = std::max(roughness, 0.03);
            return r * r;
        }
        inline double ggx_distribution(double n_dot_h, double alpha)
        {
            const double a2 = alpha * alpha;
            const double f = (n_dot_h * n_dot_h * (a2 - 1.0)) + 1.0;
            return a2 / (PI * f * f);
        }
        inline double smith_visibility(double n_dot_l, double n_dot_v, double alpha)
        {
            const double a2 = alpha * alpha;
            const double sum = (n_dot_l * std::sqrt((n_dot_v * n_dot_v * (1.0 - a2)) + a2)) +
                               (n_dot_v * std::sqrt((n_dot_l * n_dot_l * (1.0 - a2)) + a2));
            return sum == 0.0 ? 0.0 : 0.5 / sum;
        }
        inline double fresnel_schlick(double f0, double v_dot_h)
        {
            return f0 + ((1.0 - f0) * std::pow(1.0 - v_dot_h, 5.0));
        }
        inline double specular_lobe(double roughness, double n_dot_l, double n_dot_v, double n_dot_h)
        {
            const double alpha = alpha_of(roughness);
            return ggx_distribution(n_dot_h, alpha) * smith_visibility(n_dot_l, n_dot_v, alpha);
        }
        // In brdf_direct's own parameters.
        inline DColor brdf_of_lobe(const std::array<double, SHARED_INPUTS> &x)
        {
            const double metallic = x[6];
            const double weight = x[10];
            const double lobe = x[11];
            const double v_dot_h = x[13];
            const double fd = weight * fresnel_schlick(std::max({ x[7], x[8], x[9] }), v_dot_h);
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                const double dielectric =
                    (x[14] * (1.0 - fd) * x[c] / PI) + (weight * fresnel_schlick(x[7 + c], v_dot_h) * lobe);
                const double metal = fresnel_schlick(x[3 + c], v_dot_h) * lobe;
                out[c] = (((1.0 - metallic) * dielectric) + (metallic * metal)) * x[12];
            }
            return out;
        }
        // Of an isotropic surface whose metal reflects its base color: base color, metallic, roughness, F0,
        // specular weight, n_dot_l, n_dot_v, n_dot_h, v_dot_h, diffuse weight.
        inline DColor brdf_direct(const std::array<double, SHARED_INPUTS> &x)
        {
            return brdf_of_lobe({ x[0], x[1], x[2], x[0], x[1], x[2], x[3], x[5], x[6], x[7], x[8],
                                  specular_lobe(x[4], x[9], x[10], x[11]), x[9], x[12], x[13] });
        }
        inline double
        fss_ess(double f0, double roughness, double n_dot_v, double scale, double bias, double weight = 1.0)
        {
            const double f = f0 + ((std::max(1.0 - roughness, f0) - f0) * std::pow(1.0 - n_dot_v, 5.0));
            return weight * ((f * scale) + bias);
        }
        inline double fms_ems(double f0, double single, double scale, double bias, double weight = 1.0)
        {
            const double ems = 1.0 - (scale + bias);
            const double f_avg = weight * (f0 + ((1.0 - f0) / 21.0));
            return single * f_avg * ems / (1.0 - (ems * f_avg));
        }
        // KHR_materials_clearcoat, with Standard Surface's coat color.
        inline double coat_weight(double clearcoat, double f0, double n_dot_v)
        {
            return clearcoat * fresnel_schlick(f0, n_dot_v);
        }
        inline double coat_direct(double roughness, double n_dot_l, double n_dot_v, double n_dot_h)
        {
            return specular_lobe(roughness, n_dot_l, n_dot_v, n_dot_h) * n_dot_l;
        }
        inline DColor coat_transmittance(const DColor &color, double clearcoat, double weight)
        {
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                out[c] = (1.0 - (clearcoat * (1.0 - color[c]))) * (1.0 - weight);
            }
            return out;
        }
        // The energy-preserving Oren-Nayar model in the paper's own terms, which the shared code regroups.
        inline constexpr double EON_C1 = 0.5 - (2.0 / (3.0 * std::numbers::pi));
        inline constexpr double EON_C2 = (2.0 / 3.0) - (28.0 / (15.0 * std::numbers::pi));
        inline double eon_g(double cosine)
        {
            const double m = 1.0 - cosine;
            return (0.0571085289 * m) + (0.491881867 * m * m) - (0.332181442 * m * m * m) +
                   (0.0714429953 * m * m * m * m);
        }
        // The share of white light from everywhere that leaves toward a cosine at the first bounce, and
        // its mean over the hemisphere.
        inline double eon_albedo(double roughness, double cosine)
        {
            return (1.0 + (roughness * eon_g(cosine))) / (1.0 + (EON_C1 * roughness));
        }
        inline double eon_mean_albedo(double roughness)
        {
            return (1.0 + (EON_C2 * roughness)) / (1.0 + (EON_C1 * roughness));
        }
        // The color of the light that leaves after several bounces.
        inline double eon_bounced(double color, double roughness)
        {
            const double mean = eon_mean_albedo(roughness);
            const double again = std::min(color, 1.0);
            return color * again * mean / (1.0 - (again * (1.0 - mean)));
        }
        // The lobe times pi.
        inline DColor rough_color(const DColor &color, double roughness, double n_dot_l, double n_dot_v, double l_dot_v)
        {
            const double s = l_dot_v - (n_dot_l * n_dot_v);
            const double t = s > 0.0 ? std::max(n_dot_l, n_dot_v) : 1.0;
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                const double once = color[c] * (1.0 + (roughness * s / t)) / (1.0 + (EON_C1 * roughness));
                // At roughness 0 nothing is left for the later bounces, and their share is 0 over 0.
                const double again =
                    roughness > 0.0 ? eon_bounced(color[c], roughness) * (1.0 - eon_albedo(roughness, n_dot_l)) *
                                          (1.0 - eon_albedo(roughness, n_dot_v)) / (1.0 - eon_mean_albedo(roughness))
                                    : 0.0;
                out[c] = once + again;
            }
            return out;
        }
        // Its share of light from everywhere.
        inline DColor rough_even(const DColor &color, double roughness, double n_dot_v)
        {
            const double albedo = eon_albedo(roughness, n_dot_v);
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                out[c] = (color[c] * albedo) + (eon_bounced(color[c], roughness) * (1.0 - albedo));
            }
            return out;
        }
        // The environment's radiance along `d` from prep's nine coefficients of channel `c`, the first inputs. Along
        // a longer or shorter vector band 1 scales with its length and band 2 with the square.
        inline double sh_radiance(const std::array<double, SHARED_INPUTS> &x, size_t c, const DColor &d)
        {
            const std::array<double, 9> basis = { 0.282095,
                                                  0.488603 * d[1],
                                                  0.488603 * d[2],
                                                  0.488603 * d[0],
                                                  1.092548 * d[0] * d[1],
                                                  1.092548 * d[1] * d[2],
                                                  0.315392 * ((3.0 * d[2] * d[2]) - dot(d, d)),
                                                  1.092548 * d[0] * d[2],
                                                  0.546274 * ((d[0] * d[0]) - (d[1] * d[1])) };
            double out = 0.0;
            for (size_t k = 0; k < basis.size(); ++k)
            {
                out += x[(k * 3) + c] * basis[k];
            }
            return out;
        }
        // shared/diffuse.slang's six fits, each times the radiance's terms along `n` and along the part of `v`
        // across it.
        inline DColor rough_sh_irradiance(const std::array<double, SHARED_INPUTS> &x, const DColor &n, const DColor &v)
        {
            const double m = clamp01(dot(n, v));
            const double u = 1.0 - m;
            const DColor a = { v[0] - (n[0] * m), v[1] - (n[1] * m), v[2] - (n[2] * m) };
            const double along_n =
                (0.103125 * u) + (0.922156 * u * u) - (1.072397 * u * u * u) + (0.321463 * u * u * u * u);
            const double along_nn =
                (0.044479 * u) + (0.22218 * u * u) - (0.795599 * u * u * u) + (0.396021 * u * u * u * u);
            const double along_a = 1.4398966 - (0.78539816 * m) + (0.13089969 * m * m * m);
            const double along_aa = 0.258992 - (0.32335 * m) + (0.084339 * m * m);
            const double along_na = 1.2042772 - (0.52359878 * m * m) + (0.15707963 * m * m * m * m);
            const auto odd = [&x](size_t c, const DColor &d)
            { return ((x[3 + c] * d[1]) + (x[6 + c] * d[2]) + (x[9 + c] * d[0])) * 0.488603; };
            const auto even = [&x, &odd](size_t c, const DColor &d)
            { return sh_radiance(x, c, d) - (x[c] * 0.282095) - odd(c, d); };
            const DColor sum = { n[0] + a[0], n[1] + a[1], n[2] + a[2] };
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                // The form of the two vectors, from the squares of their sum.
                const double mixed = 0.5 * (even(c, sum) - even(c, n) - even(c, a));
                out[c] = (x[c] * 0.282095 * std::numbers::pi * eon_g(m)) + (odd(c, n) * along_n) +
                         (odd(c, a) * along_a) + (even(c, n) * along_nn) + (even(c, a) * along_aa) + (mixed * along_na);
            }
            return out;
        }
        inline DColor rough_radiance(
            const DColor &color, double roughness, double n_dot_v, const DColor &irradiance, const DColor &leaning
        )
        {
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                const double first = std::max(irradiance[c] + (leaning[c] * roughness), 0.0);
                out[c] = ((color[c] * first / (1.0 + (EON_C1 * roughness))) +
                          (eon_bounced(color[c], roughness) * (1.0 - eon_albedo(roughness, n_dot_v)) * irradiance[c])) /
                         std::numbers::pi;
            }
            return out;
        }
        // KHR_materials_sheen at a roughness of at least 0.07, from the extension's own listing.
        inline double sheen_lambda(double alpha, double cosine)
        {
            const double t = (1.0 - alpha) * (1.0 - alpha);
            const auto curve = [t](double x)
            {
                const double a = std::lerp(21.5473, 25.3245, t);
                const double b = std::lerp(3.82987, 3.32435, t);
                const double c = std::lerp(0.19823, 0.16801, t);
                const double d = std::lerp(-1.97760, -1.27393, t);
                const double e = std::lerp(-4.32054, -4.85967, t);
                return (a / (1.0 + (b * std::pow(x, c)))) + (d * x) + e;
            };
            return std::exp(cosine < 0.5 ? curve(cosine) : (2.0 * curve(0.5)) - curve(1.0 - cosine));
        }
        inline double sheen_direct(double roughness, double n_dot_v, double n_dot_l, double n_dot_h)
        {
            if (n_dot_l <= 0.0)
            {
                return 0.0;
            }
            const double alpha = std::max(roughness, 0.07) * std::max(roughness, 0.07);
            const double sine = std::sqrt(1.0 - (n_dot_h * n_dot_h));
            const double distribution = (2.0 + (1.0 / alpha)) * std::pow(sine, 1.0 / alpha) / (2.0 * PI);
            const double visibility =
                1.0 / ((1.0 + sheen_lambda(alpha, n_dot_v) + sheen_lambda(alpha, n_dot_l)) * 4.0 * n_dot_v * n_dot_l);
            return distribution * visibility * n_dot_l;
        }
        // The fit that shared/sheen.slang states.
        inline double sheen_albedo(double roughness, double n_dot_v)
        {
            const double r = std::max(roughness, 0.07);
            const double i = 1.0 / (r + 0.1);
            const double c0 = -1.1435 + (0.7954 * r) + (0.3343 * i);
            const double c1 = 3.4634 - (2.9014 * r) - (3.1462 * i);
            const double c2 = -1.3945 + (1.4691 * r) + (0.6245 * i);
            return std::min(std::exp(c0 + (c1 * n_dot_v) + (c2 * n_dot_v * n_dot_v)), 1.0);
        }
        inline double sheen_transmittance(const DColor &color, double albedo)
        {
            return 1.0 - (std::max({ color[0], color[1], color[2] }) * albedo);
        }
        // KHR_materials_iridescence, its listing with the phase shifts on RGB and the reflectance at normal
        // incidence worked back from the reflectance at the lobe's mean angle. The first shift fades from one sign to
        // the other around a base of the film's index.
        inline double film_angle(double roughness, double n_dot_v)
        {
            return std::min(
                n_dot_v + (roughness * roughness * (1.92 - (1.25 * roughness)) * (1.0 - (1.31 * n_dot_v))), 1.0
            );
        }
        inline DColor film_sensitivity(double path)
        {
            const double phase = 2.0 * PI * path * 1e-9;
            const auto lobe = [phase](double value, double position, double variance)
            {
                return value * std::sqrt(2.0 * PI * variance) * std::cos(position * phase) *
                       std::exp(-phase * phase * variance) / 1.0685e-7;
            };
            return mul(
                { { { 3.2404542, -1.5371385, -0.4985314 },
                    { -0.9692660, 1.8760108, 0.0415560 },
                    { 0.0556434, -0.2040259, 1.0572252 } } },
                { lobe(5.4856e-13, 1.6810e6, 4.3278e9) + lobe(9.7470e-14, 2.2399e6, 4.5282e9),
                  lobe(4.4201e-13, 1.7953e6, 9.3046e9), lobe(5.2481e-13, 2.2084e6, 6.6121e9) }
            );
        }
        inline DColor
        film_f0(double ior, double thickness, double roughness, double n_dot_v, double factor, const DColor &f0)
        {
            const double v_dot_h = film_angle(roughness, n_dot_v);
            const double inside = std::sqrt(1.0 - ((1.0 - (v_dot_h * v_dot_h)) / (ior * ior)));
            const double path = 2.0 * ior * thickness * inside;
            const DColor once = film_sensitivity(path);
            const DColor twice = film_sensitivity(2.0 * path);
            const double weight = std::min(std::pow(1.0 - v_dot_h, 5.0), 0.9999);
            const double r12 = fresnel_schlick(f0_from_ior(ior), v_dot_h);
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                const double root = std::sqrt(std::min(f0[c], 0.9999));
                const double base_ior = (1.0 + root) / (1.0 - root);
                const double ratio = (base_ior - ior) / (base_ior + ior);
                const double r23 = fresnel_schlick(ratio * ratio, inside);
                const double r123 = std::min(r12 * r23, 0.9999);
                const double rs = (1.0 - r12) * (1.0 - r12) * r23 / (1.0 - r123);
                const double cm = (rs - (1.0 - r12)) * std::sqrt(r123);
                const double shifted = -once[c] * std::clamp(ratio * 1e3, -1.0, 1.0);
                const double film = r12 + rs + (2.0 * cm * shifted) + (2.0 * cm * std::sqrt(r123) * twice[c]);
                out[c] = std::lerp(f0[c], clamp01((film - weight) / (1.0 - weight)), factor);
            }
            return out;
        }
        inline DColor film_dielectric_f0(
            double ior,
            double thickness,
            double roughness,
            double n_dot_v,
            double factor,
            const DColor &f0,
            double weight
        )
        {
            DColor out =
                film_f0(ior, thickness, roughness, n_dot_v, factor, { f0[0] * weight, f0[1] * weight, f0[2] * weight });
            for (double &c : out)
            {
                c /= std::max(std::lerp(weight, 1.0, factor), 1e-6);
            }
            return out;
        }
        inline DColor cross(const DColor &a, const DColor &b)
        {
            return { (a[1] * b[2]) - (a[2] * b[1]), (a[2] * b[0]) - (a[0] * b[2]), (a[0] * b[1]) - (a[1] * b[0]) };
        }
        inline DColor unit(const DColor &a)
        {
            const double inverse = 1.0 / std::sqrt(dot(a, a));
            return { a[0] * inverse, a[1] * inverse, a[2] * inverse };
        }
        // GGX with an alpha along its unit tangent and one across it: KHR_materials_anisotropy's rule for them,
        // Standard Surface's or OpenPBR's.
        struct Stretch
        {
            double along = 1.0;
            double across = 1.0;
            DColor tangent = { 1.0, 0.0, 0.0 };
            DColor bitangent = { 0.0, 1.0, 0.0 };
        };
        inline Stretch stretch_of(double roughness, double strength, double rule)
        {
            const double alpha = alpha_of(roughness);
            const double q = std::max(1.0 - strength, 0.02);
            Stretch s;
            if (rule < 0.5)
            {
                s.along = std::lerp(alpha, 1.0, strength * strength);
                s.across = alpha;
            }
            else if (rule < 1.5)
            {
                s.along = alpha / std::sqrt(q);
                s.across = alpha * std::sqrt(q);
            }
            else
            {
                s.along = alpha * std::sqrt(2.0 / (1.0 + (q * q)));
                s.across = q * s.along;
            }
            s.along = std::min(s.along, 1.0);
            s.across = std::max(s.across, alpha_of(0.0));
            return s;
        }
        inline double stretched_roughness(const Stretch &s)
        {
            return std::pow(((s.along * s.along) + (s.across * s.across)) / 2.0, 0.25);
        }
        // The unit direction in the surface of (x, y) in the frame of `mesh_n`, `t` and the handedness w, or any
        // where there is none.
        inline DColor
        stretch_tangent(const DColor &n, const DColor &mesh_n, const DColor &t, double w, double x, double y)
        {
            const DColor b = cross(mesh_n, t);
            const double tt = dot(t, t);
            const double bb = w * w * dot(b, b);
            DColor axis{};
            for (size_t c = 0; c < 3; ++c)
            {
                axis.at(c) =
                    (tt > 0.0 ? x * t.at(c) / std::sqrt(tt) : 0.0) + (bb > 0.0 ? y * w * b.at(c) / std::sqrt(bb) : 0.0);
            }
            const double along = dot(axis, n);
            DColor flat = { axis[0] - (along * n[0]), axis[1] - (along * n[1]), axis[2] - (along * n[2]) };
            if (dot(flat, flat) <= 1e-12)
            {
                flat = cross(n, std::abs(n[2]) < 0.9 ? DColor{ 0.0, 0.0, 1.0 } : DColor{ 1.0, 0.0, 0.0 });
            }
            return unit(flat);
        }
        inline double stretched_root(const Stretch &s, const DColor &d, double n_dot_d)
        {
            return std::hypot(s.along * dot(s.tangent, d), s.across * dot(s.bitangent, d), n_dot_d);
        }
        // D V, from the extension's listing.
        inline double stretched_lobe(const Stretch &s, const DColor &n, const DColor &v, const DColor &l)
        {
            const double n_dot_l = clamp01(dot(n, l));
            if (n_dot_l == 0.0 && dot(v, l) < -1.0 + 1e-12)
            {
                // No half vector: the peak, which N.L then takes to 0.
                return 1.0 / (PI * s.along * s.across) * 0.5 / (std::max(dot(n, v), 1e-4) * stretched_root(s, l, 0.0));
            }
            const double n_dot_v = std::clamp(dot(n, v), 1e-4, 1.0);
            const DColor h = unit({ l[0] + v[0], l[1] + v[1], l[2] + v[2] });
            const double a2 = s.along * s.across;
            const double squared = std::pow(dot(s.tangent, h) / s.along, 2.0) +
                                   std::pow(dot(s.bitangent, h) / s.across, 2.0) + std::pow(clamp01(dot(n, h)), 2.0);
            const double visibility =
                0.5 / ((n_dot_l * stretched_root(s, v, n_dot_v)) + (n_dot_v * stretched_root(s, l, n_dot_l)));
            return visibility / (PI * a2 * squared * squared);
        }
        // The mean direction of what a surface facing +Z reflects toward `v` through an arc of blurred
        // reflections (shared/anisotropy.slang), each summed from its own angle.
        inline DColor arc_mean(const Stretch &s, DColor v)
        {
            v[2] = std::max(v[2], 1e-4);
            v = unit(v);
            const double extent = std::sqrt(std::max((s.along * s.along) - (s.across * s.across), 1e-8));
            const double blur = std::max(std::sqrt(s.across), 0.2 * clamp01(50.0 * extent));
            const double middle = 0.5 * std::atan2(v[0], v[2]);
            const double low = std::max(middle - (PI / 4.0), -std::atan(2.5 * extent));
            const double high = std::min(middle + (PI / 4.0), std::atan(2.5 * extent));
            const double gap = 0.05 + (0.13 * clamp01((blur - 0.39) / 0.01)) + (0.17 * clamp01((blur - 0.52) / 0.08));
            // The formula compares in float, where 0.2 is a little more.
            const bool single = blur < 0.2 - 1e-9;
            const int count = single ? 1 : std::min(static_cast<int>((high - low) / gap) + 1, 32);
            DColor sum{};
            double total = 0.0;
            for (int i = 0; i < count; ++i)
            {
                const double angle = single ? 0.0 : low + ((high - low) * (i + 0.5) / count);
                const DColor h = { std::sin(angle), 0.0, std::cos(angle) };
                const double v_dot_h = dot(v, h);
                const DColor l = { (2.0 * v_dot_h * h[0]) - v[0], -v[1], (2.0 * v_dot_h * h[2]) - v[2] };
                const double n_dot_l = std::max(l[2], 1e-4);
                // The integral of D across the streak is proportional to this power.
                const double d = std::pow(1.0 + std::pow(std::tan(angle) / extent, 2.0), -1.5);
                const double weight = d * v_dot_h / std::pow(h[2], 3.0) * n_dot_l /
                                      ((n_dot_l * stretched_root(s, v, v[2])) + (v[2] * stretched_root(s, l, n_dot_l)));
                total += weight;
                for (size_t c = 0; c < 3; ++c)
                {
                    sum.at(c) += weight * l.at(c);
                }
            }
            return { sum[0] / total, sum[1] / total, sum[2] / total };
        }
        // What the specular lobes of a dielectric leave of the environment's light, in the channel
        // where they leave the least.
        inline double dielectric_remainder(
            const DColor &f0, double weight, double roughness, double n_dot_v, double scale, double bias
        )
        {
            double least = 1.0;
            for (const double f : f0)
            {
                const double single = fss_ess(f, roughness, n_dot_v, scale, bias, weight);
                least = std::min(least, 1.0 - single - fms_ems(f, single, scale, bias, weight));
            }
            return least;
        }
        // In ibl_radiance's own parameters.
        inline DColor ibl_of_metal_f0(const std::array<double, SHARED_INPUTS> &x)
        {
            const double metallic = x[6];
            const double roughness = x[7];
            const double weight = x[11];
            const double n_dot_v = x[12];
            const double scale = x[13];
            const double bias = x[14];
            const double remainder =
                dielectric_remainder({ x[8], x[9], x[10] }, weight, roughness, n_dot_v, scale, bias);
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                const double prefiltered = x[15 + c];
                const double e = x[18 + c] / PI;
                const double single_d = fss_ess(x[8 + c], roughness, n_dot_v, scale, bias, weight);
                const double multiple_d = fms_ems(x[8 + c], single_d, scale, bias, weight);
                const double dielectric = (prefiltered * single_d) + (e * multiple_d) + (x[c] * x[21] * remainder);
                const double single_m = fss_ess(x[3 + c], roughness, n_dot_v, scale, bias);
                const double metal = (single_m * prefiltered) + (fms_ems(x[3 + c], single_m, scale, bias) * e);
                out[c] = dielectric + ((metal - dielectric) * metallic);
            }
            return out;
        }
        // Of a Lambertian surface whose metal reflects its base color: ibl_radiance's parameters with the base
        // color in place of the diffuse light and the metal's F0.
        inline DColor ibl_radiance(const std::array<double, SHARED_INPUTS> &x)
        {
            std::array<double, SHARED_INPUTS> all{
                x[0] * x[15] / PI, x[1] * x[16] / PI, x[2] * x[17] / PI, x[0], x[1], x[2]
            };
            std::copy_n(x.begin() + 3, 16, all.begin() + 6);
            return ibl_of_metal_f0(all);
        }
        // prep::sh_basis's constants times prep::COSINE_LOBE's bands, clamped at 0.
        inline DColor sh_irradiance(const std::array<double, SHARED_INPUTS> &x)
        {
            const double nx = x[27];
            const double ny = x[28];
            const double nz = x[29];
            const std::array<double, 9> weights = {
                PI * 0.282095,
                2.0 * PI / 3.0 * 0.488603 * ny,
                2.0 * PI / 3.0 * 0.488603 * nz,
                2.0 * PI / 3.0 * 0.488603 * nx,
                PI / 4.0 * 1.092548 * nx * ny,
                PI / 4.0 * 1.092548 * ny * nz,
                PI / 4.0 * 0.315392 * ((3.0 * nz * nz) - 1.0),
                PI / 4.0 * 1.092548 * nx * nz,
                PI / 4.0 * 0.546274 * ((nx * nx) - (ny * ny)),
            };
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                for (size_t k = 0; k < weights.size(); ++k)
                {
                    out[c] += x[(k * 3) + c] * weights[k];
                }
                out[c] = std::max(out[c], 0.0);
            }
            return out;
        }
        inline double range_window(double distance, double range)
        {
            return range <= 0.0 ? 1.0 : clamp01(1.0 - std::pow(distance / range, 4.0));
        }
        inline double decay_falloff(double distance, int decay)
        {
            const double d = std::max(distance, 1e-4);
            return decay >= 1 && decay <= 3 ? 1.0 / std::pow(d, decay) : 1.0;
        }
        inline double attenuation_falloff(double distance, double c, double l, double q)
        {
            return 1.0 / std::max(c + (l * distance) + (q * distance * distance), 1e-4);
        }
        inline double spot_cone(double cos_angle, double cos_outer, double cos_inner)
        {
            if (cos_inner <= cos_outer)
            {
                return cos_angle > cos_outer ? 1.0 : 0.0;
            }
            const double t = clamp01((cos_angle - cos_outer) / (cos_inner - cos_outer));
            return t * t;
        }

        // Material evaluation, from the KHR_materials_pbrSpecularGlossiness README (c_diff, F0 and
        // alpha), glTF 2.0's occlusionTexture.strength and MikkTSpace's per-pixel transform.
        inline double max_of(double a, double b, double c)
        {
            return std::max({ a, b, c });
        }
        inline DColor brdf_direct_specular(const std::array<double, SHARED_INPUTS> &x)
        {
            const double alpha = alpha_of(x[6]);
            const double n_dot_l = x[7];
            const double s = ggx_distribution(x[9], alpha) * smith_visibility(n_dot_l, x[8], alpha);
            const double kept = 1.0 - max_of(x[3], x[4], x[5]);
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                const double f = fresnel_schlick(x[3 + c], x[10]);
                out[c] = (((1.0 - f) * x[c] * kept / PI) + (f * s)) * n_dot_l;
            }
            return out;
        }
        inline DColor ibl_radiance_specular(const std::array<double, SHARED_INPUTS> &x)
        {
            const double kept = 1.0 - max_of(x[3], x[4], x[5]);
            const double roughness = x[6];
            const double n_dot_v = x[7];
            const double scale = x[8];
            const double bias = x[9];
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                const double f0 = x[3 + c];
                const double single = fss_ess(f0, roughness, n_dot_v, scale, bias);
                const double multiple = fms_ems(f0, single, scale, bias);
                const double e = x[13 + c] / PI;
                out[c] = (x[10 + c] * single) + (e * multiple) + (x[c] * kept * e * (1.0 - single - multiple));
            }
            return out;
        }
        inline DColor normal_mapped(const std::array<double, SHARED_INPUTS> &x)
        {
            const DColor n = { x[0], x[1], x[2] };
            const DColor t = { x[3], x[4], x[5] };
            const double w = x[6];
            const double scale = x[10];
            const DColor b = { w * ((n[1] * t[2]) - (n[2] * t[1])), w * ((n[2] * t[0]) - (n[0] * t[2])),
                               w * ((n[0] * t[1]) - (n[1] * t[0])) };
            const double tx = ((2.0 * x[7]) - 1.0) * scale;
            const double ty = ((2.0 * x[8]) - 1.0) * scale;
            const double tz = (2.0 * x[9]) - 1.0;
            DColor m{};
            for (size_t c = 0; c < 3; ++c)
            {
                m[c] = (tx * t[c]) + (ty * b[c]) + (tz * n[c]);
            }
            const bool degenerate = dot(b, b) == 0.0 || dot(m, m) == 0.0;
            const DColor &v = degenerate ? n : m;
            const double norm = std::sqrt(dot(v, v));
            return { v[0] / norm, v[1] / norm, v[2] / norm };
        }

        // Shadows and the ground catcher. The depth bias's tangent is tan(acos(n_dot_l)) here.
        inline double shadow_depth_bias(double n_dot_l, double texel_depth)
        {
            const double slope = std::min(std::tan(std::acos(clamp01(n_dot_l))), 2.0);
            return texel_depth * (1.0 + (2.0 * slope));
        }
        inline double ground_shadow(double ao, double indirect, double direct, double total)
        {
            return 1.0 - (total > 0.0 ? ((ao * indirect) + direct) / total : ao);
        }
        inline double saturate(double x)
        {
            return std::clamp(x, 0.0, 1.0);
        }
        // The rig's lights as studio_light and studio_terms add them up (styles.slang).
        inline std::array<double, 2> studio_light(const DColor &n, const DColor &v, const DColor &l, double radiance)
        {
            constexpr double alpha = 0.25;
            constexpr double f0 = 0.04;
            const double n_dot_l = clamp01(dot(n, l));
            const double n_dot_v = std::clamp(dot(n, v), 1e-4, 1.0);
            const DColor sum = { l[0] + v[0], l[1] + v[1], l[2] + v[2] };
            const double inv = 1.0 / std::sqrt(std::max(dot(sum, sum), 1e-30));
            const DColor h = { sum[0] * inv, sum[1] * inv, sum[2] * inv };
            const double n_dot_h = clamp01(dot(n, h));
            const double v_dot_h = clamp01(dot(v, h));
            const double fresnel = f0 + ((1.0 - f0) * std::pow(1.0 - v_dot_h, 5.0));
            const double specular =
                ggx_distribution(n_dot_h, alpha) * smith_visibility(n_dot_l, n_dot_v, alpha) * fresnel;
            const double lit = n_dot_l * radiance;
            return { (1.0 - fresnel) / std::numbers::pi * lit, specular * lit };
        }
        inline DColor studio_terms(const std::array<double, SHARED_INPUTS> &x)
        {
            const auto vec = [&](size_t c) { return DColor{ x[c], x[c + 1], x[c + 2] }; };
            const DColor n = vec(0);
            const DColor v = vec(3);
            const auto k = studio_light(n, v, vec(6), 2.7);
            const auto f = studio_light(n, v, vec(9), 0.75);
            const auto r = studio_light(n, v, vec(12), 1.4);
            const double t = 0.5 + (0.5 * dot(n, vec(15)));
            const double ambient = (0.06 + ((0.2 - 0.06) * t)) * x[18];
            return { k[0] + f[0] + r[0] + ambient, k[1] + f[1] + r[1], 0.0 };
        }
        inline DColor matcap_normal(double u, double v)
        {
            double x = (2.0 * u) - 1.0;
            double y = 1.0 - (2.0 * v);
            const double r2 = (x * x) + (y * y);
            const double z = std::sqrt(std::max(1.0 - r2, 0.0));
            if (r2 > 1.0)
            {
                x /= std::sqrt(r2);
                y /= std::sqrt(r2);
            }
            return { x, y, z };
        }
        inline double frac(double x)
        {
            return x - std::floor(x);
        }
        // The box filter of a unit square wave of period 2 over [x - w / 2, x + w / 2].
        inline double filtered_square(double x, double w)
        {
            return 2.0 * (std::abs(frac((x - (0.5 * w)) * 0.5) - 0.5) - std::abs(frac((x + (0.5 * w)) * 0.5) - 0.5)) /
                   w;
        }
        inline DColor uv_checker_color(const std::array<double, SHARED_INPUTS> &x)
        {
            const double fx = std::max(x[2] * 8.0, 1e-3);
            const double fy = std::max(x[3] * 8.0, 1e-3);
            const double dark = 0.5 - (0.5 * filtered_square(x[0] * 8.0, fx) * filtered_square(x[1] * 8.0, fy));
            const double shade = 1.0 - (0.7 * dark);
            const double gu = frac(x[0]);
            const double gv = frac(x[1]);
            return { srgb_decode((0.25 + (0.75 * gu)) * shade), srgb_decode((0.25 + (0.75 * gv)) * shade),
                     srgb_decode((0.25 + (0.75 * (1.0 - gu))) * shade) };
        }
        // XeGTAO's slice integral with exact angles, cos(2h - n) expanded over the given cos n and
        // sin n as the function does, so inputs that are not a unit pair still have one answer.
        inline double ao_slice(double cos_n, double sin_n, double length, double cos0, double cos1)
        {
            const double h1 = std::acos(std::clamp(cos0, -1.0, 1.0));
            const double h0 = -std::acos(std::clamp(cos1, -1.0, 1.0));
            const auto arc = [&](double h)
            { return (cos_n + (2.0 * h * sin_n) - ((std::cos(2.0 * h) * cos_n) + (std::sin(2.0 * h) * sin_n))) / 4.0; };
            return (length + ((1.0 - length) * 0.05)) * (arc(h0) + arc(h1));
        }
        // Octahedral coordinates without the integer grid; ao_oct_encode's bound covers its half step.
        inline DColor ao_oct_encode(const std::array<double, SHARED_INPUTS> &x)
        {
            const double sum = std::abs(x[0]) + std::abs(x[1]) + std::abs(x[2]);
            // Compared in float, as the function does.
            if (!(static_cast<float>(sum) > 0.5f && static_cast<float>(sum) < 2.0f))
            {
                return {};
            }
            const double inv = 1.0 / sum;
            const double px = x[0] * inv;
            const double py = x[1] * inv;
            if (!(x[2] < 0.0))
            {
                return { px, py, 0.0 };
            }
            const double sx = px >= 0.0 ? 1.0 : -1.0;
            const double sy = py >= 0.0 ? 1.0 : -1.0;
            return { (1.0 - std::abs(py)) * sx, (1.0 - std::abs(px)) * sy, 0.0 };
        }
        inline DColor ao_oct_decode(const std::array<double, SHARED_INPUTS> &x)
        {
            const double z = 1.0 - std::abs(x[0]) - std::abs(x[1]);
            const double t = std::max(-z, 0.0);
            const double nx = x[0] + (x[0] >= 0.0 ? -t : t);
            const double ny = x[1] + (x[1] >= 0.0 ? -t : t);
            const double len = std::sqrt((nx * nx) + (ny * ny) + (z * z));
            return { nx / len, ny / len, z / len };
        }
        // The threshold test in float as the function forms it, so a range that rounds across the
        // threshold differently in double does not count as an error.
        inline double fxaa_range(const std::array<double, SHARED_INPUTS> &x)
        {
            const double high = std::max({ x[0], x[1], x[2], x[3], x[4] });
            const double low = std::min({ x[0], x[1], x[2], x[3], x[4] });
            const auto range = static_cast<float>(high - low);
            const float threshold = std::max(0.0833f, static_cast<float>(high) * 0.166f);
            return range < threshold ? 0.0 : high - low;
        }
        inline double fxaa_orientation(const std::array<double, SHARED_INPUTS> &x)
        {
            const auto second = [](double a, double mid, double b) { return std::abs(a + b - (2.0 * mid)); };
            const double horizontal =
                second(x[5], x[4], x[7]) + (2.0 * second(x[1], x[0], x[2])) + second(x[6], x[3], x[8]);
            const double vertical =
                second(x[7], x[2], x[8]) + (2.0 * second(x[4], x[0], x[3])) + second(x[5], x[1], x[6]);
            return horizontal - vertical;
        }
        inline double fxaa_subpixel(const std::array<double, SHARED_INPUTS> &x)
        {
            const double mean = ((2.0 * (x[1] + x[2] + x[3] + x[4])) + x[5] + x[6] + x[7] + x[8]) / 12.0;
            const double c = saturate(std::abs(mean - x[0]) / x[9]);
            const double f = (3.0 - (2.0 * c)) * c * c;
            return f * f * 0.75;
        }
        inline double fxaa_offset(const std::array<double, SHARED_INPUTS> &x)
        {
            const bool center_low = x[4] < 0.0;
            const bool good = x[0] < x[1] ? (x[2] < 0.0) != center_low : (x[3] < 0.0) != center_low;
            const double shift = 0.5 - (std::min(x[0], x[1]) / (x[0] + x[1]));
            return std::max(good ? shift : 0.0, x[5]);
        }
        // The jitter in float as the function forms it, so a sum that rounds across an integer
        // differently in double does not count as an error.
        inline double ao_step_share(double step, double steps, double slice, double noise, double min_share)
        {
            const float k = (static_cast<float>(step) * static_cast<float>(steps)) + static_cast<float>(slice);
            const float sum = static_cast<float>(noise) + (k * 0.6180339887f);
            const auto jitter = static_cast<double>(sum - std::floor(sum));
            const double t = (step + jitter) / steps;
            return (t * t) + min_share;
        }
        inline double ao_visibility(double sum, double slices, double radius)
        {
            const double faded = sum + (saturate((10.0 - radius) / 100.0) * 0.5);
            return std::max(std::pow(std::max(faded / slices, 0.0), 2.2), 0.03);
        }

        // The transmission and backdrop functions, as transmission.slang and backdrop.slang
        // evaluate them.
        inline DColor vec3_of(const std::array<double, SHARED_INPUTS> &x, size_t c)
        {
            return { x[c], x[c + 1], x[c + 2] };
        }
        inline DColor transmission_btdf(const std::array<double, SHARED_INPUTS> &x)
        {
            const DColor n = vec3_of(x, 11);
            const DColor v = vec3_of(x, 14);
            const DColor l = vec3_of(x, 17);
            const double alpha = alpha_of(x[5]) * std::clamp((2.0 * x[6]) - 2.0, 0.0, 1.0);
            const double a = std::max(alpha, 1e-9);
            const double n_dot_l = dot(n, l);
            const DColor mirrored = { l[0] - (2.0 * n[0] * n_dot_l), l[1] - (2.0 * n[1] * n_dot_l),
                                      l[2] - (2.0 * n[2] * n_dot_l) };
            const DColor sum = { mirrored[0] + v[0], mirrored[1] + v[1], mirrored[2] + v[2] };
            const double length2 = dot(sum, sum);
            const double inv = 1.0 / std::sqrt(length2);
            const DColor h = length2 > 1e-10 ? DColor{ sum[0] * inv, sum[1] * inv, sum[2] * inv } : n;
            const double lobe =
                ggx_distribution(std::min(std::abs(dot(n, h)), 1.0), a) *
                smith_visibility(std::min(std::abs(dot(n, mirrored)), 1.0), std::min(std::abs(dot(n, v)), 1.0), a);
            const double fresnel = x[10] * fresnel_schlick(std::max({ x[7], x[8], x[9] }), clamp01(dot(n, v)));
            const double weight = x[3] * (1.0 - fresnel) * (1.0 - x[4]);
            const double scale = alpha > 0.0 ? lobe * weight : 0.0;
            return { x[0] * scale, x[1] * scale, x[2] * scale };
        }
        inline DColor volume_attenuation(const std::array<double, SHARED_INPUTS> &x)
        {
            const double distance = x[3];
            const double exponent = distance > 0.0 ? std::min(x[4] / distance, 3.0e38) : 0.0;
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                out[c] = exponent > 0.0 ? (x[c] > 0.0 ? std::pow(x[c], exponent) : 0.0) : 1.0;
            }
            return out;
        }
        inline DColor refraction_direction(const DColor &n, const DColor &v, double ior)
        {
            if (!(ior > 0.0))
            {
                return {};
            }
            const double eta = 1.0 / ior;
            const double c = dot(n, v);
            const double k = 1.0 - (eta * eta * (1.0 - (c * c)));
            if (k < 0.0)
            {
                return {};
            }
            const double m = (eta * c) - std::sqrt(k);
            const DColor t = { (n[0] * m) - (v[0] * eta), (n[1] * m) - (v[1] * eta), (n[2] * m) - (v[2] * eta) };
            const double inv = 1.0 / std::sqrt(dot(t, t));
            return { t[0] * inv, t[1] * inv, t[2] * inv };
        }
        inline double world_thickness(
            double thickness, const DColor &cof0, const DColor &cof1, const DColor &cof2, double det, const DColor &d
        )
        {
            const DColor w = { (cof0[0] * d[0]) + (cof1[0] * d[1]) + (cof2[0] * d[2]),
                               (cof0[1] * d[0]) + (cof1[1] * d[1]) + (cof2[1] * d[2]),
                               (cof0[2] * d[0]) + (cof1[2] * d[1]) + (cof2[2] * d[2]) };
            const double length2 = dot(w, w);
            return length2 > 0.0 ? thickness * std::abs(det) / std::sqrt(length2) : 0.0;
        }
        // The halves of a word, as the harness passes a packed result.
        inline DColor word_halves(uint32_t word)
        {
            return { static_cast<double>(word & 0xffffU), static_cast<double>(word >> 16), 0.0 };
        }
        inline uint32_t word_of(const Input &in)
        {
            return static_cast<uint32_t>(in[0]) | (static_cast<uint32_t>(in[1]) << 16);
        }
        // EXT_texture_shared_exponent's encoding, with every rounding half up and exact.
        inline DColor rgb9e5_pack(const Input &in)
        {
            std::array<double, 3> c{};
            for (size_t k = 0; k < 3; ++k)
            {
                c[k] = in[k] > 0.0f ? std::min(static_cast<double>(in[k]), 65408.0) : 0.0;
            }
            const double largest = std::max({ c[0], c[1], c[2] });
            int e = 0;
            if (largest > 0.0)
            {
                int binary = 0;
                std::frexp(largest, &binary);
                e = std::max(binary - 1, -16) + 16;
            }
            if (std::floor((std::ldexp(largest, 24 - e)) + 0.5) >= 512.0)
            {
                ++e;
            }
            uint32_t word = static_cast<uint32_t>(e) << 27;
            for (size_t k = 0; k < 3; ++k)
            {
                word |= static_cast<uint32_t>(std::floor(std::ldexp(c[k], 24 - e) + 0.5)) << (9 * k);
            }
            return word_halves(word);
        }
        inline DColor rgb9e5_unpack(const Input &in)
        {
            const uint32_t word = word_of(in);
            const int e = static_cast<int>(word >> 27);
            DColor out{};
            for (size_t k = 0; k < 3; ++k)
            {
                out[k] = std::ldexp(static_cast<double>((word >> (9 * k)) & 511U), e - 24);
            }
            return out;
        }
        // The product rounds in float as the shared code's does; the rounding to a code is exact.
        inline DColor unorm10x3_pack(const Input &in)
        {
            uint32_t word = 0;
            for (size_t k = 0; k < 3; ++k)
            {
                const float c = in[k] > 0.0f ? std::min(in[k], 1.0f) : 0.0f;
                const float product = c * 1023.0f;
                word |= static_cast<uint32_t>(std::floor(static_cast<double>(product) + 0.5)) << (10 * k);
            }
            return word_halves(word);
        }
        inline DColor unorm10x3_unpack(const Input &in)
        {
            const uint32_t word = word_of(in);
            DColor out{};
            for (size_t k = 0; k < 3; ++k)
            {
                out[k] = static_cast<double>((word >> (10 * k)) & 1023U) / 1023.0;
            }
            return out;
        }
        inline double backdrop_lod(double roughness, double width_scale, double top)
        {
            const double footprint = 1.0 + (width_scale * (std::exp2(10.0 * roughness) - 1.0));
            return std::clamp(std::log2(footprint) - (std::log2(5.0 / 3.0) / 2.0), 0.0, top);
        }
        inline DColor spectrum_sampling(double span)
        {
            const double count = std::clamp(4.0 * std::ceil(span / 4.0), 8.0, 24.0);
            return { count, std::max(std::log2(span / count), 0.0), std::clamp((span - 0.25) / 0.25, 0.0, 1.0) };
        }
        inline DColor spectrum_color(double i, double count)
        {
            const double t = (4.0 * (i + 0.5) / count) - 2.0;
            const auto tent = [t](double center) { return std::max(1.0 - std::abs(t - center), 0.0); };
            return { tent(-1.0), tent(0.0), tent(1.0) };
        }
        // Lagrange's polynomial through the three offsets.
        inline double spectrum_offset(double red, double blue, double t)
        {
            return (red * t * (t - 1.0) / 2.0) + (blue * t * (t + 1.0) / 2.0);
        }
        inline double backdrop_position(double p, int level, double size)
        {
            return std::clamp((std::ldexp(p + 0.5, -level)) - 0.5, 0.0, size - 1.0);
        }
        inline DColor backdrop_bilinear(const std::array<double, SHARED_INPUTS> &x)
        {
            const double fx = x[12];
            const double fy = x[13];
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                const double top = x[c] + ((x[3 + c] - x[c]) * fx);
                const double bottom = x[6 + c] + ((x[9 + c] - x[6 + c]) * fx);
                out[c] = top + ((bottom - top) * fy);
            }
            return out;
        }
        inline DColor tent_combine(const std::array<double, SHARED_INPUTS> &x)
        {
            DColor out{};
            for (size_t c = 0; c < 3; ++c)
            {
                out[c] = (x[c] + (3.0 * x[3 + c]) + (3.0 * x[6 + c]) + x[9 + c]) / 8.0;
            }
            return out;
        }
        inline double depth_guard(const std::array<double, SHARED_INPUTS> &x)
        {
            if (x[1] == 0.0)
            {
                return 1.0;
            }
            const auto view_depth = [&x](double d) { return ((x[2] * d) + x[3]) / ((x[4] * d) + x[5]); };
            const double z_j = view_depth(x[0]);
            const double eps = (x[6] * z_j) + x[7];
            return std::clamp(1.0 + ((view_depth(x[1]) - z_j) / eps), 0.0, 1.0);
        }
    } // namespace reference

    inline DColor evaluate_reference(SharedFn fn, const Input &in)
    {
        std::array<double, SHARED_INPUTS> x{};
        for (size_t k = 0; k < x.size(); ++k)
        {
            x[k] = static_cast<double>(in[k]);
        }
        const DColor d = { x[0], x[1], x[2] };
        switch (fn)
        {
        case SharedFn::SrgbEncode:
            return { reference::srgb_encode(d[0]), 0.0, 0.0 };
        case SharedFn::SrgbDecode:
            return { reference::srgb_decode(d[0]), 0.0, 0.0 };
        case SharedFn::TonemapKhronosNeutral:
            return reference::khronos_neutral(d);
        case SharedFn::TonemapAgx:
            return reference::agx(d);
        case SharedFn::TonemapAces:
            return reference::aces(d);
        case SharedFn::TonemapNone:
            return { reference::clamp01(d[0]), reference::clamp01(d[1]), reference::clamp01(d[2]) };
        case SharedFn::Exp2:
            return { std::exp2(d[0]), 0.0, 0.0 };
        case SharedFn::Log2:
            return { std::log2(d[0]), 0.0, 0.0 };
        case SharedFn::Pow:
            return { std::pow(d[0], d[1]), 0.0, 0.0 };
        case SharedFn::F0FromIor:
            return { reference::f0_from_ior(x[0]), 0.0, 0.0 };
        case SharedFn::GgxDistribution:
            return { reference::ggx_distribution(x[0], x[1]), 0.0, 0.0 };
        case SharedFn::SmithVisibility:
            return { reference::smith_visibility(x[0], x[1], x[2]), 0.0, 0.0 };
        case SharedFn::FresnelSchlick:
            return { reference::fresnel_schlick(x[0], x[3]), reference::fresnel_schlick(x[1], x[3]),
                     reference::fresnel_schlick(x[2], x[3]) };
        case SharedFn::AlphaOf:
            return { reference::alpha_of(x[0]), 0.0, 0.0 };
        case SharedFn::BrdfDirect:
            return reference::brdf_of_lobe(x);
        case SharedFn::IblRadiance:
            return reference::ibl_of_metal_f0(x);
        case SharedFn::ShIrradiance:
            return reference::sh_irradiance(x);
        case SharedFn::RangeWindow:
            return { reference::range_window(x[0], x[1]), 0.0, 0.0 };
        case SharedFn::DecayFalloff:
            return { reference::decay_falloff(x[0], static_cast<int>(in[1])), 0.0, 0.0 };
        case SharedFn::AttenuationFalloff:
            return { reference::attenuation_falloff(x[0], x[1], x[2], x[3]), 0.0, 0.0 };
        case SharedFn::SpotCone:
            return { reference::spot_cone(x[0], x[1], x[2]), 0.0, 0.0 };
        case SharedFn::BrdfDirectSpecular:
            return reference::brdf_direct_specular(x);
        case SharedFn::IblRadianceSpecular:
            return reference::ibl_radiance_specular(x);
        case SharedFn::NormalMapped:
            return reference::normal_mapped(x);
        case SharedFn::OcclusionWeight:
            return { 1.0 + (x[1] * (x[0] - 1.0)), 0.0, 0.0 };
        case SharedFn::ResolvedOpacity:
            return { x[0] * x[1] * x[2], 0.0, 0.0 };
        case SharedFn::LightmapResult:
            return { x[0] * x[3], x[1] * x[4], x[2] * x[5] };
        case SharedFn::SplitIrradiance:
            return { x[3] + (x[6] * (x[0] - x[3])), x[4] + (x[6] * (x[1] - x[4])), x[5] + (x[6] * (x[2] - x[5])) };
        case SharedFn::ShadowRow:
            return { ((1.0 - x[4]) * x[0]) + x[1] + x[2] + (x[4] * x[3]), 0.0, 0.0 };
        case SharedFn::ShadowFilter:
            return { (((1.0 - x[4]) * x[0]) + x[1] + x[2] + (x[4] * x[3])) / 9.0, 0.0, 0.0 };
        case SharedFn::ShadowDepthBias:
            return { reference::shadow_depth_bias(x[0], x[1]), 0.0, 0.0 };
        case SharedFn::ShadowNormalOffset:
            return { 1.5 * x[0], 0.0, 0.0 };
        case SharedFn::GroundWeight:
            return { (0.2126 * x[0]) + (0.7152 * x[1]) + (0.0722 * x[2]), 0.0, 0.0 };
        case SharedFn::GroundShadow:
            return { reference::ground_shadow(x[0], x[1], x[2], x[3]), 0.0, 0.0 };
        case SharedFn::AoAcos:
            return { std::acos(std::clamp(x[0], -1.0, 1.0)), 0.0, 0.0 };
        case SharedFn::AoFalloff:
            return { reference::saturate((x[1] - x[0]) / (0.615 * x[1])), 0.0, 0.0 };
        case SharedFn::AoHorizon:
            return { std::max(x[0], x[1] + ((x[2] - x[1]) * x[3])), 0.0, 0.0 };
        case SharedFn::AoStepShare:
            return { reference::ao_step_share(x[0], x[1], x[2], x[3], x[4]), 0.0, 0.0 };
        case SharedFn::AoSlice:
            return { reference::ao_slice(x[0], x[1], x[2], x[3], x[4]), 0.0, 0.0 };
        case SharedFn::AoVisibility:
            return { reference::ao_visibility(x[0], x[1], x[2]), 0.0, 0.0 };
        case SharedFn::AoEdgeWeight:
            return { reference::saturate(1.25 - (std::abs(x[0]) / (0.011 * x[1]))), 0.0, 0.0 };
        case SharedFn::AoOctEncode:
            return reference::ao_oct_encode(x);
        case SharedFn::AoOctDecode:
            return reference::ao_oct_decode(x);
        case SharedFn::NormalUsable:
            return { x[0] > static_cast<double>(1e-36f) && x[0] < static_cast<double>(1e38f) ? 1.0 : 0.0, 0.0, 0.0 };
        case SharedFn::FxaaLuma:
            return { (0.299 * x[0]) + (0.587 * x[1]) + (0.114 * x[2]), 0.0, 0.0 };
        case SharedFn::FxaaRange:
            return { reference::fxaa_range(x), 0.0, 0.0 };
        case SharedFn::FxaaOrientation:
            return { reference::fxaa_orientation(x), 0.0, 0.0 };
        case SharedFn::FxaaSubpixel:
            return { reference::fxaa_subpixel(x), 0.0, 0.0 };
        case SharedFn::FxaaOffset:
            return { reference::fxaa_offset(x), 0.0, 0.0 };
        case SharedFn::Unorm8Code:
            return { std::floor((reference::clamp01(x[0]) * 255.0) + 0.5), 0.0, 0.0 };
        case SharedFn::DitherCode:
            return { std::min(std::floor((reference::clamp01(x[0]) * 255.0) + ((x[1] + 0.5) / 256.0)), 255.0), 0.0,
                     0.0 };
        case SharedFn::StudioTerms:
            return reference::studio_terms(x);
        case SharedFn::MatcapNormal:
            return reference::matcap_normal(x[0], x[1]);
        case SharedFn::MatcapUv:
            return { 0.5 + (0.5 * x[0]), 0.5 - (0.5 * x[1]), 0.0 };
        case SharedFn::UvCheckerColor:
            return reference::uv_checker_color(x);
        case SharedFn::NormalViewColor:
            return { reference::srgb_decode(reference::clamp01((0.5 * x[0]) + 0.5)),
                     reference::srgb_decode(reference::clamp01((0.5 * x[1]) + 0.5)),
                     reference::srgb_decode(reference::clamp01((0.5 * x[2]) + 0.5)) };
        case SharedFn::EdgeDistance:
            return { std::max(x[0], 0.0) / std::sqrt(std::max((x[1] * x[1]) + (x[2] * x[2]), 1e-30)), 0.0, 0.0 };
        case SharedFn::LineCoverage:
            return { reference::clamp01(x[1] + 0.5 - x[0]), 0.0, 0.0 };
        case SharedFn::ApplyIorToRoughness:
            return { x[0] * std::clamp((2.0 * x[1]) - 2.0, 0.0, 1.0), 0.0, 0.0 };
        case SharedFn::TransmissionBtdf:
            return reference::transmission_btdf(x);
        case SharedFn::VolumeAttenuation:
            return reference::volume_attenuation(x);
        case SharedFn::RefractionDirection:
            return reference::refraction_direction(reference::vec3_of(x, 0), reference::vec3_of(x, 3), x[6]);
        case SharedFn::WorldThickness:
            return { reference::world_thickness(
                         x[0], reference::vec3_of(x, 1), reference::vec3_of(x, 4), reference::vec3_of(x, 7), x[10],
                         reference::vec3_of(x, 11)
                     ),
                     0.0, 0.0 };
        case SharedFn::Rgb9e5Pack:
            return reference::rgb9e5_pack(in);
        case SharedFn::Rgb9e5Unpack:
            return reference::rgb9e5_unpack(in);
        case SharedFn::Unorm10x3Pack:
            return reference::unorm10x3_pack(in);
        case SharedFn::Unorm10x3Unpack:
            return reference::unorm10x3_unpack(in);
        case SharedFn::BackdropLod:
            return { reference::backdrop_lod(x[0], x[1], x[2]), 0.0, 0.0 };
        case SharedFn::DispersionSpread:
            return { std::max(x[0] - 1.0, 0.0) * x[1] / 40.0, 0.0, 0.0 };
        case SharedFn::SpectrumSampling:
            return reference::spectrum_sampling(x[0]);
        case SharedFn::SpectrumColor:
            return reference::spectrum_color(x[0], x[1]);
        case SharedFn::SpectrumOffset:
            return { reference::spectrum_offset(x[0], x[1], x[2]), 0.0, 0.0 };
        case SharedFn::BackdropPosition:
            return { reference::backdrop_position(x[0], static_cast<int>(in[1]), x[2]), 0.0, 0.0 };
        case SharedFn::BackdropBilinear:
            return reference::backdrop_bilinear(x);
        case SharedFn::TentCombine:
            return reference::tent_combine(x);
        case SharedFn::DepthGuard:
            return { reference::depth_guard(x), 0.0, 0.0 };
        case SharedFn::DielectricRemainder:
            return { reference::dielectric_remainder({ x[1], x[2], x[3] }, x[4], x[0], x[5], x[6], x[7]), 0.0, 0.0 };
        case SharedFn::CoatWeight:
            return { reference::coat_weight(x[0], x[1], x[2]), 0.0, 0.0 };
        case SharedFn::CoatDirect:
            return { reference::coat_direct(x[0], x[1], x[2], x[3]), 0.0, 0.0 };
        case SharedFn::CoatTransmittance:
            return reference::coat_transmittance({ x[0], x[1], x[2] }, x[3], x[4]);
        case SharedFn::ArcTangent2:
            return { std::atan2(x[0], x[1]), 0.0, 0.0 };
        case SharedFn::EquirectUv:
            return { 0.5 + (std::atan2(x[2], x[0]) / (2.0 * std::numbers::pi)),
                     std::atan2(std::hypot(x[0], x[2]), x[1]) / std::numbers::pi, 0.0 };
        case SharedFn::SpecularLobe:
            return { reference::specular_lobe(x[0], x[1], x[2], x[3]), 0.0, 0.0 };
        case SharedFn::SheenDirect:
            return { reference::sheen_direct(x[0], x[1], x[2], x[3]), 0.0, 0.0 };
        case SharedFn::SheenAlbedo:
            return { reference::sheen_albedo(x[0], x[1]), 0.0, 0.0 };
        case SharedFn::SheenTransmittance:
            return { reference::sheen_transmittance({ x[0], x[1], x[2] }, x[3]), 0.0, 0.0 };
        case SharedFn::SineOfHalfTurns:
            return { std::sin(std::numbers::pi * x[0]), 0.0, 0.0 };
        case SharedFn::CosineOfTurns:
            return { std::cos(2.0 * std::numbers::pi * x[0]), 0.0, 0.0 };
        case SharedFn::FilmF0:
            return reference::film_f0(x[0], x[1], x[2], x[3], x[4], { x[5], x[6], x[7] });
        case SharedFn::FilmDielectricF0:
            return reference::film_dielectric_f0(x[0], x[1], x[2], x[3], x[4], { x[5], x[6], x[7] }, x[8]);
        case SharedFn::StretchOf:
        {
            const reference::Stretch s = reference::stretch_of(x[0], x[1], x[2]);
            return { s.along, s.across, reference::stretched_roughness(s) };
        }
        case SharedFn::StretchTangent:
            return reference::stretch_tangent(
                reference::unit({ x[0], x[1], x[2] }), { x[3], x[4], x[5] }, { x[6], x[7], x[8] }, x[9], x[10], x[11]
            );
        case SharedFn::StretchedLobe:
            return { reference::stretched_lobe(
                         reference::stretch_of(x[0], x[1], x[2]), { 0.0, 0.0, 1.0 },
                         reference::unit({ x[3], x[4], x[5] }), reference::unit({ x[6], x[7], x[8] })
                     ),
                     0.0, 0.0 };
        case SharedFn::ArcMean:
            return reference::arc_mean(reference::stretch_of(x[0], x[1], x[2]), reference::unit({ x[3], x[4], x[5] }));
        case SharedFn::RoughDiffuseColor:
        {
            const DColor v = reference::unit({ x[4], x[5], x[6] });
            const DColor l = reference::unit({ x[7], x[8], x[9] });
            return reference::rough_color(
                { x[0], x[1], x[2] }, x[3], reference::clamp01(l[2]), std::clamp(v[2], 1e-4, 1.0), reference::dot(l, v)
            );
        }
        case SharedFn::RoughDiffuseEven:
            return reference::rough_even({ x[0], x[1], x[2] }, x[3], x[4]);
        case SharedFn::RoughShIrradiance:
            return reference::rough_sh_irradiance(
                x, reference::unit({ x[27], x[28], x[29] }), reference::unit({ x[30], x[31], x[32] })
            );
        case SharedFn::RoughDiffuseRadiance:
            return reference::rough_radiance(
                { x[0], x[1], x[2] }, x[3], x[4], { x[5], x[6], x[7] }, { x[8], x[9], x[10] }
            );
        case SharedFn::EquirectLevel:
            return { x[3] - (1.5 * std::log2(std::hypot(x[0], x[1], x[2]))), 0.0, 0.0 };
        case SharedFn::EncodeUnorm8Dithered:
            return {
                std::min(
                    std::floor((reference::srgb_encode(reference::clamp01(x[0])) * 255.0) + ((x[1] + 0.5) / 256.0)),
                    255.0
                ),
                0.0, 0.0
            };
        }
        return {};
    }

    inline bool within(double abs_bound, double rel_bound, float got, double want)
    {
        if (std::isnan(want))
        {
            return std::isnan(got);
        }
        const auto rounded = static_cast<float>(want);
        if (std::isinf(rounded) || std::isinf(got))
        {
            return got == rounded;
        }
        return std::abs(static_cast<double>(got) - want) <= abs_bound + (rel_bound * std::abs(want));
    }

    inline bool within(const Case &c, float got, double want)
    {
        return within(c.abs_bound, c.rel_bound, got, want);
    }

    // A failure message: the first `inputs` channels of `in`, then the result channel compared.
    inline std::string describe(const Input &in, int inputs, size_t channel, float got, double want)
    {
        std::string text = "input (";
        std::array<char, 64> number{};
        for (size_t k = 0; k < static_cast<size_t>(inputs); ++k)
        {
            std::snprintf(number.data(), number.size(), k == 0 ? "%.9g" : ", %.9g", static_cast<double>(in[k]));
            text += number.data();
        }
        std::snprintf(
            number.data(), number.size(), ") channel %zu: got %.9g, want %.12g", channel, static_cast<double>(got), want
        );
        return text + number.data();
    }
} // namespace shared_math_cases
