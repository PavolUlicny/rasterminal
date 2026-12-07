#pragma once

// The shared-math test cases (PLAN 5.12), in one place for both halves of the test: the CPU half
// (test_shared_math.cpp) and the GPU half (test_gpu_shared_math.cpp, through
// src/render/shaders/shared_math_check.slang) evaluate every function on the same inputs and
// compare it with the same double reference, each within its own bounds. Include it in a source
// compiled without fast math (CMakeLists.txt).

#include "src/render/cpu/kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace shared_math_cases
{
    using render::cpu::SharedFn;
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
        // Channels read and written; the tone mappers read and write three, pow reads x from
        // channel 0 and y from channel 1, the rest use channel 0.
        int inputs = 1;
        int outputs = 1;
        // Every input channel but pow's exponent, then pow's exponent.
        Domain domain;
        Domain exponent;
        // A result passes when |got - want| <= abs_bound + rel_bound |want|. A NaN reference needs
        // a NaN result, and a reference beyond the float range needs the infinity it rounds to.
        double abs_bound = 0.0;
        double rel_bound = 0.0;
        // Inputs every run includes ahead of the random ones.
        std::span<const Color> edges;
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
    constexpr std::array<Color, 11> SRGB_ENCODE_EDGES = { {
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
    constexpr std::array<Color, 9> SRGB_DECODE_EDGES = { {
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
    constexpr std::array<Color, 14> TONEMAP_EDGES = { {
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
    constexpr std::array<Color, 19> EXP2_EDGES = { {
        { 0.0f, 0.0f, 0.0f },    { -0.0f, 0.0f, 0.0f },      { 1.0f, 0.0f, 0.0f },    { -1.0f, 0.0f, 0.0f },
        { 0.5f, 0.0f, 0.0f },    { -0.5f, 0.0f, 0.0f },      { -126.0f, 0.0f, 0.0f }, { -127.0f, 0.0f, 0.0f },
        { -149.0f, 0.0f, 0.0f }, { -149.5f, 0.0f, 0.0f },    { -150.5f, 0.0f, 0.0f }, { -200.0f, 0.0f, 0.0f },
        { 127.0f, 0.0f, 0.0f },  { 127.99999f, 0.0f, 0.0f }, { 128.0f, 0.0f, 0.0f },  { 200.0f, 0.0f, 0.0f },
        { INF, 0.0f, 0.0f },     { -INF, 0.0f, 0.0f },       { NAN_F, 0.0f, 0.0f },
    } };
    // Zeros, subnormals, the reduction's sqrt(1/2) boundary, values near 1, the ends of the float
    // range, and inputs outside the domain.
    constexpr std::array<Color, 16> LOG2_EDGES = { {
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
    constexpr std::array<Color, 9> POW_EDGES = { {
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

    // CPU bounds: exp2's and log2's are the polynomials' (shared_math_body.h). pow's follows from
    // them for |y log2 x| up to 20, as over its domain here: 2^(y log2 x (1 + e)) is off by a
    // factor of about 1 + ln(2) |y log2 x| e. The others are absolute, as their results lie in
    // [0, 1]: the largest error seen on x86-64, rounded up. AgX's is the largest, because the
    // terms of its contrast polynomial reach about 40 near 1 and cancel to a result below 1.
    // GPU bounds: the largest errors lavapipe, RADV and NVIDIA showed, rounded up by about half,
    // except log2's, which is Vulkan's stated precision (2^-21 absolute in [0.5, 2], 3 ulp
    // elsewhere).
    inline const std::array<Case, 9> &cases()
    {
        static const std::array<Case, 9> all = { {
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
            { SharedFn::Pow, "pow", 2, 1, { 1e-4, 1e2, true }, { -1.5, 1.5, false }, 0.0, 2e-6, POW_EDGES, 0.0, 3e-6 },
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
    inline std::vector<Color> inputs(const Case &c)
    {
        std::vector<Color> all(c.edges.begin(), c.edges.end());
        Rng rng;
        for (size_t i = 0; i < RANDOM_INPUTS; ++i)
        {
            Color v{};
            for (int ch = 0; ch < c.inputs; ++ch)
            {
                const bool is_exponent = c.fn == SharedFn::Pow && ch == 1;
                v[static_cast<size_t>(ch)] = sample(is_exponent ? c.exponent : c.domain, rng);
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
    } // namespace reference

    inline DColor evaluate_reference(SharedFn fn, const Color &in)
    {
        const DColor d = { static_cast<double>(in[0]), static_cast<double>(in[1]), static_cast<double>(in[2]) };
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
} // namespace shared_math_cases
