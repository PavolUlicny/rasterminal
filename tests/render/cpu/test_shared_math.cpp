#include "tests/test.h"

#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "tests/render/cpu/shared_math_cases.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

// The references and comparisons need IEEE arithmetic (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace
{
    using render::cpu::Kernels;
    using render::cpu::SharedArrays;
    using render::cpu::SharedFn;
    using shared_math_cases::Color;

    struct Outputs
    {
        std::array<std::vector<float>, 3> channels;
    };

    std::vector<const Kernels *> runnable_levels()
    {
        std::vector<const Kernels *> levels;
        for (const Kernels *k : render::cpu::compiled_kernels())
        {
            if (render::cpu::level_runs(k->level))
            {
                levels.push_back(k);
            }
        }
        return levels;
    }

    // Evaluates fn on every input through one of the table's entry points.
    Outputs evaluate(void (*entry)(SharedFn, const SharedArrays &) noexcept, SharedFn fn, const std::vector<Color> &in)
    {
        std::array<std::vector<float>, 3> planar;
        Outputs out;
        SharedArrays arrays;
        arrays.count = in.size();
        for (size_t c = 0; c < 3; ++c)
        {
            planar[c].resize(in.size());
            out.channels[c].assign(in.size(), 0.0f);
            for (size_t i = 0; i < in.size(); ++i)
            {
                planar[c][i] = in[i][c];
            }
            arrays.in[c] = planar[c].data();
            arrays.out[c] = out.channels[c].data();
        }
        entry(fn, arrays);
        return out;
    }

    std::string describe(const Color &in, size_t channel, float got, double want)
    {
        std::array<char, 200> text{};
        std::snprintf(
            text.data(), text.size(), "input (%.9g, %.9g, %.9g) channel %zu: got %.9g, want %.12g",
            static_cast<double>(in[0]), static_cast<double>(in[1]), static_cast<double>(in[2]), channel,
            static_cast<double>(got), want
        );
        return text.data();
    }

    bool same_bits(float a, float b)
    {
        return (std::isnan(a) && std::isnan(b)) || std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
    }

    float encode(const Kernels &k, bool wide, float x)
    {
        float out = 0.0f;
        SharedArrays arrays;
        arrays.in[0] = &x;
        arrays.out[0] = &out;
        arrays.count = 1;
        (wide ? k.shared_wide : k.shared_scalar)(SharedFn::SrgbEncode, arrays);
        return out;
    }

    float decode(const Kernels &k, bool wide, float x)
    {
        float out = 0.0f;
        SharedArrays arrays;
        arrays.in[0] = &x;
        arrays.out[0] = &out;
        arrays.count = 1;
        (wide ? k.shared_wide : k.shared_scalar)(SharedFn::SrgbDecode, arrays);
        return out;
    }

    Color tonemap(const Kernels &k, SharedFn fn, const Color &c)
    {
        const std::vector<Color> in = { c };
        const Outputs out = evaluate(k.shared_scalar, fn, in);
        return { out.channels[0][0], out.channels[1][0], out.channels[2][0] };
    }
} // namespace

TEST(shared_math, every_function_is_within_its_bound_of_the_double_reference)
{
    for (const Kernels *k : runnable_levels())
    {
        for (const shared_math_cases::Case &c : shared_math_cases::cases())
        {
            const std::vector<Color> in = shared_math_cases::inputs(c);
            for (const bool wide : { false, true })
            {
                const Outputs out = evaluate(wide ? k->shared_wide : k->shared_scalar, c.fn, in);
                for (size_t i = 0; i < in.size(); ++i)
                {
                    const shared_math_cases::DColor want = shared_math_cases::evaluate_reference(c.fn, in[i]);
                    for (size_t ch = 0; ch < static_cast<size_t>(c.outputs); ++ch)
                    {
                        const float got = out.channels[ch][i];
                        if (!shared_math_cases::within(c, got, want[ch]))
                        {
                            ASSERT_FAIL(
                                std::string(render::cpu::level_name(k->level)) + (wide ? " wide " : " scalar ") +
                                std::string(c.name) + ": " + describe(in[i], ch, got, want[ch])
                            );
                        }
                    }
                }
            }
        }
    }
}

TEST(shared_math, wide_lanes_equal_the_scalar_evaluation_bit_for_bit)
{
    // The bounds above allow error; this allows none within a level (shared_math.h). The odd
    // count leaves a partial group, which the wide entry evaluates through a masked store.
    for (const Kernels *k : runnable_levels())
    {
        for (const shared_math_cases::Case &c : shared_math_cases::cases())
        {
            std::vector<Color> in = shared_math_cases::inputs(c);
            in.pop_back();
            const Outputs scalar = evaluate(k->shared_scalar, c.fn, in);
            const Outputs wide = evaluate(k->shared_wide, c.fn, in);
            for (size_t ch = 0; ch < static_cast<size_t>(c.outputs); ++ch)
            {
                for (size_t i = 0; i < in.size(); ++i)
                {
                    const float s = scalar.channels[ch][i];
                    const float w = wide.channels[ch][i];
                    if (!same_bits(s, w))
                    {
                        ASSERT_FAIL(
                            std::string(render::cpu::level_name(k->level)) + " " + std::string(c.name) + ": " +
                            describe(in[i], ch, w, static_cast<double>(s)) + " (scalar)"
                        );
                    }
                }
            }
        }
    }
}

TEST(shared_math, srgb_encode_of_decode_round_trips_every_8_bit_value)
{
    for (const Kernels *k : runnable_levels())
    {
        for (const bool wide : { false, true })
        {
            for (int v = 0; v < 256; ++v)
            {
                const float encoded = static_cast<float>(v) / 255.0f;
                const float back = encode(*k, wide, decode(*k, wide, encoded));
                ASSERT_EQ(static_cast<int>(std::lround(back * 255.0f)), v);
            }
        }
    }
}

TEST(shared_math, tone_mappers_map_black_to_black)
{
    for (const Kernels *k : runnable_levels())
    {
        for (const SharedFn fn :
             { SharedFn::TonemapKhronosNeutral, SharedFn::TonemapAgx, SharedFn::TonemapAces, SharedFn::TonemapNone })
        {
            const Color out = tonemap(*k, fn, { 0.0f, 0.0f, 0.0f });
            for (const float ch : out)
            {
                ASSERT_EQ(ch, 0.0f);
            }
        }
    }
}

TEST(shared_math, khronos_neutral_below_its_knee_only_subtracts_the_offset)
{
    // Below the compression start (peak 0.76) PBR Neutral is the identity after the Fresnel
    // offset, which is the constant 0.04 once the smallest channel reaches 0.08.
    const std::array<Color, 4> colors = { {
        { 0.08f, 0.08f, 0.08f },
        { 0.1f, 0.5f, 0.79f },
        { 0.3f, 0.2f, 0.12f },
        { 0.5f, 0.5f, 0.5f },
    } };
    for (const Kernels *k : runnable_levels())
    {
        for (const Color &c : colors)
        {
            const Color out = tonemap(*k, SharedFn::TonemapKhronosNeutral, c);
            for (size_t ch = 0; ch < 3; ++ch)
            {
                ASSERT_EQ(std::bit_cast<uint32_t>(out[ch]), std::bit_cast<uint32_t>(c[ch] - 0.04f));
            }
        }
    }
}
