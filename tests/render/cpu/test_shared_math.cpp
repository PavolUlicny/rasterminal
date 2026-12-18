#include "tests/test.h"

#include "src/math/linalg.h"
#include "src/prep/environment.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/spherical_harmonics.h"
#include "src/prep/texture_mips.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "tests/render/cpu/shared_math_cases.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <numbers>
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
    using shared_math_cases::Input;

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
    Outputs evaluate(void (*entry)(SharedFn, const SharedArrays &) noexcept, SharedFn fn, const std::vector<Input> &in)
    {
        std::array<std::vector<float>, render::cpu::SHARED_INPUTS> planar;
        Outputs out;
        SharedArrays arrays;
        arrays.count = in.size();
        for (size_t c = 0; c < planar.size(); ++c)
        {
            planar[c].resize(in.size());
            for (size_t i = 0; i < in.size(); ++i)
            {
                planar[c][i] = in[i][c];
            }
            arrays.in[c] = planar[c].data();
        }
        for (size_t c = 0; c < out.channels.size(); ++c)
        {
            out.channels[c].assign(in.size(), 0.0f);
            arrays.out[c] = out.channels[c].data();
        }
        entry(fn, arrays);
        return out;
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
        const std::vector<Input> in = { Input{ c[0], c[1], c[2] } };
        const Outputs out = evaluate(k.shared_scalar, fn, in);
        return { out.channels[0][0], out.channels[1][0], out.channels[2][0] };
    }

    // Channel 0 of fn on every input, scalar or wide.
    std::vector<float> first_channel(const Kernels &k, bool wide, SharedFn fn, const std::vector<Input> &in)
    {
        return evaluate(wide ? k.shared_wide : k.shared_scalar, fn, in).channels[0];
    }
} // namespace

TEST(shared_math, every_function_is_within_its_bound_of_the_double_reference)
{
    for (const Kernels *k : runnable_levels())
    {
        for (const shared_math_cases::Case &c : shared_math_cases::cases())
        {
            const std::vector<Input> in = shared_math_cases::inputs(c);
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
                                std::string(c.name) + ": " +
                                shared_math_cases::describe(in[i], c.inputs, ch, got, want[ch])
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
            std::vector<Input> in = shared_math_cases::inputs(c);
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
                            shared_math_cases::describe(in[i], c.inputs, ch, w, static_cast<double>(s)) + " (scalar)"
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

TEST(shared_math, ibl_radiance_of_a_white_surface_in_a_uniform_environment_is_one)
{
    // The furnace test the energy compensation exists for (Fdez-Aguera 2019, figure 3): under
    // uniform radiance 1, so irradiance pi, a white metal and a white dielectric reflect all of
    // it at every roughness and view angle of prep's BRDF table.
    const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(nullptr);
    constexpr float pi = std::numbers::pi_v<float>;
    std::vector<Input> in;
    for (size_t t = 0; t < size_t{ prep::BRDF_TABLE_SIZE } * prep::BRDF_TABLE_SIZE; ++t)
    {
        std::array<uint16_t, 4> texel{};
        std::memcpy(texel.data(), table->texels.data() + (t * 8), sizeof(texel));
        const float scale = prep::half_to_float(texel[0]);
        const float bias = prep::half_to_float(texel[1]);
        const auto size = static_cast<float>(prep::BRDF_TABLE_SIZE);
        const size_t column = t % prep::BRDF_TABLE_SIZE;
        const size_t row = t / prep::BRDF_TABLE_SIZE;
        const float n_dot_v = (static_cast<float>(column) + 0.5f) / size;
        const float roughness = (static_cast<float>(row) + 0.5f) / size;
        for (const float metallic : { 0.0f, 1.0f })
        {
            in.push_back({ 1.0f, 1.0f, 1.0f, metallic, roughness, 1.5f, n_dot_v, scale, bias, 1.0f, 1.0f, 1.0f, pi, pi,
                           pi });
        }
    }
    for (const Kernels *k : runnable_levels())
    {
        for (const bool wide : { false, true })
        {
            const Outputs out = evaluate(wide ? k->shared_wide : k->shared_scalar, SharedFn::IblRadiance, in);
            for (const std::vector<float> &channel : out.channels)
            {
                for (size_t i = 0; i < in.size(); ++i)
                {
                    if (!(std::abs(channel[i] - 1.0f) <= 0.02f))
                    {
                        ASSERT_FAIL(
                            std::string(render::cpu::level_name(k->level)) + ": " +
                            shared_math_cases::describe(in[i], 15, 0, channel[i], 1.0)
                        );
                    }
                }
            }
        }
    }
}

TEST(shared_math, sh_irradiance_equals_prep_irradiance_at)
{
    // Environments as prep sees them: a constant plus three directional lights, each projected
    // with prep's own basis, at magnitudes from 0.01 to 10^4. The constant keeps the irradiance
    // above the ringing of the lights' order-2 projections, so a relative bound applies.
    shared_math_cases::Rng rng;
    const auto unit_vector = [&rng]
    {
        const auto z = static_cast<float>((2.0 * rng.unit()) - 1.0);
        const auto phi = static_cast<float>(2.0 * std::numbers::pi * rng.unit());
        const float r = std::sqrt(std::max(0.0f, 1.0f - (z * z)));
        return vec3{ r * std::cos(phi), r * std::sin(phi), z };
    };
    std::vector<prep::Sh9> environments;
    std::vector<vec3> normals;
    std::vector<Input> in;
    for (size_t e = 0; e < 1000; ++e)
    {
        const auto magnitude = static_cast<float>(std::exp2((rng.unit() * 20.0) - 6.6));
        const auto ambient = static_cast<float>(0.1 + (0.9 * rng.unit())) * magnitude;
        prep::Sh9 sh{};
        sh[0] = vec3{ ambient, ambient, ambient } / 0.282095f;
        for (int light = 0; light < 3; ++light)
        {
            const vec3 color =
                vec3{ static_cast<float>(rng.unit()), static_cast<float>(rng.unit()), static_cast<float>(rng.unit()) } *
                magnitude;
            const prep::Sh9 lit = prep::directional_sh(unit_vector(), color);
            for (size_t k = 0; k < sh.size(); ++k)
            {
                sh[k] += lit[k];
            }
        }
        const vec3 n = unit_vector();
        Input v{};
        for (size_t k = 0; k < sh.size(); ++k)
        {
            v[(k * 3) + 0] = sh[k].x;
            v[(k * 3) + 1] = sh[k].y;
            v[(k * 3) + 2] = sh[k].z;
        }
        v[27] = n.x;
        v[28] = n.y;
        v[29] = n.z;
        environments.push_back(sh);
        normals.push_back(n);
        in.push_back(v);
    }
    for (const Kernels *k : runnable_levels())
    {
        for (const bool wide : { false, true })
        {
            const Outputs out = evaluate(wide ? k->shared_wide : k->shared_scalar, SharedFn::ShIrradiance, in);
            for (size_t i = 0; i < in.size(); ++i)
            {
                const vec3 want = prep::irradiance_at(environments[i], normals[i]);
                const std::array<float, 3> wants = { want.x, want.y, want.z };
                for (size_t ch = 0; ch < 3; ++ch)
                {
                    const float got = out.channels[ch][i];
                    ASSERT_TRUE(wants[ch] > 0.0f);
                    if (!(std::abs(got - wants[ch]) <= 1e-5f * wants[ch]))
                    {
                        ASSERT_FAIL(
                            std::string(render::cpu::level_name(k->level)) + ": " +
                            shared_math_cases::describe(in[i], 30, ch, got, static_cast<double>(wants[ch]))
                        );
                    }
                }
            }
        }
    }
}

TEST(shared_math, range_window_and_spot_cone_meet_their_edges_exactly)
{
    // Callers rely on these: a light is at full strength at its position and contributes nothing
    // at and past its range; a spot is dark outside its outer cone and full inside its inner one.
    const std::vector<Input> windows = {
        { 0.0f, 10.0f }, { 10.0f, 10.0f }, { 11.0f, 10.0f }, { 1e6f, 10.0f }, { 5.0f, 0.0f }, { 1e6f, 0.0f },
    };
    const std::vector<float> window_wants = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f };
    // Outside, at the outer edge, at and inside the inner edge; equal cones as a step.
    const std::vector<Input> cones = {
        { 0.5f, 0.7f, 0.9f },  { 0.7f, 0.7f, 0.9f }, { 0.9f, 0.7f, 0.9f },  { 1.0f, 0.7f, 0.9f },
        { 0.69f, 0.7f, 0.7f }, { 0.7f, 0.7f, 0.7f }, { 0.71f, 0.7f, 0.7f },
    };
    const std::vector<float> cone_wants = { 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f };
    std::vector<Input> sweep;
    for (int i = 0; i <= 1000; ++i)
    {
        sweep.push_back({ 0.65f + (0.3f * static_cast<float>(i) / 1000.0f), 0.7f, 0.9f });
    }
    for (const Kernels *k : runnable_levels())
    {
        for (const bool wide : { false, true })
        {
            ASSERT_TRUE(first_channel(*k, wide, SharedFn::RangeWindow, windows) == window_wants);
            ASSERT_TRUE(first_channel(*k, wide, SharedFn::SpotCone, cones) == cone_wants);
            const std::vector<float> ramp = first_channel(*k, wide, SharedFn::SpotCone, sweep);
            for (size_t i = 1; i < ramp.size(); ++i)
            {
                ASSERT_TRUE(ramp[i] >= ramp[i - 1]);
            }
        }
    }
}

TEST(shared_math, specular_glossiness_with_a_gray_f0_equals_metallic_roughness_at_metallic_0)
{
    // Material evaluation maps specular-glossiness onto the dielectric half of the
    // metallic-roughness model. With F0 = f0_from_ior(ior) on every channel and the diffuse color
    // chosen so that c_diff = diffuse (1 - F0) is the base color, nothing else differs, bit for
    // bit. ior 1 and 3 give F0 0 and 0.25, which f0_from_ior computes exactly.
    const auto &all = shared_math_cases::cases();
    const auto case_of = [&all](SharedFn fn) { return *std::ranges::find(all, fn, &shared_math_cases::Case::fn); };
    const std::vector<Input> direct_in = shared_math_cases::inputs(case_of(SharedFn::BrdfDirect));
    const std::vector<Input> ibl_in = shared_math_cases::inputs(case_of(SharedFn::IblRadiance));
    std::vector<Input> direct;
    std::vector<Input> direct_specular;
    std::vector<Input> ibl;
    std::vector<Input> ibl_specular;
    for (size_t i = 0; i < direct_in.size(); ++i)
    {
        const bool ior_3 = i % 2 == 0;
        const float ior = ior_3 ? 3.0f : 1.0f;
        const float f0 = ior_3 ? 0.25f : 0.0f;
        const Input &d = direct_in[i];
        direct.push_back({ d[0] * (1.0f - f0), d[1] * (1.0f - f0), d[2] * (1.0f - f0), 0.0f, d[4], ior, d[6], d[7],
                           d[8], d[9] });
        direct_specular.push_back({ d[0], d[1], d[2], f0, f0, f0, d[4], d[6], d[7], d[8], d[9] });
    }
    for (size_t i = 0; i < ibl_in.size(); ++i)
    {
        const bool ior_3 = i % 2 == 0;
        const float ior = ior_3 ? 3.0f : 1.0f;
        const float f0 = ior_3 ? 0.25f : 0.0f;
        const Input &d = ibl_in[i];
        ibl.push_back({ d[0] * (1.0f - f0), d[1] * (1.0f - f0), d[2] * (1.0f - f0), 0.0f, d[4], ior, d[6], d[7], d[8],
                        d[9], d[10], d[11], d[12], d[13], d[14] });
        ibl_specular.push_back({ d[0], d[1], d[2], f0, f0, f0, d[4], d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13],
                                 d[14] });
    }
    for (const Kernels *k : runnable_levels())
    {
        for (const bool wide : { false, true })
        {
            const auto entry = wide ? k->shared_wide : k->shared_scalar;
            const std::array<std::array<Outputs, 2>, 2> pairs = { {
                { evaluate(entry, SharedFn::BrdfDirect, direct),
                  evaluate(entry, SharedFn::BrdfDirectSpecular, direct_specular) },
                { evaluate(entry, SharedFn::IblRadiance, ibl),
                  evaluate(entry, SharedFn::IblRadianceSpecular, ibl_specular) },
            } };
            for (const std::array<Outputs, 2> &pair : pairs)
            {
                for (size_t ch = 0; ch < 3; ++ch)
                {
                    const std::vector<float> &want = pair[0].channels[ch];
                    const std::vector<float> &got = pair[1].channels[ch];
                    for (size_t i = 0; i < want.size(); ++i)
                    {
                        if (!same_bits(got[i], want[i]))
                        {
                            ASSERT_FAIL(
                                std::string(render::cpu::level_name(k->level)) + (wide ? " wide" : " scalar") +
                                " element " + std::to_string(i) + " channel " + std::to_string(ch) + ": got " +
                                std::to_string(got[i]) + ", want " + std::to_string(want[i])
                            );
                        }
                    }
                }
            }
        }
    }
}
