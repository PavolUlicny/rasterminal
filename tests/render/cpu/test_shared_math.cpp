#include "tests/test.h"

#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/prep/environment.h"
#include "src/prep/panorama.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/spherical_harmonics.h"
#include "src/prep/texture_mips.h"
#include "src/render/backdrop.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "tests/render/cpu/probes.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/prep/spherical_harmonics_helpers.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace
{
    using render::cpu::Kernels;
    using render::cpu::checks::SharedArrays;
    using render::cpu::checks::SharedFn;
    using shared_math_cases::Color;
    using shared_math_cases::Input;

    struct Outputs
    {
        std::array<std::vector<float>, 3> channels;
    };

    auto entry_of(const Kernels &k, bool wide)
    {
        const render::cpu::checks::Probes &probes = render::cpu::checks::probes_at(k);
        return wide ? probes.shared_wide : probes.shared_scalar;
    }

    // Evaluates fn on every input through one of the probe table's entry points.
    Outputs evaluate(void (*entry)(SharedFn, const SharedArrays &) noexcept, SharedFn fn, const std::vector<Input> &in)
    {
        std::array<std::vector<float>, render::cpu::checks::SHARED_INPUTS> planar;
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
        entry_of(k, wide)(SharedFn::SrgbEncode, arrays);
        return out;
    }

    float decode(const Kernels &k, bool wide, float x)
    {
        float out = 0.0f;
        SharedArrays arrays;
        arrays.in[0] = &x;
        arrays.out[0] = &out;
        arrays.count = 1;
        entry_of(k, wide)(SharedFn::SrgbDecode, arrays);
        return out;
    }

    Color tonemap(const Kernels &k, SharedFn fn, const Color &c)
    {
        const std::vector<Input> in = { Input{ c[0], c[1], c[2] } };
        const Outputs out = evaluate(entry_of(k, false), fn, in);
        return { out.channels[0][0], out.channels[1][0], out.channels[2][0] };
    }

    // Channel 0 of fn on every input, scalar or wide.
    std::vector<float> first_channel(const Kernels &k, bool wide, SharedFn fn, const std::vector<Input> &in)
    {
        return evaluate(entry_of(k, wide), fn, in).channels[0];
    }

    // Channels 0 to 2 of fn on every input, scalar or wide.
    std::vector<Color> colors(const Kernels &k, bool wide, SharedFn fn, const std::vector<Input> &in)
    {
        const Outputs out = evaluate(entry_of(k, wide), fn, in);
        std::vector<Color> all(in.size());
        for (size_t i = 0; i < in.size(); ++i)
        {
            all[i] = { out.channels[0][i], out.channels[1][i], out.channels[2][i] };
        }
        return all;
    }

    std::string where(const Kernels &k, bool wide, const std::string &what)
    {
        return std::string(render::cpu::level_name(k)) + (wide ? " wide: " : " scalar: ") + what;
    }

    // Packed words cross the harness as their low and high 16 bits.
    Input word_input(uint32_t word)
    {
        return Input{ static_cast<float>(word & 0xffffu), static_cast<float>(word >> 16) };
    }

    std::vector<uint32_t> packed(const Kernels &k, bool wide, SharedFn fn, const std::vector<Input> &in)
    {
        const Outputs out = evaluate(entry_of(k, wide), fn, in);
        std::vector<uint32_t> words(in.size());
        for (size_t i = 0; i < in.size(); ++i)
        {
            words[i] = static_cast<uint32_t>(out.channels[0][i]) | (static_cast<uint32_t>(out.channels[1][i]) << 16);
        }
        return words;
    }

    std::vector<Color> unpacked(const Kernels &k, bool wide, SharedFn fn, const std::vector<uint32_t> &words)
    {
        std::vector<Input> in;
        in.reserve(words.size());
        for (const uint32_t w : words)
        {
            in.push_back(word_input(w));
        }
        return colors(k, wide, fn, in);
    }
} // namespace

TEST(shared_math, every_function_is_within_its_bound_of_the_double_reference)
{
    for (const shared_math_cases::Case &c : shared_math_cases::cases())
    {
        const std::vector<Input> in = shared_math_cases::inputs(c);
        std::vector<shared_math_cases::DColor> want;
        want.reserve(in.size());
        for (const Input &v : in)
        {
            want.push_back(shared_math_cases::evaluate_reference(c.fn, v));
        }
        for (const Kernels *k : render::cpu::available_kernels())
        {
            for (const bool wide : { false, true })
            {
                const Outputs out = evaluate(entry_of(*k, wide), c.fn, in);
                for (size_t i = 0; i < in.size(); ++i)
                {
                    for (size_t ch = 0; ch < static_cast<size_t>(c.outputs); ++ch)
                    {
                        const float got = out.channels[ch][i];
                        if (!shared_math_cases::within(c, got, want[i][ch]))
                        {
                            ASSERT_FAIL(
                                std::string(render::cpu::level_name(*k)) + (wide ? " wide " : " scalar ") +
                                std::string(c.name) + ": " +
                                shared_math_cases::describe(in[i], c.inputs, ch, got, want[i][ch])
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
    for (const shared_math_cases::Case &c : shared_math_cases::cases())
    {
        std::vector<Input> in = shared_math_cases::inputs(c);
        in.pop_back();
        for (const Kernels *k : render::cpu::available_kernels())
        {
            const Outputs scalar = evaluate(entry_of(*k, false), c.fn, in);
            const Outputs wide = evaluate(entry_of(*k, true), c.fn, in);
            for (size_t ch = 0; ch < static_cast<size_t>(c.outputs); ++ch)
            {
                for (size_t i = 0; i < in.size(); ++i)
                {
                    const float s = scalar.channels[ch][i];
                    const float w = wide.channels[ch][i];
                    if (!same_bits(s, w))
                    {
                        ASSERT_FAIL(
                            std::string(render::cpu::level_name(*k)) + " " + std::string(c.name) + ": " +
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
    for (const Kernels *k : render::cpu::available_kernels())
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
    for (const Kernels *k : render::cpu::available_kernels())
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
    for (const Kernels *k : render::cpu::available_kernels())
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
        const auto add = [&](float metallic, float f0, float weight)
        {
            in.push_back({ 1.0f,   1.0f,    1.0f,  1.0f, 1.0f, 1.0f, metallic, roughness, f0, f0, f0,
                           weight, n_dot_v, scale, bias, 1.0f, 1.0f, 1.0f,     pi,        pi, pi, 1.0f });
        };
        add(1.0f, 0.04f, 1.0f);
        // What a gray specular lobe reflects and what it leaves add up at every weight.
        add(0.0f, 0.04f, 1.0f);
        add(0.0f, 0.04f, 0.0f);
        add(0.0f, 0.6f, 0.5f);
        add(0.0f, 1.0f, 1.0f);
    }
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            const Outputs out = evaluate(entry_of(*k, wide), SharedFn::IblRadiance, in);
            for (const std::vector<float> &channel : out.channels)
            {
                for (size_t i = 0; i < in.size(); ++i)
                {
                    if (!(std::abs(channel[i] - 1.0f) <= 0.02f))
                    {
                        ASSERT_FAIL(
                            std::string(render::cpu::level_name(*k)) + ": " +
                            shared_math_cases::describe(in[i], 22, 0, channel[i], 1.0)
                        );
                    }
                }
            }
        }
    }
}

// Values worked out by hand from the extension's formulas, and a white coat that takes from what lies
// under it exactly what it reflects.
TEST(shared_math, clearcoat_values)
{
    const std::vector<Input> weights = { { 1.0f, 0.04f, 1.0f }, { 0.5f, 0.04f, 0.5f }, { 1.0f, 0.25f, 0.0f } };
    const std::array<float, 3> weight = { 0.04f, 0.035f, 1.0f };
    // Facing everything, D is 1 / (pi alpha^2) and V is 1 / 4.
    const std::vector<Input> lobes = { { 1.0f, 1.0f, 1.0f, 1.0f }, { std::sqrt(0.5f), 1.0f, 1.0f, 1.0f } };
    const std::array<float, 2> lobe = { 0.25f * std::numbers::inv_pi_v<float>, std::numbers::inv_pi_v<float> };
    std::vector<Input> passes = { { 0.5f, 1.0f, 0.0f, 0.5f, 0.2f } };
    const Color passed = { 0.6f, 0.8f, 0.4f };
    for (const float w : { 0.0f, 0.04f, 0.5f, 1.0f })
    {
        passes.push_back({ 1.0f, 1.0f, 1.0f, 0.7f, w });
    }
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            const auto entry = entry_of(*k, wide);
            const Outputs w = evaluate(entry, SharedFn::CoatWeight, weights);
            for (size_t i = 0; i < weight.size(); ++i)
            {
                ASSERT_NEAR(w.channels[0][i], weight.at(i), 1e-6);
            }
            const Outputs l = evaluate(entry, SharedFn::CoatDirect, lobes);
            for (size_t i = 0; i < lobe.size(); ++i)
            {
                ASSERT_NEAR(l.channels[0][i], lobe.at(i), 1e-6);
            }
            const Outputs t = evaluate(entry, SharedFn::CoatTransmittance, passes);
            for (size_t c = 0; c < 3; ++c)
            {
                ASSERT_NEAR(t.channels.at(c)[0], passed.at(c), 1e-6);
                for (size_t i = 1; i < passes.size(); ++i)
                {
                    ASSERT_NEAR(t.channels.at(c)[i] + passes[i][4], 1.0f, 1e-6);
                }
            }
        }
    }
}

// The sheen's fitted albedo is the integral of its own lobe over the hemisphere, limited to 1: from a
// roughness of 0.2 up closely, and below, where the lobe is a spike, as far as the fit goes.
TEST(shared_math, sheen_albedo_is_the_lobes_integral)
{
    constexpr size_t steps = 256;
    struct View
    {
        float roughness;
        float n_dot_v;
        double bound;
    };
    const std::vector<View> views = {
        { 0.0f, 0.5f, 0.03 },  { 0.0f, 1.0f, 0.03 },   { 0.1f, 0.3f, 0.06 },  { 0.2f, 0.05f, 0.05 },
        { 0.2f, 0.5f, 0.03 },  { 0.35f, 0.05f, 0.03 }, { 0.35f, 0.7f, 0.02 }, { 0.5f, 0.05f, 0.03 },
        { 0.5f, 0.3f, 0.02 },  { 0.5f, 1.0f, 0.025 },  { 0.75f, 0.1f, 0.03 }, { 0.75f, 0.6f, 0.02 },
        { 1.0f, 0.05f, 0.03 }, { 1.0f, 0.5f, 0.02 },   { 1.0f, 1.0f, 0.025 },
    };
    // Even steps in the light's azimuth, by symmetry half a turn, and in its squared cosine's angle, dense
    // near the horizon.
    std::vector<Input> lights;
    std::vector<double> solid_angles;
    std::vector<Input> albedos;
    for (const View &view : views)
    {
        albedos.push_back({ view.roughness, view.n_dot_v });
        const auto v = static_cast<double>(view.n_dot_v);
        const double v_side = std::sqrt(1.0 - (v * v));
        for (size_t i = 0; i < steps; ++i)
        {
            const double u = (static_cast<double>(i) + 0.5) / static_cast<double>(steps);
            const double l = u * u;
            const double l_side = std::sqrt(1.0 - (l * l));
            for (size_t j = 0; j < steps; ++j)
            {
                const double phi = std::numbers::pi * (static_cast<double>(j) + 0.5) / static_cast<double>(steps);
                const double x = v_side + (l_side * std::cos(phi));
                const double y = l_side * std::sin(phi);
                const double z = v + l;
                lights.push_back({ view.roughness, view.n_dot_v, static_cast<float>(l),
                                   static_cast<float>(z / std::sqrt((x * x) + (y * y) + (z * z))) });
                solid_angles.push_back(
                    2.0 * u * 2.0 * std::numbers::pi / (static_cast<double>(steps) * static_cast<double>(steps))
                );
            }
        }
    }
    const Kernels &k = *render::cpu::available_kernels().front();
    const Outputs lobe = evaluate(entry_of(k, true), SharedFn::SheenDirect, lights);
    const Outputs albedo = evaluate(entry_of(k, true), SharedFn::SheenAlbedo, albedos);
    for (size_t n = 0; n < views.size(); ++n)
    {
        double sum = 0.0;
        for (size_t i = n * steps * steps; i < (n + 1) * steps * steps; ++i)
        {
            sum += static_cast<double>(lobe.channels[0][i]) * solid_angles[i];
        }
        const double error = std::abs(std::min(sum, 1.0) - static_cast<double>(albedo.channels[0][n]));
        if (error > views[n].bound)
        {
            ASSERT_FAIL(
                "roughness " + std::to_string(views[n].roughness) + ", N.V " + std::to_string(views[n].n_dot_v) +
                ": the lobe reflects " + std::to_string(sum) + ", the fit says " + std::to_string(albedo.channels[0][n])
            );
        }
    }
}

// The film's color is the exact reflectance of two surfaces, Airy's sum of all bounces, averaged over the
// wavelengths each color matching curve weighs. The formula stops after the second bounce, which a metal
// under the film shows most.
TEST(shared_math, film_is_the_average_of_airys_sum)
{
    const auto schlick = [](double f0, double cosine) { return f0 + ((1.0 - f0) * std::pow(1.0 - cosine, 5.0)); };
    // Each lobe of the curves: its share of X, Y or Z, and its mean and deviation in waves per micrometer.
    struct Lobe
    {
        size_t axis;
        double share;
        double mean;
        double variance;
    };
    const std::array<Lobe, 4> lobes = { { { 0, 0.846618, 1.6810, 2.0 * 4.3278e-3 },
                                          { 0, 0.153868, 2.2399, 2.0 * 4.5282e-3 },
                                          { 1, 1.000229, 1.7953, 2.0 * 9.3046e-3 },
                                          { 2, 1.001136, 2.2084, 2.0 * 6.6121e-3 } } };
    const std::array<std::array<double, 3>, 3> to_rgb = { { { 3.2404542, -1.5371385, -0.4985314 },
                                                            { -0.9692660, 1.8760108, 0.0415560 },
                                                            { 0.0556434, -0.2040259, 1.0572252 } } };
    const std::array<float, 3> f0 = { 0.02f, 0.04f, 0.6f };
    const std::array<double, 3> bounds = { 0.001, 0.001, 0.045 };
    std::vector<Input> films;
    // None within 0.3% of a base's index, where the formula fades the first bounce.
    for (const float ior : { 1.2f, 1.35f, 1.8f })
    {
        for (const float thickness : { 120.0f, 250.0f, 400.0f, 700.0f, 1200.0f })
        {
            for (const float n_dot_v : { 0.3f, 0.6f, 1.0f })
            {
                films.push_back({ ior, thickness, 0.0f, n_dot_v, 1.0f, f0[0], f0[1], f0[2] });
            }
        }
    }
    const Kernels &k = *render::cpu::available_kernels().front();
    const Outputs got = evaluate(entry_of(k, true), SharedFn::FilmF0, films);
    for (size_t i = 0; i < films.size(); ++i)
    {
        const auto ior = static_cast<double>(films[i][0]);
        const auto cosine = static_cast<double>(films[i][3]);
        const double inside = std::sqrt(1.0 - ((1.0 - (cosine * cosine)) / (ior * ior)));
        const double path = 2e-3 * ior * static_cast<double>(films[i][1]) * inside;
        const double upper = schlick(std::pow((ior - 1.0) / (ior + 1.0), 2.0), cosine);
        for (size_t c = 0; c < 3; ++c)
        {
            const double root = std::sqrt(static_cast<double>(f0.at(c)));
            const double base = (1.0 + root) / (1.0 - root);
            const double lower = schlick(std::pow((base - ior) / (base + ior), 2.0), inside);
            // Fresnel's amplitudes: each side's is negative where the light meets the denser medium.
            const double r1 = -std::sqrt(upper);
            const double r2 = (base < ior ? 1.0 : -1.0) * std::sqrt(lower);
            const auto airy = [&](double waves)
            {
                const double turn = 2.0 * r1 * r2 * std::cos(2.0 * std::numbers::pi * waves * path);
                return (upper + lower + turn) / (1.0 + (upper * lower) + turn);
            };
            double sum = 0.0;
            for (const Lobe &lobe : lobes)
            {
                constexpr int steps = 400;
                double mean = 0.0;
                double total = 0.0;
                for (int s = -steps; s <= steps; ++s)
                {
                    const double x = 5.0 * s / steps;
                    const double weight = std::exp(-0.5 * x * x);
                    mean += weight * airy(lobe.mean + (x * std::sqrt(lobe.variance)));
                    total += weight;
                }
                sum += to_rgb.at(c).at(lobe.axis) * lobe.share * mean / total;
            }
            // Equal energy is not white in sRGB, so the part that all wavelengths share is taken as it is.
            const double even = (upper + lower - (2.0 * upper * lower)) / (1.0 - (upper * lower));
            double white = 0.0;
            for (const Lobe &lobe : lobes)
            {
                white += to_rgb.at(c).at(lobe.axis) * lobe.share;
            }
            const double reflected = even + sum - (white * even);
            const double weight = std::pow(1.0 - cosine, 5.0);
            const double want = std::clamp((reflected - weight) / (1.0 - weight), 0.0, 1.0);
            if (std::abs(static_cast<double>(got.channels.at(c)[i]) - want) > bounds.at(c))
            {
                ASSERT_FAIL(
                    "ior " + std::to_string(ior) + ", " + std::to_string(films[i][1]) + " nm, N.V " +
                    std::to_string(cosine) + ", F0 " + std::to_string(f0.at(c)) + ": got " +
                    std::to_string(got.channels.at(c)[i]) + ", want " + std::to_string(want)
                );
            }
        }
    }
}

// Whatever a file names, the film's F0 stays in [0, 1].
TEST(shared_math, film_stays_in_range)
{
    constexpr float most = std::numeric_limits<float>::max();
    std::vector<Input> films;
    for (const float ior : { 1.0f, 1.0001f, 1.3f, 5.0f, 1e6f, most })
    {
        for (const float thickness : { 0.0f, 1e-3f, 100.0f, 1e5f, 1e20f, most })
        {
            for (const float roughness : { 0.0f, 0.3f, 1.0f })
            {
                for (const float n_dot_v : { 1e-4f, 0.02f, 0.5f, 1.0f })
                {
                    for (const float weight : { 0.0f, 0.5f, 1.0f })
                    {
                        films.push_back({ ior, thickness, roughness, n_dot_v, 1.0f, 0.0f, 0.04f, 1.0f, weight });
                    }
                }
            }
        }
    }
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            for (const SharedFn fn : { SharedFn::FilmF0, SharedFn::FilmDielectricF0 })
            {
                const Outputs out = evaluate(entry_of(*k, wide), fn, films);
                for (const std::vector<float> &channel : out.channels)
                {
                    for (const float v : channel)
                    {
                        ASSERT_TRUE(v >= 0.0f && v <= 1.0f);
                    }
                }
            }
        }
    }
}

// Without a stretch every rule gives the round lobe of the same roughness.
TEST(shared_math, unstretched_lobe_is_the_round_one)
{
    const auto unit = [](double x, double y, double z)
    {
        const double inverse = 1.0 / std::sqrt((x * x) + (y * y) + (z * z));
        return std::array{ x * inverse, y * inverse, z * inverse };
    };
    std::vector<Input> stretched;
    std::vector<Input> distribution;
    std::vector<Input> visibility;
    for (const float roughness : { 0.1f, 0.4f, 1.0f })
    {
        for (const float rule : { 0.0f, 1.0f, 2.0f })
        {
            for (const std::array<double, 3> &v : { unit(0.0, 0.0, 1.0), unit(0.7, -0.4, 0.5) })
            {
                for (const std::array<double, 3> &l : { unit(0.2, 0.1, 1.0), unit(-0.8, 0.3, 0.4) })
                {
                    const std::array<double, 3> h = unit(v[0] + l[0], v[1] + l[1], v[2] + l[2]);
                    const float alpha = roughness * roughness;
                    const auto f = [](double x) { return static_cast<float>(x); };
                    stretched.push_back({ roughness, 0.0f, rule, f(v[0]), f(v[1]), f(v[2]), f(l[0]), f(l[1]), f(l[2]) }
                    );
                    distribution.push_back({ f(h[2]), alpha });
                    visibility.push_back({ f(l[2]), f(v[2]), alpha });
                }
            }
        }
    }
    for (const Kernels *k : render::cpu::available_kernels())
    {
        const std::vector<float> got = first_channel(*k, true, SharedFn::StretchedLobe, stretched);
        const std::vector<float> d = first_channel(*k, true, SharedFn::GgxDistribution, distribution);
        const std::vector<float> s = first_channel(*k, true, SharedFn::SmithVisibility, visibility);
        for (size_t i = 0; i < got.size(); ++i)
        {
            const double want = static_cast<double>(d[i]) * static_cast<double>(s[i]);
            ASSERT_NEAR(got[i], want, 1e-4 * want);
        }
    }
}

// Seen from anywhere, the back included, a stretched lobe is finite and its reflections lie on a sphere.
TEST(shared_math, stretched_lobe_stays_in_range)
{
    std::vector<Input> in;
    for (const float roughness : { 0.0f, 0.03f, 0.2f, 0.6f, 1.0f })
    {
        for (const float strength : { 0.0f, 1e-4f, 0.01f, 0.5f, 1.0f })
        {
            for (const float rule : { 0.0f, 1.0f, 2.0f })
            {
                for (const float z : { -1.0f, -0.3f, 0.0f, 1e-5f, 0.02f, 1.0f })
                {
                    for (const auto &[x, y] : { std::array{ 1.0f, 0.0f }, std::array{ -1.0f, 1e-3f },
                                                std::array{ 0.0f, 1.0f }, std::array{ 1e-3f, 0.0f } })
                    {
                        // Light from the mirror direction, and from exactly behind the eye.
                        in.push_back({ roughness, strength, rule, x, y, z, -x, -y, z });
                        in.push_back({ roughness, strength, rule, x, y, z, -x, -y, -z });
                    }
                }
            }
        }
    }
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            for (const float lobe : first_channel(*k, wide, SharedFn::StretchedLobe, in))
            {
                ASSERT_TRUE(lobe >= 0.0f && std::isfinite(lobe));
            }
            for (const Color &mean : colors(*k, wide, SharedFn::ArcMean, in))
            {
                const double length = std::hypot(
                    static_cast<double>(mean[0]), static_cast<double>(mean[1]), static_cast<double>(mean[2])
                );
                ASSERT_TRUE(length > 0.1 && length < 1.00001);
            }
        }
    }
}

// What a rough diffuse surface sends to the eye from light of 1 everywhere is its lobe's integral, for
// white all of that light and for brighter colors that times the color. At roughness 0 the lobe is the color,
// to the bit.
TEST(shared_math, rough_diffuse_even_is_the_lobes_integral)
{
    constexpr size_t steps = 256;
    const Color color = { 1.0f, 0.5f, 7.0f };
    std::vector<Input> views;
    std::vector<Input> lights;
    std::vector<double> weights; // the cosine times the solid angle over pi
    for (const float roughness : { 0.0f, 0.3f, 1.0f })
    {
        for (const float n_dot_v : { 1.0f, 0.7f, 0.3f, 0.05f })
        {
            views.push_back({ color[0], color[1], color[2], roughness, n_dot_v });
            const float side = std::sqrt(1.0f - (n_dot_v * n_dot_v));
            // Even steps in the squared sine and the azimuth, by symmetry half a turn, weigh the same.
            for (size_t i = 0; i < steps; ++i)
            {
                const double u = (static_cast<double>(i) + 0.5) / static_cast<double>(steps);
                for (size_t j = 0; j < steps; ++j)
                {
                    const double phi = std::numbers::pi * (static_cast<double>(j) + 0.5) / static_cast<double>(steps);
                    lights.push_back({ color[0], color[1], color[2], roughness, side, 0.0f, n_dot_v,
                                       static_cast<float>(std::sqrt(u) * std::cos(phi)),
                                       static_cast<float>(std::sqrt(u) * std::sin(phi)),
                                       static_cast<float>(std::sqrt(1.0 - u)) });
                }
            }
        }
    }
    for (const Kernels *k : render::cpu::available_kernels())
    {
        const std::vector<Color> even = colors(*k, true, SharedFn::RoughDiffuseEven, views);
        const std::vector<Color> lobe = colors(*k, true, SharedFn::RoughDiffuseColor, lights);
        for (size_t n = 0; n < views.size(); ++n)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                double sum = 0.0;
                for (size_t i = n * steps * steps; i < (n + 1) * steps * steps; ++i)
                {
                    sum += static_cast<double>(lobe[i][c]) / static_cast<double>(steps * steps);
                    if (views[n][3] == 0.0f)
                    {
                        ASSERT_EQ(lobe[i][c], color[c]);
                    }
                }
                ASSERT_NEAR(even[n][c], sum, 0.002 * std::max(static_cast<double>(color[c]), 1.0));
            }
            ASSERT_NEAR(even[n][0], 1.0, 1e-6);
            ASSERT_NEAR(even[n][2], 7.0, 5e-6);
            if (views[n][3] == 0.0f)
            {
                ASSERT_TRUE(even[n] == color);
            }
        }
    }
}

// rough_sh_irradiance against the integral it stands for, one spherical harmonic at a time and a mix of
// all, for a normal and views in no special direction.
TEST(shared_math, rough_sh_irradiance_is_an_integral)
{
    namespace ref = shared_math_cases::reference;
    constexpr size_t steps = 200;
    const shared_math_cases::DColor n = ref::unit({ 0.3, 0.8, -0.5 });
    const shared_math_cases::DColor side = ref::unit(ref::cross(n, { 0.0, 0.0, 1.0 }));
    const shared_math_cases::DColor other = ref::cross(n, side);
    const auto along = [&](double x, double y, double z)
    {
        return shared_math_cases::DColor{ (side[0] * x) + (other[0] * y) + (n[0] * z),
                                          (side[1] * x) + (other[1] * y) + (n[1] * z),
                                          (side[2] * x) + (other[2] * y) + (n[2] * z) };
    };
    std::vector<Input> in;
    std::vector<shared_math_cases::DColor> want;
    for (const double n_dot_v : { 1.0, 0.8, 0.5, 0.2, 0.02 })
    {
        for (const double turn : { 0.4, 2.0, 4.5 })
        {
            const double across = std::sqrt(1.0 - (n_dot_v * n_dot_v));
            const shared_math_cases::DColor v = along(across * std::cos(turn), across * std::sin(turn), n_dot_v);
            for (size_t k = 0; k <= 9; ++k)
            {
                // The three colors take k, the one after it and both, or all of them.
                std::array<double, render::cpu::checks::SHARED_INPUTS> x{};
                for (size_t j = 0; j < 9; ++j)
                {
                    x.at(j * 3) = j == k || k == 9 ? 1.0 : 0.0;
                    x.at((j * 3) + 1) = j == (k + 1) % 9 ? 1.0 : 0.0;
                    x.at((j * 3) + 2) = x.at(j * 3) - x.at((j * 3) + 1);
                }
                shared_math_cases::DColor sum{};
                // Even steps in the azimuth and in the root of the cosine, dense near the horizon.
                for (size_t i = 0; i < steps; ++i)
                {
                    const double u = (static_cast<double>(i) + 0.5) / static_cast<double>(steps);
                    const double n_dot_l = u * u;
                    const double sine = std::sqrt(1.0 - (n_dot_l * n_dot_l));
                    for (size_t j = 0; j < steps; ++j)
                    {
                        const double phi =
                            2.0 * std::numbers::pi * (static_cast<double>(j) + 0.5) / static_cast<double>(steps);
                        const shared_math_cases::DColor l = along(sine * std::cos(phi), sine * std::sin(phi), n_dot_l);
                        const double s = ref::dot(l, v) - (n_dot_l * n_dot_v);
                        const double weight = (s > 0.0 ? s / std::max(n_dot_l, n_dot_v) : s) * n_dot_l * 2.0 * u * 2.0 *
                                              std::numbers::pi / static_cast<double>(steps * steps);
                        for (size_t c = 0; c < 3; ++c)
                        {
                            sum.at(c) += ref::sh_radiance(x, c, l) * weight;
                        }
                    }
                }
                want.push_back(sum);
                Input input{};
                for (size_t j = 0; j < 27; ++j)
                {
                    input.at(j) = static_cast<float>(x.at(j));
                }
                for (size_t c = 0; c < 3; ++c)
                {
                    input.at(27 + c) = static_cast<float>(n.at(c));
                    input.at(30 + c) = static_cast<float>(v.at(c));
                }
                in.push_back(input);
            }
        }
    }
    const Kernels &k = *render::cpu::available_kernels().front();
    const std::vector<Color> got = colors(k, true, SharedFn::RoughShIrradiance, in);
    for (size_t i = 0; i < in.size(); ++i)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            ASSERT_NEAR(got[i][c], want[i].at(c), 0.003);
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
            const prep::Sh9 lit = prep_test::directional_sh(unit_vector(), color);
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
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            const Outputs out = evaluate(entry_of(*k, wide), SharedFn::ShIrradiance, in);
            for (size_t i = 0; i < in.size(); ++i)
            {
                const vec3 want = prep_test::irradiance_at(environments[i], normals[i]);
                const std::array<float, 3> wants = { want.x, want.y, want.z };
                for (size_t ch = 0; ch < 3; ++ch)
                {
                    const float got = out.channels[ch][i];
                    ASSERT_TRUE(wants[ch] > 0.0f);
                    if (!(std::abs(got - wants[ch]) <= 1e-5f * wants[ch]))
                    {
                        ASSERT_FAIL(
                            std::string(render::cpu::level_name(*k)) + ": " +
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
    for (const Kernels *k : render::cpu::available_kernels())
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

// An HDR specular texture gives an F0 above 1, which must not turn the diffuse light negative.
TEST(shared_math, specular_glossiness_with_an_f0_above_1_has_no_diffuse_light)
{
    const std::vector<Input> lit = { { 0.9f, 0.8f, 0.7f, 3.0f, 0.2f, 0.1f, 0.8f, 0.5f, 0.6f, 0.9f, 0.7f } };
    std::vector<Input> black = lit;
    black[0][0] = black[0][1] = black[0][2] = 0.0f;
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            const auto entry = entry_of(*k, wide);
            const Outputs got = evaluate(entry, SharedFn::BrdfDirectSpecular, lit);
            const Outputs want = evaluate(entry, SharedFn::BrdfDirectSpecular, black);
            for (size_t ch = 0; ch < 3; ++ch)
            {
                ASSERT_NEAR(got.channels[ch][0], want.channels[ch][0], 0.0);
            }
        }
    }
}

TEST(shared_math, specular_glossiness_with_a_gray_f0_equals_metallic_roughness_at_metallic_0)
{
    // Material evaluation maps specular-glossiness onto the dielectric half of the
    // metallic-roughness model. With a gray F0 at full weight and the diffuse color
    // chosen so that c_diff = diffuse (1 - F0) is the base color, nothing else differs, bit for
    // bit. 1 - F0 is exact for an F0 of 0 and 0.25.
    const auto &all = shared_math_cases::cases();
    const auto case_of = [&all](SharedFn fn) { return *std::ranges::find(all, fn, &shared_math_cases::Case::fn); };
    const std::vector<Input> direct_in = shared_math_cases::inputs(case_of(SharedFn::BrdfDirectSpecular));
    const std::vector<Input> ibl_in = shared_math_cases::inputs(case_of(SharedFn::IblRadianceSpecular));
    std::vector<Input> lobes;
    std::vector<Input> direct;
    std::vector<Input> direct_specular;
    std::vector<Input> ibl;
    std::vector<Input> ibl_specular;
    for (size_t i = 0; i < direct_in.size(); ++i)
    {
        const float f0 = i % 2 == 0 ? 0.25f : 0.0f;
        const Input &d = direct_in[i];
        lobes.push_back({ d[6], d[7], d[8], d[9] });
        const Color base = { d[0] * (1.0f - f0), d[1] * (1.0f - f0), d[2] * (1.0f - f0) };
        // The lobe, channel 11, comes from the kernels under test.
        direct.push_back({ base[0], base[1], base[2], base[0], base[1], base[2], 0.0f, f0, f0, f0, 1.0f, 0.0f, d[7],
                           d[10], 1.0f });
        direct_specular.push_back({ d[0], d[1], d[2], f0, f0, f0, d[6], d[7], d[8], d[9], d[10] });
    }
    for (size_t i = 0; i < ibl_in.size(); ++i)
    {
        const float f0 = i % 2 == 0 ? 0.25f : 0.0f;
        const Input &d = ibl_in[i];
        const Color base = { d[0] * (1.0f - f0), d[1] * (1.0f - f0), d[2] * (1.0f - f0) };
        const auto light = [&](size_t c) { return base[c] * (d[13 + c] * std::numbers::inv_pi_v<float>); };
        ibl.push_back({ light(0), light(1), light(2), base[0], base[1], base[2], 0.0f,  d[6],  f0,    f0,    f0,
                        1.0f,     d[7],     d[8],     d[9],    d[10],   d[11],   d[12], d[13], d[14], d[15], 1.0f });
        ibl_specular.push_back({ d[0], d[1], d[2], f0, f0, f0, d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13],
                                 d[14], d[15] });
    }
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            const auto entry = entry_of(*k, wide);
            const Outputs lobe = evaluate(entry, SharedFn::SpecularLobe, lobes);
            for (size_t i = 0; i < direct.size(); ++i)
            {
                direct[i][11] = lobe.channels[0][i];
            }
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
                                std::string(render::cpu::level_name(*k)) + (wide ? " wide" : " scalar") + " element " +
                                std::to_string(i) + " channel " + std::to_string(ch) + ": got " +
                                std::to_string(got[i]) + ", want " + std::to_string(want[i])
                            );
                        }
                    }
                }
            }
        }
    }
}

TEST(shared_math, transmission_lobe_is_finite_in_the_mirror_direction)
{
    // Light straight through the surface, l = -v, is where the lobe peaks. At ior 1 and at ior 0
    // the blur is 0 and the lobe is 0 rather than 0 / 0; just above ior 1 the alpha floor keeps the
    // peak finite, and roughness 0 at ior 1.5 is the sharpest lobe a material can ask for.
    const auto lobe = [](float ior)
    {
        const float r = (ior - 1.0f) / (ior + 1.0f);
        const float f0 = r * r;
        return Input{ 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, ior,  f0,   f0,    f0,
                      1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.6f, 0.8f, 0.0f, -0.6f, -0.8f };
    };
    std::vector<Input> in = { lobe(1.0f), lobe(0.0f), lobe(std::nextafter(1.0f, 2.0f)), lobe(1.5f) };
    // Off the mirror direction too: no lobe at ior 1 anywhere.
    in.push_back({ 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.5f, 1.0f, 0.0f, 0.0f, 0.0f,
                   1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.6f, 0.8f, 0.6f, 0.0f, -0.8f });
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            const std::vector<Color> out = colors(*k, wide, SharedFn::TransmissionBtdf, in);
            for (const size_t i : { size_t{ 0 }, size_t{ 1 }, size_t{ 4 } })
            {
                if (out[i] != Color{ 0.0f, 0.0f, 0.0f })
                {
                    ASSERT_FAIL(where(*k, wide, "lobe " + std::to_string(i) + " is not 0"));
                }
            }
            for (const size_t i : { size_t{ 2 }, size_t{ 3 } })
            {
                if (!(std::isfinite(out[i][0]) && out[i][0] > 0.0f && out[i][0] == out[i][2]))
                {
                    ASSERT_FAIL(where(*k, wide, "lobe " + std::to_string(i) + ": " + std::to_string(out[i][0])));
                }
            }
        }
    }
}

TEST(shared_math, volume_attenuation_at_its_edges)
{
    // Channels c = 0, 0.5 and 1. A stored distance of 0 is infinite, as is a distance of infinity;
    // both pass everything, as a path of length 0 does. A path that overflows x / d blocks every
    // channel below 1 without turning c = 1 into NaN.
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<Input> in = {
        { 0.0f, 0.5f, 1.0f, 2.0f, 1.0f }, { 0.0f, 0.5f, 1.0f, 2.0f, 0.0f },    { 0.0f, 0.5f, 1.0f, 0.0f, 5.0f },
        { 0.0f, 0.5f, 1.0f, inf, 5.0f },  { 0.0f, 0.5f, 1.0f, 1e-30f, 1e30f }, { 0.0f, 0.5f, 1.0f, 2.0f, inf },
    };
    const std::vector<Color> want = {
        { 0.0f, 0.70710678f, 1.0f }, { 1.0f, 1.0f, 1.0f }, { 1.0f, 1.0f, 1.0f },
        { 1.0f, 1.0f, 1.0f },        { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f },
    };
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            const std::vector<Color> out = colors(*k, wide, SharedFn::VolumeAttenuation, in);
            for (size_t i = 0; i < in.size(); ++i)
            {
                for (size_t ch = 0; ch < 3; ++ch)
                {
                    if (!(std::abs(out[i][ch] - want[i][ch]) <= 2e-7f))
                    {
                        ASSERT_FAIL(where(
                            *k, wide,
                            "input " + std::to_string(i) + " channel " + std::to_string(ch) + ": got " +
                                std::to_string(out[i][ch])
                        ));
                    }
                }
            }
        }
    }
}

TEST(shared_math, backdrop_lod_at_160_1024_and_3840_wide)
{
    // Roughness 0, 0.1, 0.5 and 1 at each width, before the clamp to [0, top]; 3840 wide also with
    // a chain one level taller than its own, to see the unclamped top value.
    struct Row
    {
        uint32_t width;
        float top;
        std::array<float, 4> lods;
    };
    const std::array<Row, 4> rows = { {
        { 160, 7.0f, { 0.0f, 0.0f, 2.17841f, 6.96103f } },
        { 1024, 10.0f, { 0.0f, 0.63152f, 4.63152f, 9.63152f } },
        { 3840, 11.0f, { 0.0f, 1.87944f, 6.50496f, 11.0f } },
        { 3840, 12.0f, { 0.0f, 1.87944f, 6.50496f, 11.53737f } },
    } };
    const std::array<float, 4> roughness = { 0.0f, 0.1f, 0.5f, 1.0f };
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            for (const Row &row : rows)
            {
                std::vector<Input> in;
                in.reserve(roughness.size());
                for (const float r : roughness)
                {
                    in.push_back({ r, render::backdrop_width_scale(row.width), row.top });
                }
                const std::vector<float> lods = first_channel(*k, wide, SharedFn::BackdropLod, in);
                for (size_t i = 0; i < lods.size(); ++i)
                {
                    if (!(std::abs(lods[i] - row.lods[i]) <= 2e-5f))
                    {
                        ASSERT_FAIL(where(
                            *k, wide,
                            std::to_string(row.width) + " wide, roughness " + std::to_string(roughness[i]) + ": got " +
                                std::to_string(lods[i])
                        ));
                    }
                }
            }
        }
    }
}

TEST(shared_math, r_min_is_where_backdrop_lod_reaches_the_minimum)
{
    // The roughness codes 40, 10 and 3 are the first whose blur reaches BACKDROP_MIN_LOD at these
    // 16:9 sizes; the code below each stays short of it.
    struct Row
    {
        uint32_t width;
        uint32_t height;
        uint32_t r_min;
    };
    const std::array<Row, 3> rows = { { { 160, 90, 40 }, { 1024, 576, 10 }, { 3840, 2160, 3 } } };
    for (const Row &row : rows)
    {
        const float scale = render::backdrop_width_scale(row.width);
        const uint32_t top = render::backdrop_chain_top(row.width, row.height);
        ASSERT_EQ(render::backdrop_r_min(scale, top), row.r_min);
        const std::vector<Input> in = {
            { static_cast<float>(row.r_min) / 255.0f, scale, static_cast<float>(top) },
            { static_cast<float>(row.r_min - 1) / 255.0f, scale, static_cast<float>(top) },
        };
        for (const Kernels *k : render::cpu::available_kernels())
        {
            for (const bool wide : { false, true })
            {
                const std::vector<float> lods = first_channel(*k, wide, SharedFn::BackdropLod, in);
                if (!(lods[0] >= render::BACKDROP_MIN_LOD && lods[1] < render::BACKDROP_MIN_LOD))
                {
                    ASSERT_FAIL(where(
                        *k, wide,
                        std::to_string(row.width) + " wide: " + std::to_string(lods[0]) + ", " + std::to_string(lods[1])
                    ));
                }
            }
        }
    }
}

TEST(shared_math, rgb9e5_round_trips_and_bounds_its_error)
{
    shared_math_cases::Rng rng;
    const auto next_word = [&rng] { return static_cast<uint32_t>(rng.unit() * 0x1.0p32); };
    std::vector<uint32_t> words(4096);
    for (uint32_t &w : words)
    {
        w = next_word();
    }
    // Every channel of every input on a log scale from 2^-30 to past the largest value, with
    // random ratios between them.
    std::vector<Input> colors_in;
    for (size_t i = 0; i < 4096; ++i)
    {
        Input c{};
        const double largest = std::exp2(-30.0 + (rng.unit() * 47.0));
        for (size_t ch = 0; ch < 3; ++ch)
        {
            c[ch] = static_cast<float>(largest * std::exp2(-rng.unit() * 12.0));
        }
        colors_in.push_back(c);
    }
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<Input> special = { { nan, -1.0f, 2.0f }, { -inf, inf, 0.0f }, { -0.0f, 0.0f, 1e-30f } };
    const std::vector<Color> special_want = { { 0.0f, 0.0f, 2.0f }, { 0.0f, 65408.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } };
    std::vector<Input> powers;
    for (int e = -24; e <= 15; ++e)
    {
        const float p = std::ldexp(1.0f, e);
        powers.push_back({ p, p, p });
        powers.push_back({ p, 0.0f, 0.0f });
    }
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            // Every decoded value encodes exactly.
            const std::vector<Color> decoded = unpacked(*k, wide, SharedFn::Rgb9e5Unpack, words);
            std::vector<Input> decoded_in;
            decoded_in.reserve(decoded.size());
            for (const Color &c : decoded)
            {
                decoded_in.push_back({ c[0], c[1], c[2] });
            }
            const std::vector<Color> again =
                unpacked(*k, wide, SharedFn::Rgb9e5Unpack, packed(*k, wide, SharedFn::Rgb9e5Pack, decoded_in));
            ASSERT_TRUE(again == decoded);
            // Half a step of the shared exponent, which the round-up step at most doubles.
            const std::vector<Color> out =
                unpacked(*k, wide, SharedFn::Rgb9e5Unpack, packed(*k, wide, SharedFn::Rgb9e5Pack, colors_in));
            for (size_t i = 0; i < out.size(); ++i)
            {
                const auto largest =
                    static_cast<double>(std::max({ colors_in[i][0], colors_in[i][1], colors_in[i][2] }));
                const double bound = std::max(std::min(largest, 65408.0) / 511.5, 0x1.0p-25);
                for (size_t ch = 0; ch < 3; ++ch)
                {
                    const double in = std::min(static_cast<double>(colors_in[i][ch]), 65408.0);
                    if (!(std::abs(static_cast<double>(out[i][ch]) - in) <= bound))
                    {
                        ASSERT_FAIL(where(
                            *k, wide,
                            "input " + std::to_string(i) + " channel " + std::to_string(ch) + ": got " +
                                std::to_string(out[i][ch]) + " for " + std::to_string(in)
                        ));
                    }
                }
            }
            ASSERT_TRUE(
                unpacked(*k, wide, SharedFn::Rgb9e5Unpack, packed(*k, wide, SharedFn::Rgb9e5Pack, special)) ==
                special_want
            );
            const std::vector<Color> exact =
                unpacked(*k, wide, SharedFn::Rgb9e5Unpack, packed(*k, wide, SharedFn::Rgb9e5Pack, powers));
            for (size_t i = 0; i < powers.size(); ++i)
            {
                ASSERT_TRUE(exact[i] == (Color{ powers[i][0], powers[i][1], powers[i][2] }));
            }
        }
    }
}

TEST(shared_math, rgb9e5_equals_prep_rgb9e5)
{
    // Preparation packs the environment's background with its own copy of the format.
    const shared_math_cases::Case &pack =
        *std::ranges::find(shared_math_cases::cases(), SharedFn::Rgb9e5Pack, &shared_math_cases::Case::fn);
    const std::vector<Input> colors = shared_math_cases::inputs(pack);
    const Kernels &k = *render::cpu::available_kernels().front();
    const std::vector<uint32_t> words = packed(k, true, SharedFn::Rgb9e5Pack, colors);
    const std::vector<Color> radiance = unpacked(k, true, SharedFn::Rgb9e5Unpack, words);
    for (size_t i = 0; i < colors.size(); ++i)
    {
        ASSERT_EQ(prep::rgb9e5({ colors[i][0], colors[i][1], colors[i][2] }), words[i]);
        const vec3 c = prep::rgb9e5_unpack(words[i]);
        ASSERT_TRUE(radiance[i] == (Color{ c.x, c.y, c.z }));
    }
}

TEST(shared_math, unorm10x3_round_trips_every_code)
{
    std::vector<uint32_t> words;
    words.reserve(1024);
    for (uint32_t code = 0; code < 1024; ++code)
    {
        words.push_back(code | ((1023 - code) << 10) | ((code / 2) << 20));
    }
    std::vector<Input> values;
    for (int i = 0; i <= 4096; ++i)
    {
        const float x = static_cast<float>(i) / 4096.0f;
        values.push_back({ x, 1.0f - x, x * x });
    }
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            const std::vector<Color> decoded = unpacked(*k, wide, SharedFn::Unorm10x3Unpack, words);
            ASSERT_TRUE(decoded[0][0] == 0.0f && decoded[0][1] == 1.0f);
            ASSERT_TRUE(decoded[1023][0] == 1.0f && decoded[1023][1] == 0.0f);
            std::vector<Input> decoded_in;
            decoded_in.reserve(decoded.size());
            for (const Color &c : decoded)
            {
                decoded_in.push_back({ c[0], c[1], c[2] });
            }
            ASSERT_TRUE(packed(*k, wide, SharedFn::Unorm10x3Pack, decoded_in) == words);
            const std::vector<Color> out =
                unpacked(*k, wide, SharedFn::Unorm10x3Unpack, packed(*k, wide, SharedFn::Unorm10x3Pack, values));
            for (size_t i = 0; i < out.size(); ++i)
            {
                for (size_t ch = 0; ch < 3; ++ch)
                {
                    ASSERT_TRUE(std::abs(out[i][ch] - values[i][ch]) <= (0.5f / 1023.0f) + 1e-7f);
                }
            }
        }
    }
}

TEST(shared_math, world_thickness_under_rotated_scale_mirroring_and_a_flattened_axis)
{
    // M = R diag(s): thickness t along unit d in world space is t / |M^-1 d|. A mirror changes only
    // the determinant's sign; a flattened axis has no volume, so a ray leaving its plane crosses 0.
    const std::array<double, 3> axis = { 1.0 / std::sqrt(14.0), 2.0 / std::sqrt(14.0), 3.0 / std::sqrt(14.0) };
    const double angle = 0.7;
    std::array<std::array<double, 3>, 3> r{}; // r[column][row]
    for (size_t c = 0; c < 3; ++c)
    {
        for (size_t row = 0; row < 3; ++row)
        {
            const double cross = c == row ? 0.0 : (((c + 1) % 3 == row) ? 1.0 : -1.0) * axis[3 - c - row];
            r[c][row] =
                ((c == row ? std::cos(angle) : 0.0) + ((1.0 - std::cos(angle)) * axis[c] * axis[row]) +
                 (std::sin(angle) * cross));
        }
    }
    const std::array<double, 3> d = { 0.3 / std::sqrt(0.98), -0.5 / std::sqrt(0.98), 0.8 / std::sqrt(0.98) };
    const double thickness = 0.25;
    const std::array<std::array<double, 3>, 3> scales = {
        { { 2.0, 0.5, 3.0 }, { -2.0, 0.5, 3.0 }, { 2.0, 0.0, 3.0 } }
    };
    const auto cross = [](const std::array<double, 3> &a, const std::array<double, 3> &b)
    {
        return std::array<double, 3>{ (a[1] * b[2]) - (a[2] * b[1]), (a[2] * b[0]) - (a[0] * b[2]),
                                      (a[0] * b[1]) - (a[1] * b[0]) };
    };
    std::vector<Input> in;
    std::vector<double> want;
    for (const std::array<double, 3> &s : scales)
    {
        std::array<std::array<double, 3>, 3> m{};
        for (size_t c = 0; c < 3; ++c)
        {
            for (size_t row = 0; row < 3; ++row)
            {
                m[c][row] = r[c][row] * s[c];
            }
        }
        // The cofactor matrix's columns are the crosses of M's columns.
        const std::array<std::array<double, 3>, 3> cof = { cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]) };
        const double det = (m[0][0] * cof[0][0]) + (m[0][1] * cof[0][1]) + (m[0][2] * cof[0][2]);
        Input x{ static_cast<float>(thickness) };
        for (size_t row = 0; row < 3; ++row)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                x[1 + (3 * row) + c] = static_cast<float>(cof[c][row]);
            }
        }
        x[10] = static_cast<float>(det);
        for (size_t i = 0; i < 3; ++i)
        {
            x[11 + i] = static_cast<float>(d[i]);
        }
        in.push_back(x);
        // M^-1 d = diag(1 / s) R^T d.
        double length2 = 0.0;
        for (size_t c = 0; c < 3; ++c)
        {
            const double rd = (r[c][0] * d[0]) + (r[c][1] * d[1]) + (r[c][2] * d[2]);
            length2 += s[c] == 0.0 ? std::numeric_limits<double>::infinity() : (rd / s[c]) * (rd / s[c]);
        }
        want.push_back(thickness / std::sqrt(length2));
    }
    ASSERT_TRUE(want[0] == want[1] && want[2] == 0.0);
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            const std::vector<float> out = first_channel(*k, wide, SharedFn::WorldThickness, in);
            for (size_t i = 0; i < out.size(); ++i)
            {
                if (!(std::abs(static_cast<double>(out[i]) - want[i]) <= 1e-5 * want[0]))
                {
                    ASSERT_FAIL(where(*k, wide, "scale " + std::to_string(i) + ": got " + std::to_string(out[i])));
                }
            }
        }
    }
}

// At every count the samples hold as much red as green and blue, and the mean position of each color's is where
// its light goes.
TEST(shared_math, spectrum_is_balanced)
{
    for (const Kernels *k : render::cpu::available_kernels())
    {
        for (const bool wide : { false, true })
        {
            for (const int count : { 8, 12, 16, 20, 24 })
            {
                std::vector<Input> in;
                in.reserve(static_cast<size_t>(count));
                for (int i = 0; i < count; ++i)
                {
                    in.push_back({ static_cast<float>(i), static_cast<float>(count) });
                }
                std::array<double, 3> sum{};
                std::array<double, 3> moment{};
                const std::vector<Color> got = colors(*k, wide, SharedFn::SpectrumColor, in);
                for (size_t i = 0; i < got.size(); ++i)
                {
                    const double t = (4.0 * (static_cast<double>(i) + 0.5) / count) - 2.0;
                    for (size_t c = 0; c < 3; ++c)
                    {
                        sum.at(c) += static_cast<double>(got[i].at(c));
                        moment.at(c) += static_cast<double>(got[i].at(c)) * t;
                    }
                }
                for (size_t c = 0; c < 3; ++c)
                {
                    ASSERT_NEAR(sum.at(c), count / 4.0, 1e-5);
                    ASSERT_NEAR(moment.at(c) / sum.at(c), static_cast<double>(c) - 1.0, 1e-5);
                }
            }
        }
    }
}

TEST(shared_math, depth_guard_under_each_projection)
{
    // A node 10 units away and samples of content behind it, eps/2 and 2 eps in front of it, and
    // of the cleared far depth 0, under each projection the viewer uses. The orthographic eps is
    // 1e-6 of a 1024-unit scene.
    struct View
    {
        mat4 projection;
        float view_depth = 0.0f;
    };
    const std::array<View, 3> views = { {
        { perspective_reverse_z(1.0f, 16.0f / 9.0f, 0.1f), 10.0f },
        { perspective_reverse_z(1.0f, 16.0f / 9.0f, 0.1f, 100.0f), 10.0f },
        { orthographic_reverse_z(5.0f, 16.0f / 9.0f, -16.0f, 48.0f), 10.0f },
    } };
    const auto device_depth = [](const mat4 &m, float view_depth)
    { return ((m.m[2][2] * -view_depth) + m.m[3][2]) / ((m.m[2][3] * -view_depth) + m.m[3][3]); };
    for (const View &v : views)
    {
        const render::BackdropGuard g = render::backdrop_guard(v.projection, 1024.0f);
        const float eps = (g.eps_scale * v.view_depth) + g.eps_offset;
        const float node = device_depth(v.projection, v.view_depth);
        const std::array<float, 4> samples = { device_depth(v.projection, v.view_depth * 2.0f),
                                               device_depth(v.projection, v.view_depth - (eps * 0.5f)),
                                               device_depth(v.projection, v.view_depth - (eps * 2.0f)), 0.0f };
        const std::array<float, 4> want = { 1.0f, 0.5f, 0.0f, 1.0f };
        std::vector<Input> in;
        in.reserve(samples.size());
        for (const float b : samples)
        {
            in.push_back({ node, b, g.terms[0], g.terms[1], g.terms[2], g.terms[3], g.eps_scale, g.eps_offset });
        }
        for (const Kernels *k : render::cpu::available_kernels())
        {
            for (const bool wide : { false, true })
            {
                const std::vector<float> out = first_channel(*k, wide, SharedFn::DepthGuard, in);
                for (size_t i = 0; i < out.size(); ++i)
                {
                    // Only the half-way weight depends on how the device depths round.
                    if (!(std::abs(out[i] - want[i]) <= (i == 1 ? 0.01f : 0.0f)))
                    {
                        ASSERT_FAIL(where(
                            *k, wide,
                            "projection " + std::to_string(&v - views.data()) + " sample " + std::to_string(i) +
                                ": got " + std::to_string(out[i])
                        ));
                    }
                }
            }
        }
    }
}
