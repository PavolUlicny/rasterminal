#include "tests/test.h"

#include "src/render/cpu/isa.h"
#include "tests/render/cpu/simd_checks.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

// The references compare exact IEEE results (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace
{
    using render::cpu::Level;
    using render::cpu::checks::SimdOp;
    using render::cpu::checks::SimdOps;

    struct LevelOps
    {
        Level level;
        const SimdOps *ops;
    };

    std::vector<LevelOps> runnable_levels()
    {
        std::vector<LevelOps> all;
#ifdef RASTERMINAL_CPU_LEVEL_BASELINE
        all.push_back({ Level::Baseline, &render::cpu::baseline::simd_ops });
#endif
#ifdef RASTERMINAL_CPU_LEVEL_AVX2
        all.push_back({ Level::Avx2, &render::cpu::avx2::simd_ops });
#endif
#ifdef RASTERMINAL_CPU_LEVEL_NEON
        all.push_back({ Level::Neon, &render::cpu::neon::simd_ops });
#endif
#ifdef RASTERMINAL_CPU_LEVEL_NATIVE
        all.push_back({ Level::Native, &render::cpu::native::simd_ops });
#endif
        std::vector<LevelOps> runnable;
        for (const LevelOps &l : all)
        {
            if (render::cpu::level_runs(l.level))
            {
                runnable.push_back(l);
            }
        }
        return runnable;
    }

    uint32_t bits(float f)
    {
        return std::bit_cast<uint32_t>(f);
    }
    float as_float(uint32_t u)
    {
        return std::bit_cast<float>(u);
    }
    int32_t as_int(uint32_t u)
    {
        return std::bit_cast<int32_t>(u);
    }
    uint32_t mask(bool b)
    {
        return b ? ~0u : 0u;
    }

    // Quiet NaNs with payloads and both signs, infinities, signed zeros, subnormals, values at
    // and beyond the ends of the int32 range, halfway cases for rounding, and the 2^23 point above
    // which every float is an integer.
    std::vector<uint32_t> float_inputs()
    {
        constexpr float inf = std::numeric_limits<float>::infinity();
        const std::vector<float> values = {
            0.0f,
            -0.0f,
            1.0f,
            -1.0f,
            0.5f,
            -0.5f,
            1.5f,
            -1.5f,
            2.5f,
            -2.5f,
            0.49999997f,
            -0.49999997f,
            inf,
            -inf,
            std::numeric_limits<float>::min(),
            -std::numeric_limits<float>::min(),
            std::numeric_limits<float>::denorm_min(),
            -std::numeric_limits<float>::denorm_min(),
            1e-40f,
            -3e-39f,
            std::numeric_limits<float>::max(),
            -std::numeric_limits<float>::max(),
            8388608.0f,
            -8388608.0f,
            8388607.5f,
            -8388607.5f,
            2147483648.0f,
            -2147483648.0f,
            2147483520.0f,
            -2147483520.0f,
            3e9f,
            -3e9f,
            1e20f,
            123.456f,
            -7.75f,
            1e-30f,
            3.0f,
            -0.75f,
            0.25f,
            4194304.5f,
            -4194303.5f,
            -4194304.5f,
        };
        std::vector<uint32_t> out;
        out.reserve(values.size() + 6);
        for (const float v : values)
        {
            out.push_back(bits(v));
        }
        out.push_back(0x7fc00000u);
        out.push_back(0xffc00000u);
        out.push_back(0x7fc12345u);
        out.push_back(0xffd00001u);
        out.push_back(bits(0.1f));
        out.push_back(bits(-1e10f));
        return out;
    }

    // Both ends of the int32 range and their neighbours, bit patterns, shift boundaries, and
    // integers that do not fit a float's 24-bit mantissa.
    std::vector<uint32_t> int_inputs()
    {
        constexpr int32_t min = std::numeric_limits<int32_t>::min();
        constexpr int32_t max = std::numeric_limits<int32_t>::max();
        const std::vector<int32_t> values = {
            0,          1,          -1, 2,  -2,    min,     max,        min + 1,    max - 1,    0x55555555, -0x55555556,
            123456789,  -987654321, 31, 32, 65535, 65536,   -65536,     0x7f800000, 0x7fc00000, 16777217,   -16777217,
            0x00ffffff, 16777216,   3,  7,  -8,    1 << 30, -(1 << 30), 100,        -100,       0x40000001,
        };
        std::vector<uint32_t> out;
        out.reserve(values.size());
        for (const int32_t v : values)
        {
            out.push_back(std::bit_cast<uint32_t>(v));
        }
        return out;
    }

    // NaN results compare by class only: which NaN an operation returns differs between
    // instruction sets.
    struct Expect
    {
        uint32_t bits = 0;
        bool any_nan = false;
    };

    Expect float_result(float f)
    {
        return std::isnan(f) ? Expect{ 0, true } : Expect{ bits(f), false };
    }

    // Float to int32: x86 gives INT32_MIN for NaN and out-of-range values; NEON saturates and
    // gives 0 for NaN.
    uint32_t to_int(double rounded)
    {
        constexpr int32_t min = std::numeric_limits<int32_t>::min();
#if defined(__aarch64__) || defined(_M_ARM64)
        if (std::isnan(rounded))
        {
            return 0;
        }
        if (rounded >= 2147483648.0)
        {
            return std::bit_cast<uint32_t>(std::numeric_limits<int32_t>::max());
        }
        if (rounded < -2147483648.0)
        {
            return std::bit_cast<uint32_t>(min);
        }
#else
        if (std::isnan(rounded) || rounded >= 2147483648.0 || rounded < -2147483648.0)
        {
            return std::bit_cast<uint32_t>(min);
        }
#endif
        return std::bit_cast<uint32_t>(static_cast<int32_t>(rounded));
    }

    Expect reference(SimdOp op, uint32_t m, uint32_t a, uint32_t b, int shift)
    {
        const float fa = as_float(a);
        const float fb = as_float(b);
        const int32_t ia = as_int(a);
        const int32_t ib = as_int(b);
        const auto s = static_cast<uint32_t>(shift);
        switch (op)
        {
        case SimdOp::AddF:
            return float_result(fa + fb);
        case SimdOp::SubF:
            return float_result(fa - fb);
        case SimdOp::MulF:
            return float_result(fa * fb);
        case SimdOp::DivF:
            return float_result(fa / fb);
        case SimdOp::MinF:
            return { fa < fb ? a : b };
        case SimdOp::MaxF:
            return { fa > fb ? a : b };
        case SimdOp::NegF:
            return { a ^ 0x80000000u };
        case SimdOp::AbsF:
            return { a & 0x7fffffffu };
        case SimdOp::FloorF:
            return float_result(std::floor(fa));
        case SimdOp::SqrtF:
            return float_result(std::sqrt(fa));
        case SimdOp::EqF:
            return { mask(fa == fb) };
        case SimdOp::NeF:
            return { mask(fa != fb) };
        case SimdOp::LtF:
            return { mask(fa < fb) };
        case SimdOp::LeF:
            return { mask(fa <= fb) };
        case SimdOp::GtF:
            return { mask(fa > fb) };
        case SimdOp::GeF:
            return { mask(fa >= fb) };
        case SimdOp::TruncF:
            return { to_int(std::trunc(static_cast<double>(fa))) };
        case SimdOp::RoundF:
            return { to_int(std::nearbyint(static_cast<double>(fa))) };
        case SimdOp::AsI32F:
        case SimdOp::AsU32F:
        case SimdOp::AsF32I:
        case SimdOp::AsF32U:
        case SimdOp::AsU32I:
        case SimdOp::AsI32U:
        case SimdOp::LoadStoreF:
        case SimdOp::LoadStoreI:
        case SimdOp::LoadStoreU:
            return { a };
        case SimdOp::ToF32I:
            return { bits(static_cast<float>(ia)) };
        case SimdOp::AddI:
        case SimdOp::AddU:
            return { a + b };
        case SimdOp::SubI:
        case SimdOp::SubU:
            return { a - b };
        case SimdOp::MulI:
        case SimdOp::MulU:
            return { a * b };
        case SimdOp::AndI:
        case SimdOp::AndU:
            return { a & b };
        case SimdOp::OrI:
        case SimdOp::OrU:
            return { a | b };
        case SimdOp::XorI:
        case SimdOp::XorU:
            return { a ^ b };
        case SimdOp::MinI:
            return { ia < ib ? a : b };
        case SimdOp::MaxI:
            return { ia > ib ? a : b };
        case SimdOp::NegI:
            return { 0u - a };
        case SimdOp::NotI:
        case SimdOp::NotU:
            return { ~a };
        case SimdOp::AbsI:
            return { ia < 0 ? 0u - a : a };
        case SimdOp::ShlI:
        case SimdOp::ShlU:
            return { a << s };
        case SimdOp::SraI:
            return { std::bit_cast<uint32_t>(ia >> shift) };
        case SimdOp::ShrU:
            return { a >> s };
        case SimdOp::EqI:
        case SimdOp::EqU:
            return { mask(a == b) };
        case SimdOp::NeI:
        case SimdOp::NeU:
            return { mask(a != b) };
        case SimdOp::LtI:
            return { mask(ia < ib) };
        case SimdOp::LeI:
            return { mask(ia <= ib) };
        case SimdOp::GtI:
            return { mask(ia > ib) };
        case SimdOp::GeI:
            return { mask(ia >= ib) };
        case SimdOp::MinU:
            return { a < b ? a : b };
        case SimdOp::MaxU:
            return { a > b ? a : b };
        case SimdOp::LtU:
            return { mask(a < b) };
        case SimdOp::LeU:
            return { mask(a <= b) };
        case SimdOp::GtU:
            return { mask(a > b) };
        case SimdOp::GeU:
            return { mask(a >= b) };
        case SimdOp::SelectF:
        case SimdOp::SelectI:
        case SimdOp::SelectU:
            return { as_int(m) < 0 ? a : b };
        case SimdOp::AndM:
            return { mask(ia < 0 && ib < 0) };
        case SimdOp::OrM:
            return { mask(ia < 0 || ib < 0) };
        case SimdOp::XorM:
            return { mask((ia < 0) != (ib < 0)) };
        case SimdOp::NotM:
            return { mask(ia >= 0) };
        case SimdOp::BroadcastF:
        case SimdOp::BroadcastI:
        case SimdOp::BroadcastU:
        case SimdOp::BitmaskM:
        case SimdOp::AnyM:
        case SimdOp::AllM:
            break;
        }
        return {};
    }

    // The operations whose lanes depend on their whole group of eight.
    void reference_group(SimdOp op, const uint32_t *a, std::array<Expect, 8> &out)
    {
        uint32_t bitmask = 0;
        for (uint32_t lane = 0; lane < 8; ++lane)
        {
            bitmask |= static_cast<uint32_t>(as_int(a[lane]) < 0) << lane;
        }
        uint32_t v = 0;
        switch (op)
        {
        case SimdOp::BitmaskM:
            v = bitmask;
            break;
        case SimdOp::AnyM:
            v = bitmask != 0 ? 1 : 0;
            break;
        case SimdOp::AllM:
            v = bitmask == 0xffu ? 1 : 0;
            break;
        default:
            v = a[0];
            break;
        }
        out.fill(Expect{ v, false });
    }

    bool group_op(SimdOp op)
    {
        switch (op)
        {
        case SimdOp::BroadcastF:
        case SimdOp::BroadcastI:
        case SimdOp::BroadcastU:
        case SimdOp::BitmaskM:
        case SimdOp::AnyM:
        case SimdOp::AllM:
            return true;
        default:
            return false;
        }
    }

    enum class Operands : uint8_t
    {
        Float,
        Int,
    };

    struct OpCase
    {
        SimdOp op;
        std::string_view name;
        Operands operands;
        bool shifts = false;
    };

    const std::vector<OpCase> &op_cases()
    {
        using O = Operands;
        static const std::vector<OpCase> all = {
            { SimdOp::AddF, "add f32", O::Float },
            { SimdOp::SubF, "sub f32", O::Float },
            { SimdOp::MulF, "mul f32", O::Float },
            { SimdOp::DivF, "div f32", O::Float },
            { SimdOp::MinF, "min f32", O::Float },
            { SimdOp::MaxF, "max f32", O::Float },
            { SimdOp::NegF, "neg f32", O::Float },
            { SimdOp::AbsF, "abs f32", O::Float },
            { SimdOp::FloorF, "floor f32", O::Float },
            { SimdOp::SqrtF, "sqrt f32", O::Float },
            { SimdOp::BroadcastF, "broadcast f32", O::Float },
            { SimdOp::EqF, "== f32", O::Float },
            { SimdOp::NeF, "!= f32", O::Float },
            { SimdOp::LtF, "< f32", O::Float },
            { SimdOp::LeF, "<= f32", O::Float },
            { SimdOp::GtF, "> f32", O::Float },
            { SimdOp::GeF, ">= f32", O::Float },
            { SimdOp::TruncF, "trunc_to_i32", O::Float },
            { SimdOp::RoundF, "round_to_i32", O::Float },
            { SimdOp::AsI32F, "as_i32 f32", O::Float },
            { SimdOp::AsU32F, "as_u32 f32", O::Float },
            { SimdOp::ToF32I, "to_f32", O::Int },
            { SimdOp::AsF32I, "as_f32 i32", O::Float },
            { SimdOp::AsF32U, "as_f32 u32", O::Float },
            { SimdOp::AddI, "add i32", O::Int },
            { SimdOp::SubI, "sub i32", O::Int },
            { SimdOp::MulI, "mul i32", O::Int },
            { SimdOp::AndI, "and i32", O::Int },
            { SimdOp::OrI, "or i32", O::Int },
            { SimdOp::XorI, "xor i32", O::Int },
            { SimdOp::MinI, "min i32", O::Int },
            { SimdOp::MaxI, "max i32", O::Int },
            { SimdOp::NegI, "neg i32", O::Int },
            { SimdOp::NotI, "not i32", O::Int },
            { SimdOp::AbsI, "abs i32", O::Int },
            { SimdOp::BroadcastI, "broadcast i32", O::Int },
            { SimdOp::ShlI, "<< i32", O::Int, true },
            { SimdOp::SraI, ">> i32", O::Int, true },
            { SimdOp::AsU32I, "as_u32 i32", O::Int },
            { SimdOp::AsI32U, "as_i32 u32", O::Int },
            { SimdOp::EqI, "== i32", O::Int },
            { SimdOp::NeI, "!= i32", O::Int },
            { SimdOp::LtI, "< i32", O::Int },
            { SimdOp::LeI, "<= i32", O::Int },
            { SimdOp::GtI, "> i32", O::Int },
            { SimdOp::GeI, ">= i32", O::Int },
            { SimdOp::AddU, "add u32", O::Int },
            { SimdOp::SubU, "sub u32", O::Int },
            { SimdOp::MulU, "mul u32", O::Int },
            { SimdOp::AndU, "and u32", O::Int },
            { SimdOp::OrU, "or u32", O::Int },
            { SimdOp::XorU, "xor u32", O::Int },
            { SimdOp::MinU, "min u32", O::Int },
            { SimdOp::MaxU, "max u32", O::Int },
            { SimdOp::NotU, "not u32", O::Int },
            { SimdOp::BroadcastU, "broadcast u32", O::Int },
            { SimdOp::ShlU, "<< u32", O::Int, true },
            { SimdOp::ShrU, ">> u32", O::Int, true },
            { SimdOp::EqU, "== u32", O::Int },
            { SimdOp::NeU, "!= u32", O::Int },
            { SimdOp::LtU, "< u32", O::Int },
            { SimdOp::LeU, "<= u32", O::Int },
            { SimdOp::GtU, "> u32", O::Int },
            { SimdOp::GeU, ">= u32", O::Int },
            { SimdOp::SelectF, "select f32", O::Float },
            { SimdOp::SelectI, "select i32", O::Int },
            { SimdOp::SelectU, "select u32", O::Int },
            { SimdOp::AndM, "and mask", O::Int },
            { SimdOp::OrM, "or mask", O::Int },
            { SimdOp::XorM, "xor mask", O::Int },
            { SimdOp::NotM, "not mask", O::Int },
            { SimdOp::BitmaskM, "bitmask", O::Int },
            { SimdOp::AnyM, "any", O::Int },
            { SimdOp::AllM, "all", O::Int },
            { SimdOp::LoadStoreF, "load and store f32", O::Float },
            { SimdOp::LoadStoreI, "load and store i32", O::Int },
            { SimdOp::LoadStoreU, "load and store u32", O::Int },
        };
        return all;
    }

    // `count` elements of `v` starting at `by`, wrapping around as often as needed.
    std::vector<uint32_t> rotated(const std::vector<uint32_t> &v, size_t by, size_t count)
    {
        std::vector<uint32_t> r(count);
        for (size_t i = 0; i < count; ++i)
        {
            r[i] = v[(i + by) % v.size()];
        }
        return r;
    }

    std::string hex(uint32_t v)
    {
        std::array<char, 16> text{};
        std::snprintf(text.data(), text.size(), "0x%08x", v);
        return text.data();
    }
} // namespace

TEST(simd, every_operation_matches_its_scalar_definition)
{
    const std::vector<uint32_t> floats = float_inputs();
    const std::vector<uint32_t> ints = int_inputs();
    ASSERT_EQ(floats.size() % 8, size_t{ 0 });
    ASSERT_EQ(ints.size() % 8, size_t{ 0 });
    constexpr std::array<int, 5> shifts = { 0, 1, 7, 16, 31 };
    for (const LevelOps &level : runnable_levels())
    {
        for (const OpCase &c : op_cases())
        {
            const std::vector<uint32_t> &a = c.operands == Operands::Float ? floats : ints;
            const size_t n = a.size();
            std::vector<uint32_t> out(n);
            // Pairing a with every rotation of itself covers every pair of inputs; the masks
            // come from the integers, whose signs mix within each group of eight.
            for (size_t rotation = 0; rotation < n; ++rotation)
            {
                const std::vector<uint32_t> b = rotated(a, rotation, n);
                const std::vector<uint32_t> m = rotated(ints, rotation, n);
                for (const int shift : shifts)
                {
                    if (!c.shifts && shift != 0)
                    {
                        continue;
                    }
                    level.ops->apply(c.op, m.data(), a.data(), b.data(), out.data(), n, shift);
                    for (size_t g = 0; g < n; g += 8)
                    {
                        std::array<Expect, 8> want{};
                        if (group_op(c.op))
                        {
                            reference_group(c.op, a.data() + g, want);
                        }
                        else
                        {
                            for (size_t lane = 0; lane < 8; ++lane)
                            {
                                want[lane] = reference(c.op, m[g + lane], a[g + lane], b[g + lane], shift);
                            }
                        }
                        for (size_t lane = 0; lane < 8; ++lane)
                        {
                            const uint32_t got = out[g + lane];
                            const bool ok = want[lane].any_nan ? std::isnan(as_float(got)) : got == want[lane].bits;
                            if (!ok)
                            {
                                ASSERT_FAIL(
                                    std::string(render::cpu::level_name(level.level)) + " " + std::string(c.name) +
                                    " of " + hex(a[g + lane]) + ", " + hex(b[g + lane]) + " mask " + hex(m[g + lane]) +
                                    " shift " + std::to_string(shift) + ": got " + hex(got) + ", want " +
                                    (want[lane].any_nan ? std::string("NaN") : hex(want[lane].bits))
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(simd, mask_reductions_read_every_lanes_sign_bit)
{
    // The integer inputs never fill a group of eight with one sign, so the operation table leaves
    // all() true and any() false untested. These groups hold eight lanes of one sign, or one lane
    // of the other sign at each position, and lanes that are not whole masks.
    constexpr int32_t min = std::numeric_limits<int32_t>::min();
    constexpr int32_t max = std::numeric_limits<int32_t>::max();
    const std::array<int32_t, 8> negative = { -1, min, -2, min + 1, -0x55555556, -100, -(1 << 30), -65536 };
    const std::array<int32_t, 8> non_negative = { 0, 1, max, 1 << 30, 0x55555555, 100, 0x7f800000, 65535 };
    std::vector<uint32_t> a;
    const auto add = [&a](const std::array<int32_t, 8> &group)
    {
        for (const int32_t v : group)
        {
            a.push_back(std::bit_cast<uint32_t>(v));
        }
    };
    add(negative);
    add(non_negative);
    for (size_t lane = 0; lane < 8; ++lane)
    {
        std::array<int32_t, 8> one_negative = non_negative;
        one_negative.at(lane) = negative.at(lane);
        add(one_negative);
        std::array<int32_t, 8> one_non_negative = negative;
        one_non_negative.at(lane) = non_negative.at(lane);
        add(one_non_negative);
    }
    std::vector<uint32_t> out(a.size());
    for (const LevelOps &level : runnable_levels())
    {
        for (const SimdOp op : { SimdOp::BitmaskM, SimdOp::AnyM, SimdOp::AllM })
        {
            level.ops->apply(op, a.data(), a.data(), a.data(), out.data(), a.size(), 0);
            for (size_t g = 0; g < a.size(); g += 8)
            {
                std::array<Expect, 8> want{};
                reference_group(op, a.data() + g, want);
                for (size_t lane = 0; lane < 8; ++lane)
                {
                    ASSERT_EQ(out[g + lane], want.at(lane).bits);
                }
            }
        }
    }
}

TEST(simd, gather_reads_the_indexed_elements_up_to_the_array_ends)
{
    // Exactly sized heap arrays, so a read past either end shows under a sanitizer.
    const std::vector<int32_t> index = { 0, 6, 1, 0, 5, 3, 6, 2 };
    for (const LevelOps &level : runnable_levels())
    {
        std::vector<float> floats = { -0.0f, 1.5f, -2.0f, 3.25f, 1e-40f, 1e30f, -7.0f };
        std::vector<int32_t> ints = { std::numeric_limits<int32_t>::min(), 1, -2, 3, 4, -5,
                                      std::numeric_limits<int32_t>::max() };
        std::array<float, 8> got_f{};
        std::array<int32_t, 8> got_i{};
        level.ops->gather_f32(floats.data(), index.data(), got_f.data());
        level.ops->gather_i32(ints.data(), index.data(), got_i.data());
        for (size_t lane = 0; lane < 8; ++lane)
        {
            const auto at = static_cast<size_t>(index[lane]);
            ASSERT_EQ(bits(got_f[lane]), bits(floats[at]));
            ASSERT_EQ(got_i[lane], ints[at]);
        }
    }
}

// Exactly sized heap arrays: the pair at the highest index ends at the last element.
TEST(simd, gather_pair_reads_each_index_and_the_next_up_to_the_array_ends)
{
    const std::vector<int32_t> index = { 0, 5, 1, 0, 4, 3, 5, 2 };
    for (const LevelOps &level : runnable_levels())
    {
        std::vector<float> floats = { -0.0f, 1.5f, -2.0f, 3.25f, 1e-40f, 1e30f, -7.0f };
        std::vector<int32_t> ints = { std::numeric_limits<int32_t>::min(), 1, -2, 3, 4, -5,
                                      std::numeric_limits<int32_t>::max() };
        std::array<float, 16> got_f{};
        std::array<int32_t, 16> got_i{};
        level.ops->gather_pair_f32(floats.data(), index.data(), got_f.data());
        level.ops->gather_pair_i32(ints.data(), index.data(), got_i.data());
        for (size_t lane = 0; lane < 8; ++lane)
        {
            const auto at = static_cast<size_t>(index[lane]);
            ASSERT_EQ(bits(got_f.at(lane)), bits(floats[at]));
            ASSERT_EQ(bits(got_f.at(lane + 8)), bits(floats[at + 1]));
            ASSERT_EQ(got_i.at(lane), ints[at]);
            ASSERT_EQ(got_i.at(lane + 8), ints[at + 1]);
        }
    }
}

// min, max and select pass their operands' bits through, so a NaN's payload and a zero's sign
// survive, and simd.h's `a < b ? a : b` decides which operand: a NaN in `a` or equal zeros give
// `b`. Blend, minps and maxps implement these on some levels, the compares and bitwise selects on
// others.
TEST(simd, min_max_and_select_keep_nan_and_signed_zero_operands)
{
    constexpr uint32_t nan_a = 0x7fc12345u;
    constexpr uint32_t nan_b = 0xffd00001u;
    const uint32_t zero = bits(0.0f);
    const uint32_t negative_zero = bits(-0.0f);
    const uint32_t one = bits(1.0f);
    // Lane by lane: a, b, then min and max of the pair.
    const std::array<std::array<uint32_t, 4>, 8> cases = { {
        { nan_a, one, one, one },
        { one, nan_b, nan_b, nan_b },
        { nan_a, nan_b, nan_b, nan_b },
        { zero, negative_zero, negative_zero, negative_zero },
        { negative_zero, zero, zero, zero },
        { negative_zero, one, negative_zero, one },
        { nan_b, negative_zero, negative_zero, negative_zero },
        { negative_zero, nan_a, nan_a, nan_a },
    } };
    std::array<uint32_t, 8> a{};
    std::array<uint32_t, 8> b{};
    for (size_t lane = 0; lane < 8; ++lane)
    {
        a.at(lane) = cases.at(lane)[0];
        b.at(lane) = cases.at(lane)[1];
    }
    const std::array<uint32_t, 8> mask = { ~0u, 0u, ~0u, 0u, ~0u, 0u, ~0u, 0u };
    for (const LevelOps &level : runnable_levels())
    {
        std::array<uint32_t, 8> low{};
        std::array<uint32_t, 8> high{};
        std::array<uint32_t, 8> chosen{};
        level.ops->apply(SimdOp::MinF, mask.data(), a.data(), b.data(), low.data(), 8, 0);
        level.ops->apply(SimdOp::MaxF, mask.data(), a.data(), b.data(), high.data(), 8, 0);
        level.ops->apply(SimdOp::SelectF, mask.data(), a.data(), b.data(), chosen.data(), 8, 0);
        for (size_t lane = 0; lane < 8; ++lane)
        {
            const std::string where =
                std::string(render::cpu::level_name(level.level)) + " lane " + std::to_string(lane);
            if (low.at(lane) != cases.at(lane)[2] || high.at(lane) != cases.at(lane)[3])
            {
                ASSERT_FAIL(where + ": min " + hex(low.at(lane)) + ", max " + hex(high.at(lane)));
            }
            if (chosen.at(lane) != (mask.at(lane) != 0 ? a.at(lane) : b.at(lane)))
            {
                ASSERT_FAIL(where + ": select " + hex(chosen.at(lane)));
            }
        }
    }
}

// The 24 floats start one float into their heap array, off 32-byte alignment, and end it, so a
// read past them shows under a sanitizer. NaN payloads and signed zeros pass through unchanged.
TEST(simd, load_deinterleaved3_splits_every_third_float)
{
    std::vector<float> floats(25);
    for (size_t i = 0; i < floats.size(); ++i)
    {
        floats[i] = static_cast<float>(i) - 12.5f;
    }
    floats[4] = -0.0f;
    floats[9] = std::bit_cast<float>(0x7fc12345u);
    floats[24] = std::bit_cast<float>(0xffd00001u);
    const float *p = floats.data() + 1;
    for (const LevelOps &level : runnable_levels())
    {
        std::array<float, 24> got{};
        level.ops->load_deinterleaved3(p, got.data());
        for (size_t lane = 0; lane < 8; ++lane)
        {
            for (size_t k = 0; k < 3; ++k)
            {
                ASSERT_EQ(bits(got.at((k * 8) + lane)), bits(p[(3 * lane) + k]));
            }
        }
    }
}

TEST(simd, masked_store_writes_only_the_selected_lanes)
{
    const std::array<int32_t, 8> mask = { -1, 0, std::numeric_limits<int32_t>::min(), -1, 0, 1, -1, 0x7fffffff };
    const std::array<float, 8> src_f = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
    const std::array<int32_t, 8> src_i = { 10, 20, 30, 40, 50, 60, 70, 80 };
    constexpr float sentinel_f = -99.0f;
    constexpr int32_t sentinel_i = -99;
    for (const LevelOps &level : runnable_levels())
    {
        // Lanes from an unaligned offset, with sentinels on both sides of the eight.
        std::vector<float> dst_f(11, sentinel_f);
        std::vector<int32_t> dst_i(11, sentinel_i);
        level.ops->store_masked_f32(dst_f.data() + 1, mask.data(), src_f.data());
        level.ops->store_masked_i32(dst_i.data() + 1, mask.data(), src_i.data());
        ASSERT_EQ(dst_f[0], sentinel_f);
        ASSERT_EQ(dst_i[0], sentinel_i);
        for (size_t lane = 0; lane < 8; ++lane)
        {
            ASSERT_EQ(dst_f[lane + 1], mask[lane] < 0 ? src_f[lane] : sentinel_f);
            ASSERT_EQ(dst_i[lane + 1], mask[lane] < 0 ? src_i[lane] : sentinel_i);
        }
        ASSERT_EQ(dst_f[9], sentinel_f);
        ASSERT_EQ(dst_i[10], sentinel_i);

        // The selected lanes fill an exactly sized array; the others lie past its end, where a
        // store would show under a sanitizer.
        const std::array<int32_t, 8> head = { -1, -1, -1, 0, 0, 0, 0, 0 };
        std::vector<float> tight_f(3, sentinel_f);
        std::vector<int32_t> tight_i(3, sentinel_i);
        level.ops->store_masked_f32(tight_f.data(), head.data(), src_f.data());
        level.ops->store_masked_i32(tight_i.data(), head.data(), src_i.data());
        ASSERT_TRUE((tight_f == std::vector<float>{ 1.0f, 2.0f, 3.0f }));
        ASSERT_TRUE((tight_i == std::vector<int32_t>{ 10, 20, 30 }));
    }
}

TEST(simd, global_and_shared_length_resolve_side_by_side)
{
    // src/math/dlinalg.h's global length and the shared math's length coexist in per-ISA code:
    // the namespaces keep them apart.
    for (const LevelOps &level : runnable_levels())
    {
        double global = 0.0;
        float scalar = 0.0f;
        float wide = 0.0f;
        level.ops->lengths(&global, &scalar, &wide);
        ASSERT_EQ(global, 13.0);
        ASSERT_EQ(scalar, 13.0f);
        ASSERT_EQ(wide, 13.0f);
    }
}
