#include "tests/test.h"

#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "tests/guarded_array.h"
#include "tests/random.h"
#include "tests/render/cpu/simd_checks.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    using render::cpu::Kernels;
    using render::cpu::checks::simd_ops_at;
    using render::cpu::checks::SimdOp;
    using render::cpu::checks::SimdOps;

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

    // The ones an int32 holds, which is all a conversion may be given: past them CPUs disagree.
    std::vector<uint32_t> convertible_inputs()
    {
        std::vector<uint32_t> out = float_inputs();
        std::erase_if(out, [](uint32_t u) { return !(as_float(u) >= -0x1p31f && as_float(u) < 0x1p31f); });
        out.resize(out.size() - (out.size() % 8));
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
            return { std::bit_cast<uint32_t>(static_cast<int32_t>(std::trunc(fa))) };
        case SimdOp::RoundF:
            return { std::bit_cast<uint32_t>(static_cast<int32_t>(std::nearbyint(fa))) };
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
        Convertible,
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
            { SimdOp::TruncF, "trunc_to_i32", O::Convertible },
            { SimdOp::RoundF, "round_to_i32", O::Convertible },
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
    const std::vector<uint32_t> convertible = convertible_inputs();
    const std::vector<uint32_t> ints = int_inputs();
    ASSERT_EQ(floats.size() % 8, size_t{ 0 });
    ASSERT_EQ(ints.size() % 8, size_t{ 0 });
    constexpr std::array<int, 5> shifts = { 0, 1, 7, 16, 31 };
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const SimdOps &ops = simd_ops_at(*level);
        for (const OpCase &c : op_cases())
        {
            const std::vector<uint32_t> &a = c.operands == Operands::Float         ? floats
                                             : c.operands == Operands::Convertible ? convertible
                                                                                   : ints;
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
                    ops.apply(c.op, m.data(), a.data(), b.data(), out.data(), n, shift);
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
                                    std::string(render::cpu::level_name(*level)) + " " + std::string(c.name) + " of " +
                                    hex(a[g + lane]) + ", " + hex(b[g + lane]) + " mask " + hex(m[g + lane]) +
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
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const SimdOps &ops = simd_ops_at(*level);
        for (const SimdOp op : { SimdOp::BitmaskM, SimdOp::AnyM, SimdOp::AllM })
        {
            ops.apply(op, a.data(), a.data(), a.data(), out.data(), a.size(), 0);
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

// Both read nothing before the array or past it, at whichever end the guard lies.
TEST(simd, gathers_stay_inside_the_array)
{
    const std::array<float, 7> floats = { -0.0f, 1.5f, -2.0f, 3.25f, 1e-40f, 1e30f, -7.0f };
    const std::array<int32_t, 7> ints = { std::numeric_limits<int32_t>::min(), 1, -2, 3, 4, -5,
                                          std::numeric_limits<int32_t>::max() };
    const std::array<int32_t, 8> index = { 0, 6, 1, 0, 5, 3, 6, 2 };
    // A pair at the highest index ends at the last element.
    const std::array<int32_t, 8> pair_index = { 0, 5, 1, 0, 4, 3, 5, 2 };
    for (const Edge edge : { Edge::Start, Edge::End })
    {
        const GuardedArray<float> guarded_f(floats, edge);
        const GuardedArray<int32_t> guarded_i(ints, edge);
        for (const Kernels *level : render::cpu::available_kernels())
        {
            const SimdOps &ops = simd_ops_at(*level);
            std::array<float, 8> got_f{};
            std::array<int32_t, 8> got_i{};
            ops.gather_f32(guarded_f.data(), index.data(), got_f.data());
            ops.gather_i32(guarded_i.data(), index.data(), got_i.data());
            std::array<float, 16> pairs_f{};
            std::array<int32_t, 16> pairs_i{};
            ops.gather_pair_f32(guarded_f.data(), pair_index.data(), pairs_f.data());
            ops.gather_pair_i32(guarded_i.data(), pair_index.data(), pairs_i.data());
            for (size_t lane = 0; lane < 8; ++lane)
            {
                const auto at = static_cast<size_t>(index.at(lane));
                ASSERT_EQ(bits(got_f.at(lane)), bits(floats.at(at)));
                ASSERT_EQ(got_i.at(lane), ints.at(at));
                const auto pair = static_cast<size_t>(pair_index.at(lane));
                ASSERT_EQ(bits(pairs_f.at(lane)), bits(floats.at(pair)));
                ASSERT_EQ(bits(pairs_f.at(lane + 8)), bits(floats.at(pair + 1)));
                ASSERT_EQ(pairs_i.at(lane), ints.at(pair));
                ASSERT_EQ(pairs_i.at(lane + 8), ints.at(pair + 1));
            }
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
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const SimdOps &ops = simd_ops_at(*level);
        std::array<uint32_t, 8> low{};
        std::array<uint32_t, 8> high{};
        std::array<uint32_t, 8> chosen{};
        ops.apply(SimdOp::MinF, mask.data(), a.data(), b.data(), low.data(), 8, 0);
        ops.apply(SimdOp::MaxF, mask.data(), a.data(), b.data(), high.data(), 8, 0);
        ops.apply(SimdOp::SelectF, mask.data(), a.data(), b.data(), chosen.data(), 8, 0);
        for (size_t lane = 0; lane < 8; ++lane)
        {
            const std::string where = std::string(render::cpu::level_name(*level)) + " lane " + std::to_string(lane);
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

// NaN payloads and signed zeros pass through unchanged.
TEST(simd, load_deinterleaved3_splits_every_third_float)
{
    std::array<float, 24> floats{};
    for (size_t i = 0; i < floats.size(); ++i)
    {
        floats.at(i) = static_cast<float>(i) - 11.5f;
    }
    floats[3] = -0.0f;
    floats[8] = std::bit_cast<float>(0x7fc12345u);
    floats[23] = std::bit_cast<float>(0xffd00001u);
    for (const Edge edge : { Edge::Start, Edge::End })
    {
        const GuardedArray<float> guarded(floats, edge);
        for (const Kernels *level : render::cpu::available_kernels())
        {
            const SimdOps &ops = simd_ops_at(*level);
            std::array<float, 24> got{};
            ops.load_deinterleaved3(guarded.data(), got.data());
            for (size_t lane = 0; lane < 8; ++lane)
            {
                for (size_t k = 0; k < 3; ++k)
                {
                    ASSERT_EQ(bits(got.at((k * 8) + lane)), bits(floats.at((3 * lane) + k)));
                }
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
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const SimdOps &ops = simd_ops_at(*level);
        // Lanes from an unaligned offset, with sentinels on both sides of the eight.
        std::vector<float> dst_f(11, sentinel_f);
        std::vector<int32_t> dst_i(11, sentinel_i);
        ops.store_masked_f32(dst_f.data() + 1, mask.data(), src_f.data());
        ops.store_masked_i32(dst_i.data() + 1, mask.data(), src_i.data());
        ASSERT_EQ(dst_f[0], sentinel_f);
        ASSERT_EQ(dst_i[0], sentinel_i);
        for (size_t lane = 0; lane < 8; ++lane)
        {
            ASSERT_EQ(dst_f[lane + 1], mask[lane] < 0 ? src_f[lane] : sentinel_f);
            ASSERT_EQ(dst_i[lane + 1], mask[lane] < 0 ? src_i[lane] : sentinel_i);
        }
        ASSERT_EQ(dst_f[9], sentinel_f);
        ASSERT_EQ(dst_i[10], sentinel_i);

        // The selected lanes fill the array; the others lie past its end.
        const std::array<int32_t, 8> head = { -1, -1, -1, 0, 0, 0, 0, 0 };
        const GuardedArray<float> tight_f(std::array{ sentinel_f, sentinel_f, sentinel_f }, Edge::End);
        const GuardedArray<int32_t> tight_i(std::array{ sentinel_i, sentinel_i, sentinel_i }, Edge::End);
        ops.store_masked_f32(tight_f.data(), head.data(), src_f.data());
        ops.store_masked_i32(tight_i.data(), head.data(), src_i.data());
        ASSERT_TRUE(std::ranges::equal(tight_f.values(), std::array{ 1.0f, 2.0f, 3.0f }));
        ASSERT_TRUE(std::ranges::equal(tight_i.values(), std::array{ 10, 20, 30 }));
    }
}

// Rows at guards on both sides, so a level that reads or writes past one faults.
TEST(simd, rows_move_between_memory_and_lanes)
{
    std::array<float, 32> floats{};
    std::array<int32_t, 16> ints{};
    std::array<uint32_t, 64> columns{};
    for (size_t i = 0; i < floats.size(); ++i)
    {
        floats.at(i) = static_cast<float>(i) - 11.5f;
    }
    floats[5] = -0.0f;
    floats[18] = std::bit_cast<float>(0x7fc12345u);
    std::array<float, 24> threes{};
    std::ranges::copy_n(floats.begin(), 24, threes.begin());
    std::array<float, 16> pairs{};
    std::ranges::copy_n(floats.begin() + 4, 16, pairs.begin());
    std::iota(ints.begin(), ints.end(), -7);
    std::iota(columns.begin(), columns.end(), 0x89abcdefu);
    // Lanes take their rows in any order.
    constexpr std::array<size_t, 8> order = { 3, 0, 7, 1, 6, 2, 5, 4 };
    for (const Edge edge : { Edge::Start, Edge::End })
    {
        const GuardedArray<float> guarded_f(floats, edge);
        const GuardedArray<float> guarded_3(threes, edge);
        const GuardedArray<float> guarded_2(pairs, edge);
        const GuardedArray<int32_t> guarded_i(ints, edge);
        for (const Kernels *level : render::cpu::available_kernels())
        {
            const SimdOps &ops = simd_ops_at(*level);
            const GuardedArray<uint32_t> stored(std::array<uint32_t, 64>{}, edge);
            std::array<const float *, 8> rows_f{};
            std::array<const float *, 8> rows_3{};
            std::array<const float *, 8> rows_2{};
            std::array<const int32_t *, 8> rows_i{};
            std::array<uint32_t *, 8> rows_u{};
            for (size_t lane = 0; lane < 8; ++lane)
            {
                rows_f.at(lane) = guarded_f.data() + (4 * order.at(lane));
                rows_3.at(lane) = guarded_3.data() + (3 * order.at(lane));
                rows_2.at(lane) = guarded_2.data() + (2 * order.at(lane));
                rows_i.at(lane) = guarded_i.data() + (2 * order.at(lane));
                rows_u.at(lane) = stored.data() + (8 * order.at(lane));
            }
            std::array<float, 32> got_f{};
            std::array<float, 24> got_3{};
            std::array<float, 16> got_2{};
            std::array<int32_t, 16> got_i{};
            ops.load_rows4(rows_f.data(), got_f.data());
            ops.load_rows3(rows_3.data(), got_3.data());
            ops.load_pairs_f32(rows_2.data(), got_2.data());
            ops.load_pairs(rows_i.data(), got_i.data());
            ops.store_rows8(rows_u.data(), columns.data());
            for (size_t lane = 0; lane < 8; ++lane)
            {
                for (size_t c = 0; c < 4; ++c)
                {
                    ASSERT_EQ(bits(got_f.at((8 * c) + lane)), bits(floats.at((4 * order.at(lane)) + c)));
                }
                for (size_t c = 0; c < 3; ++c)
                {
                    ASSERT_EQ(bits(got_3.at((8 * c) + lane)), bits(threes.at((3 * order.at(lane)) + c)));
                }
                for (size_t c = 0; c < 2; ++c)
                {
                    ASSERT_EQ(got_i.at((8 * c) + lane), ints.at((2 * order.at(lane)) + c));
                    ASSERT_EQ(bits(got_2.at((8 * c) + lane)), bits(pairs.at((2 * order.at(lane)) + c)));
                }
                for (size_t c = 0; c < 8; ++c)
                {
                    ASSERT_EQ(stored.values()[(8 * order.at(lane)) + c], columns.at((8 * c) + lane));
                }
            }
        }
    }
}

// NaN payloads and signed zeros pass through unchanged.
// The lefts and the rights add up apart, in the order of the rows, and then together. The last row ends
// two floats after its triples, where the process may not read on.
TEST(simd, sum_triples_weighs_two_texels_of_each_row)
{
    constexpr size_t rows = 4;
    std::array<float, 32> texels{};
    std::array<float, rows * 8> left{};
    std::array<float, rows * 8> right{};
    for (size_t i = 0; i < texels.size(); ++i)
    {
        texels.at(i) = 0.1f + std::sqrt(static_cast<float>(i));
        left.at(i) = 1.0f / (3.0f + static_cast<float>(i));
        right.at(i) = 1.0f / (50.0f - static_cast<float>(i));
    }
    const GuardedArray<float> guarded(texels, Edge::End);
    std::array<const float *, rows * 8> at{};
    for (size_t i = 0; i < at.size(); ++i)
    {
        at.at(i) = guarded.data() + ((i * 7) % 25);
    }
    for (const Kernels *level : render::cpu::available_kernels())
    {
        for (size_t count = 1; count <= rows; ++count)
        {
            std::array<float, 24> got{};
            simd_ops_at(*level).sum_triples(at.data(), left.data(), right.data(), static_cast<int>(count), got.data());
            for (size_t lane = 0; lane < 8; ++lane)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    // volatile keeps -ffast-math from reordering the sums.
                    volatile float lefts = 0.0f;
                    volatile float rights = 0.0f;
                    for (size_t n = 0; n < count; ++n)
                    {
                        const size_t i = (n * 8) + lane;
                        const volatile float l = texels.at(((i * 7) % 25) + c) * left.at(i);
                        const volatile float r = texels.at(((i * 7) % 25) + c + 3) * right.at(i);
                        lefts = lefts + l;
                        rights = rights + r;
                    }
                    ASSERT_EQ(bits(got.at((c * 8) + lane)), bits(lefts + rights));
                }
            }
        }
    }
}

TEST(simd, load_interleaved2_splits_every_second_value)
{
    std::array<float, 16> floats{};
    std::array<int32_t, 16> ints{};
    for (size_t i = 0; i < floats.size(); ++i)
    {
        floats.at(i) = static_cast<float>(i) - 7.5f;
        ints.at(i) = static_cast<int32_t>(i * 0x11111111u);
    }
    floats[3] = -0.0f;
    floats[6] = std::bit_cast<float>(0x7fc12345u);
    floats[15] = std::bit_cast<float>(0xffd00001u);
    for (const Edge edge : { Edge::Start, Edge::End })
    {
        const GuardedArray<float> guarded_f(floats, edge);
        const GuardedArray<int32_t> guarded_i(ints, edge);
        for (const Kernels *level : render::cpu::available_kernels())
        {
            const SimdOps &ops = simd_ops_at(*level);
            std::array<float, 16> got_f{};
            std::array<int32_t, 16> got_i{};
            ops.load_interleaved2_f32(guarded_f.data(), got_f.data());
            ops.load_interleaved2_i32(guarded_i.data(), got_i.data());
            for (size_t lane = 0; lane < 8; ++lane)
            {
                for (size_t k = 0; k < 2; ++k)
                {
                    ASSERT_EQ(bits(got_f.at((k * 8) + lane)), bits(floats.at((2 * lane) + k)));
                    ASSERT_EQ(got_i.at((k * 8) + lane), ints.at((2 * lane) + k));
                }
            }
        }
    }
}

TEST(simd, interleaved_and_packed_pairs)
{
    const std::array<int32_t, 8> a = { 0, 1, 65535, 0, 300, 32768, 7, 65535 };
    const std::array<int32_t, 8> b = { 0, 65535, 0, 1, 40000, 32767, 8, 65535 };
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const SimdOps &ops = simd_ops_at(*level);
        const GuardedArray<int32_t> pairs(std::array<int32_t, 16>{}, Edge::End);
        std::array<int32_t, 8> packed{};
        ops.store_interleaved2(pairs.data(), a.data(), b.data());
        ops.pack16(a.data(), b.data(), packed.data());
        for (size_t lane = 0; lane < 8; ++lane)
        {
            ASSERT_EQ(pairs.values()[2 * lane], a.at(lane));
            ASSERT_EQ(pairs.values()[(2 * lane) + 1], b.at(lane));
            const auto pair = std::bit_cast<std::array<uint16_t, 2>>(packed.at(lane));
            ASSERT_EQ(static_cast<int32_t>(pair[0]), a.at(lane));
            ASSERT_EQ(static_cast<int32_t>(pair[1]), b.at(lane));
        }
    }
}

TEST(simd, products_and_values_of_16_bit_pairs)
{
    const auto pairs = [](const std::array<std::array<int16_t, 2>, 8> &values)
    {
        std::array<int32_t, 8> out{};
        std::ranges::transform(
            values, out.begin(), [](const std::array<int16_t, 2> &v) { return std::bit_cast<int32_t>(v); }
        );
        return out;
    };
    const std::array<std::array<int16_t, 2>, 8> a = { { { 0, 0 },
                                                        { 32767, 32767 },
                                                        { -32768, 32767 },
                                                        { 1, -1 },
                                                        { -32768, -1 },
                                                        { 255, 128 },
                                                        { 300, 7 },
                                                        { -5, 9 } } };
    const std::array<std::array<int16_t, 2>, 8> b = { { { 5, 6 },
                                                        { 32767, 32767 },
                                                        { 32767, -32768 },
                                                        { 1, 1 },
                                                        { 1, -32768 },
                                                        { 128, -255 },
                                                        { -7, 300 },
                                                        { 0, -9 } } };
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const SimdOps &ops = simd_ops_at(*level);
        std::array<int32_t, 8> products{};
        std::array<int32_t, 16> values{};
        ops.dot16(pairs(a).data(), pairs(b).data(), products.data());
        ops.unpack16(pairs(a).data(), values.data());
        for (size_t lane = 0; lane < 8; ++lane)
        {
            ASSERT_EQ(products.at(lane), (a.at(lane)[0] * b.at(lane)[0]) + (a.at(lane)[1] * b.at(lane)[1]));
            ASSERT_EQ(values.at(lane), int32_t{ static_cast<uint16_t>(a.at(lane)[0]) });
            ASSERT_EQ(values.at(lane + 8), int32_t{ static_cast<uint16_t>(a.at(lane)[1]) });
        }
    }
}

namespace
{
    // What texel.h's sums give for lane `lane` and channel `c`, by its formulas in whole numbers.
    struct TexelReference
    {
        int64_t linear = 0;  // LinearSum's sum
        double srgb = 0.0;   // in exact linear values
        int64_t channel = 0; // ChannelSum's sum

        TexelReference(const render::cpu::checks::TexelQuads &quads, size_t lane, size_t c)
        {
            const auto rounded = [](double x) { return static_cast<int64_t>(std::nearbyint(x)); };
            const auto code = [&quads, c](int32_t word)
            { return int64_t{ std::bit_cast<std::array<uint8_t, 4>>(quads.words[word]).at(c) }; };
            const auto decoded = [c](int64_t value)
            {
                const double x = static_cast<double>(value) / 255.0;
                return c == 3 ? x : (x <= 0.04045 ? x / 12.92 : std::pow((x + 0.055) / 1.055, 2.4));
            };
            for (size_t k = 0; k < quads.count; ++k)
            {
                const int64_t across = quads.across[k].at(lane);
                const int64_t of_255 = across - (across >= 128 ? 1 : 0);
                for (size_t row = 0; row < 2; ++row)
                {
                    const int64_t weight = quads.weight[k].at(row).at(lane);
                    const int64_t left = code(quads.left[k].at(row).at(lane));
                    const int64_t right = code(quads.right[k].at(row).at(lane));
                    linear += (((((left - 128) * (255 - of_255)) + ((right - 128) * of_255)) * weight) + 16384) >> 15;
                    const int64_t right_weight = rounded(static_cast<double>(weight * across) / 256.0);
                    channel += (left * (weight - right_weight)) + (right * right_weight);
                    srgb += ((decoded(left) * static_cast<double>(weight - right_weight)) +
                             (decoded(right) * static_cast<double>(right_weight))) /
                            32767.0;
                }
            }
        }
    };
} // namespace

// Codes at their ends with full weights reach the ends of the 16-bit sums. The words end at a page the
// process may not read, right after the last texel's neighbor.
TEST(simd, texel_sums)
{
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same texels every run
    std::mt19937 random(5);
    constexpr uint32_t texels = 40;
    const auto below = [&random](uint32_t end) { return static_cast<int32_t>(random_below(random, end)); };
    for (int32_t round = 0; round < 600; ++round)
    {
        std::array<std::array<uint8_t, 4>, texels> image{};
        for (std::array<uint8_t, 4> &texel : image)
        {
            for (uint8_t &code : texel)
            {
                // Rounds of black, of white, of both and of any code.
                const std::array<int32_t, 4> kinds = { 0, 255, 255 * below(2), below(256) };
                code = static_cast<uint8_t>(kinds.at(static_cast<size_t>(round % 4)));
            }
        }
        const GuardedArray<int32_t> words(std::bit_cast<std::array<int32_t, texels>>(image), Edge::End);
        // Two levels of up to 8 probes.
        constexpr size_t most = 16;
        const auto count = size_t{ 1 } + random_below(random, most);
        std::array<std::array<std::array<int32_t, 8>, 2>, most> left{};
        std::array<std::array<std::array<int32_t, 8>, 2>, most> right{};
        std::array<std::array<std::array<int32_t, 8>, 2>, most> weight{};
        std::array<std::array<int32_t, 8>, most> across{};
        for (size_t lane = 0; lane < 8; ++lane)
        {
            int32_t rest = 32767;
            for (size_t k = 0; k < count; ++k)
            {
                // Lanes that split: none, one or any.
                const bool split =
                    round % 3 == 1 ? lane == static_cast<size_t>(round % 8) : round % 3 == 2 && below(2) == 0;
                for (size_t row = 0; row < 2; ++row)
                {
                    left.at(k).at(row).at(lane) = below(texels - 1);
                    right.at(k).at(row).at(lane) = split ? below(texels - 1) : left.at(k).at(row).at(lane) + 1;
                }
                across.at(k).at(lane) = below(8) == 0 ? 0 : below(256);
                // Half of them with weights alike, as the probes of a filter are.
                const auto left_over = static_cast<uint32_t>(rest);
                const int32_t all = k + 1 == count  ? rest
                                    : lane % 2 == 0 ? rest / static_cast<int32_t>(count - k)
                                                    : below(left_over + 1);
                rest -= all;
                const int32_t low = below(8) == 0 ? all : below(static_cast<uint32_t>(all) + 1);
                weight.at(k).at(0).at(lane) = all - low;
                weight.at(k).at(1).at(lane) = low;
            }
        }
        const render::cpu::checks::TexelQuads quads{ .words = words.data(),
                                                     .count = count,
                                                     .left = left.data(),
                                                     .right = right.data(),
                                                     .across = across.data(),
                                                     .weight = weight.data() };
        render::cpu::checks::TexelSums first;
        const auto levels = render::cpu::available_kernels();
        for (const Kernels *level : levels)
        {
            render::cpu::checks::TexelSums got;
            simd_ops_at(*level).texel_sums(quads, got);
            if (level == levels.front())
            {
                first = got;
            }
            for (size_t c = 0; c < 4; ++c)
            {
                for (size_t lane = 0; lane < 8; ++lane)
                {
                    const TexelReference want(quads, lane, c);
                    const auto linear = static_cast<double>(got.linear.at(c).at(lane));
                    const auto srgb = static_cast<double>(got.srgb.at(c).at(lane));
                    const auto channel = static_cast<double>(got.channel.at(c).at(lane));
                    // A unit of LinearSum's sum is 2e-5.
                    ASSERT_NEAR(
                        linear,
                        std::clamp(
                            (static_cast<double>(want.linear) * 32768.0 / (32767.0 * 65025.0)) + (128.0 / 255.0), 0.0,
                            1.0
                        ),
                        1e-6
                    );
                    ASSERT_NEAR(channel, static_cast<double>(want.channel) / (255.0 * 32767.0), 2e-7);
                    // The polynomial's error alone, and that of a float.
                    ASSERT_NEAR(srgb, want.srgb, (0.015 / 255.0) + 1.2e-7);
                    ASSERT_EQ(bits(got.linear.at(c).at(lane)), bits(first.linear.at(c).at(lane)));
                    ASSERT_EQ(bits(got.srgb.at(c).at(lane)), bits(first.srgb.at(c).at(lane)));
                    ASSERT_EQ(bits(got.channel.at(c).at(lane)), bits(first.channel.at(c).at(lane)));
                    ASSERT_TRUE(linear >= 0.0 && linear <= 1.0 && srgb >= 0.0 && srgb <= 1.0);
                    if (round % 4 < 2)
                    {
                        // A black or white image stays exactly so, but for LinearSum's rounded rows.
                        const auto flat = static_cast<double>(round % 4);
                        ASSERT_EQ(srgb, flat);
                        ASSERT_EQ(channel, flat);
                    }
                }
            }
        }
    }
}

TEST(simd, compressed_store_keeps_the_selected_lanes_in_order)
{
    const std::array<uint32_t, 8> a = { 10, 0xffffffffu, 30, 40, 0, 60, 0x80000000u, 80 };
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const SimdOps &ops = simd_ops_at(*level);
        for (uint32_t selected = 0; selected < 256; ++selected)
        {
            std::array<int32_t, 8> mask{};
            std::vector<uint32_t> want;
            for (size_t lane = 0; lane < 8; ++lane)
            {
                if (((selected >> lane) & 1U) != 0)
                {
                    mask.at(lane) = -1;
                    want.push_back(a.at(lane));
                }
            }
            // It may write all of the eight, and nothing past them.
            const GuardedArray<uint32_t> out(std::array<uint32_t, 8>{}, Edge::End);
            ops.store_compressed(out.data(), mask.data(), a.data());
            ASSERT_TRUE(std::ranges::equal(out.values().first(want.size()), want));
        }
    }
}

TEST(simd, compressed_floats_expand_to_the_lanes_they_came_from)
{
    const std::array<float, 8> a = { 1.0f, -0.0f, 3.0f, std::bit_cast<float>(0x7fc12345u), 5.0f, 6.0f, 7.0f, 8.0f };
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const SimdOps &ops = simd_ops_at(*level);
        for (uint32_t selected = 0; selected < 256; ++selected)
        {
            const GuardedArray<float> packed(std::array<float, 8>{}, Edge::End);
            ops.store_compressed_f32(packed.data(), selected, a.data());
            std::array<float, 8> expanded{};
            expanded.fill(-1.0f);
            ops.load_expanded(packed.data(), selected, expanded.data());
            size_t at = 0;
            for (size_t lane = 0; lane < 8; ++lane)
            {
                const bool on = ((selected >> lane) & 1U) != 0;
                ASSERT_EQ(bits(expanded.at(lane)), on ? bits(a.at(lane)) : 0U);
                if (on)
                {
                    ASSERT_EQ(bits(packed.values()[at++]), bits(a.at(lane)));
                }
            }
        }
    }
}

// Sums, products and quotients of these need more than a float's 24 bits before they round.
TEST(simd, doubles_match_their_scalar_definition)
{
    const std::array<int32_t, 8> a = {
        0, 16777217, -16777219, 3, -1, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(), 5
    };
    const std::array<float, 8> b = { -0.0f, 1e-3f,         0.33333334f, 3.0f, std::numeric_limits<float>::quiet_NaN(),
                                     1.1f,  2147483648.0f, -1e-30f };
    for (const Kernels *level : render::cpu::available_kernels())
    {
        render::cpu::checks::F64Results got{};
        simd_ops_at(*level).doubles(a.data(), b.data(), got);
        for (size_t lane = 0; lane < 8; ++lane)
        {
            const double x = a.at(lane);
            const auto y = static_cast<double>(b.at(lane));
            const std::string where = std::string(render::cpu::level_name(*level)) + " lane " + std::to_string(lane);
            const auto same = [&where](const char *what, float value, double want)
            {
                if (bits(value) != bits(static_cast<float>(want)) && !(std::isnan(value) && std::isnan(want)))
                {
                    ASSERT_FAIL(where + ' ' + what + ": " + hex(bits(value)));
                }
            };
            same("conversion", got.converted_a[lane], x);
            same("sum", got.sum[lane], (x + y) - x);
            same("product", got.product[lane], x * y);
            same("quotient", got.quotient[lane], x / y);
            same("max", got.larger[lane], x > y ? x : y);
            same("max swapped", got.larger_swapped[lane], y > x ? y : x);
            same("abs", got.magnitude[lane], std::fabs(y));
            ASSERT_EQ(got.less[lane], x < y ? -1 : 0);
            ASSERT_EQ(got.equal[lane], x == y ? -1 : 0);
        }
    }
}

TEST(simd, global_and_shared_length_resolve_side_by_side)
{
    // src/math/dlinalg.h's global length and the shared math's length coexist in per-ISA code:
    // the namespaces keep them apart.
    for (const Kernels *level : render::cpu::available_kernels())
    {
        const SimdOps &ops = simd_ops_at(*level);
        double global = 0.0;
        float scalar = 0.0f;
        float wide = 0.0f;
        ops.lengths(&global, &scalar, &wide);
        ASSERT_EQ(global, 13.0);
        ASSERT_EQ(scalar, 13.0f);
        ASSERT_EQ(wide, 13.0f);
    }
}
