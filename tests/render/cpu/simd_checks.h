#pragma once

// The SIMD operations of each compiled CPU level, exposed lane by lane so test_simd.cpp can
// compare them with scalar references. simd_checks_isa.cpp defines one table per level.

#include "src/render/cpu/isa.h"

#include <cstddef>
#include <cstdint>

namespace render::cpu::checks
{
    // Operands and results are 32-bit patterns, read as the type the operation takes. A mask
    // operand is lane-wise `m < 0` of an i32 pattern; a mask result is all ones or all zeros.
    enum class SimdOp : uint8_t
    {
        // f32, f32 -> f32
        AddF,
        SubF,
        MulF,
        DivF,
        MinF,
        MaxF,
        // f32 -> f32; a broadcast fills each group of eight lanes with the group's first.
        NegF,
        AbsF,
        FloorF,
        SqrtF,
        BroadcastF,
        // f32, f32 -> mask
        EqF,
        NeF,
        LtF,
        LeF,
        GtF,
        GeF,
        // f32 -> i32 or u32
        TruncF,
        RoundF,
        AsI32F,
        AsU32F,
        // i32 or u32 -> f32
        ToF32I,
        AsF32I,
        AsF32U,
        // i32, i32 -> i32
        AddI,
        SubI,
        MulI,
        AndI,
        OrI,
        XorI,
        MinI,
        MaxI,
        // i32 -> i32; the shifts take the call's shift count.
        NegI,
        NotI,
        AbsI,
        BroadcastI,
        ShlI,
        SraI,
        AsU32I,
        AsI32U,
        // i32, i32 -> mask
        EqI,
        NeI,
        LtI,
        LeI,
        GtI,
        GeI,
        // u32, u32 -> u32
        AddU,
        SubU,
        MulU,
        AndU,
        OrU,
        XorU,
        MinU,
        MaxU,
        // u32 -> u32
        NotU,
        BroadcastU,
        ShlU,
        ShrU,
        // u32, u32 -> mask
        EqU,
        NeU,
        LtU,
        LeU,
        GtU,
        GeU,
        // mask, a, b -> select(mask, a, b)
        SelectF,
        SelectI,
        SelectU,
        // mask, mask -> mask
        AndM,
        OrM,
        XorM,
        NotM,
        // mask -> every lane of the group of eight holds the reduction
        BitmaskM,
        AnyM,
        AllM,
        // f32, i32 or u32 through an aligned load and an aligned store
        LoadStoreF,
        LoadStoreI,
        LoadStoreU,
    };

    struct SimdOps
    {
        // out[i] = op(m[i], a[i], b[i]) for `count` lanes, a multiple of 8. The pointers need no
        // alignment.
        void(RASTERMINAL_KERNEL_CALL *apply)(
            SimdOp op, const uint32_t *m, const uint32_t *a, const uint32_t *b, uint32_t *out, size_t count, int shift
        ) noexcept = nullptr;
        // Eight lanes: out[i] = base[index[i]].
        void(RASTERMINAL_KERNEL_CALL *gather_f32)(const float *base, const int32_t *index, float *out) noexcept =
            nullptr;
        void(RASTERMINAL_KERNEL_CALL *gather_i32)(const int32_t *base, const int32_t *index, int32_t *out) noexcept =
            nullptr;
        // Eight lanes: out[i] = base[index[i]] and out[i + 8] = base[index[i] + 1].
        void(RASTERMINAL_KERNEL_CALL *gather_pair_f32)(const float *base, const int32_t *index, float *out) noexcept =
            nullptr;
        void(RASTERMINAL_KERNEL_CALL *gather_pair_i32)(
            const int32_t *base, const int32_t *index, int32_t *out
        ) noexcept = nullptr;
        // Eight lanes: dst[i] = src[i] where mask[i] < 0.
        void(RASTERMINAL_KERNEL_CALL *store_masked_f32)(float *dst, const int32_t *mask, const float *src) noexcept =
            nullptr;
        void(RASTERMINAL_KERNEL_CALL *store_masked_i32)(
            int32_t *dst, const int32_t *mask, const int32_t *src
        ) noexcept = nullptr;
        // Lane i of out, out + 8 and out + 16 is p[3 i], p[3 i + 1] and p[3 i + 2].
        void(RASTERMINAL_KERNEL_CALL *load_deinterleaved3)(const float *p, float *out) noexcept = nullptr;
        // The length of (3, 4, 12) through the global double ::length of src/math/dlinalg.h and
        // through the shared math's scalar and wide length, called from the same namespace.
        void(RASTERMINAL_KERNEL_CALL *lengths)(double *global, float *shared_scalar, float *shared_wide) noexcept =
            nullptr;
    };
} // namespace render::cpu::checks

namespace render::cpu::baseline
{
    extern const checks::SimdOps simd_ops;
}
namespace render::cpu::avx2
{
    extern const checks::SimdOps simd_ops;
}
namespace render::cpu::neon
{
    extern const checks::SimdOps simd_ops;
}
namespace render::cpu::native
{
    extern const checks::SimdOps simd_ops;
}
