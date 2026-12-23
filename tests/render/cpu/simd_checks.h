#pragma once

// The SIMD operations of each compiled CPU level, exposed lane by lane so test_simd.cpp can
// compare them with scalar references. simd_checks_isa.cpp defines one table per level.

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    struct Kernels;
}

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

    // What the f64v operations give for a and b, as floats and masks of all ones or all zeros.
    struct F64Results
    {
        float converted_a[8];
        float sum[8]; // of a and b, less a
        float product[8];
        float quotient[8]; // of a and b
        float larger[8];
        float larger_swapped[8]; // of b and a
        float magnitude[8];      // of b
        int32_t less[8];         // a < b
        int32_t equal[8];
    };

    // Eight lanes of simd::TexelQuad over one image, one bilinear sample of `count`.
    struct TexelQuads
    {
        const int32_t *words = nullptr;
        size_t count = 0;
        // Per sample and then per lane, as TexelQuad names them; `right` holds the top and bottom rows'
        // right texels and `left` their left ones.
        const std::array<std::array<int32_t, 8>, 2> *left = nullptr;
        const std::array<std::array<int32_t, 8>, 2> *right = nullptr;
        const std::array<int32_t, 8> *across = nullptr;
        const std::array<std::array<int32_t, 8>, 2> *weight = nullptr; // high and low
    };
    // By channel and lane.
    struct TexelSums
    {
        std::array<std::array<float, 8>, 4> linear{};
        std::array<std::array<float, 8>, 4> srgb{};
        std::array<std::array<float, 8>, 4> channel{};
    };

    struct SimdOps
    {
        // out[i] = op(m[i], a[i], b[i]) for `count` lanes, a multiple of 8. The pointers need no
        // alignment.
        void (*apply)(
            SimdOp op, const uint32_t *m, const uint32_t *a, const uint32_t *b, uint32_t *out, size_t count, int shift
        ) noexcept = nullptr;
        // Eight lanes: out[i] = base[index[i]].
        void (*gather_f32)(const float *base, const int32_t *index, float *out) noexcept = nullptr;
        void (*gather_i32)(const int32_t *base, const int32_t *index, int32_t *out) noexcept = nullptr;
        // Eight lanes: out[i] = base[index[i]] and out[i + 8] = base[index[i] + 1].
        void (*gather_pair_f32)(const float *base, const int32_t *index, float *out) noexcept = nullptr;
        void (*gather_pair_i32)(const int32_t *base, const int32_t *index, int32_t *out) noexcept = nullptr;
        // Eight lanes: dst[i] = src[i] where mask[i] < 0.
        void (*store_masked_f32)(float *dst, const int32_t *mask, const float *src) noexcept = nullptr;
        void (*store_masked_i32)(int32_t *dst, const int32_t *mask, const int32_t *src) noexcept = nullptr;
        // Lane i of out, out + 8 and out + 16 is p[3 i], p[3 i + 1] and p[3 i + 2].
        void (*load_deinterleaved3)(const float *p, float *out) noexcept = nullptr;
        // Lane i of out + 8 c is rows[i][c].
        void (*load_rows3)(const float *const *rows, float *out) noexcept = nullptr;
        void (*load_rows4)(const float *const *rows, float *out) noexcept = nullptr;
        // sum_triples of `count` rows of eight lanes each, with a weight per lane and row.
        void (*sum_triples)(
            const float *const *rows, const float *left, const float *right, int count, float *out
        ) noexcept = nullptr;
        // Lane i of out and out + 8 is rows[i][0] and rows[i][1].
        void (*load_pairs)(const int32_t *const *rows, int32_t *out) noexcept = nullptr;
        void (*load_pairs_f32)(const float *const *rows, float *out) noexcept = nullptr;
        // rows[i][c] = columns[8 c + i] for c below 8.
        void (*store_rows8)(uint32_t *const *rows, const uint32_t *columns) noexcept = nullptr;
        // Lane i of out and out + 8 is p[2 i] and p[2 i + 1].
        void (*load_interleaved2_f32)(const float *p, float *out) noexcept = nullptr;
        void (*load_interleaved2_i32)(const int32_t *p, int32_t *out) noexcept = nullptr;
        // out[2 i] = a[i] and out[2 i + 1] = b[i].
        void (*store_interleaved2)(int32_t *out, const int32_t *a, const int32_t *b) noexcept = nullptr;
        // The lanes of `a` where mask[i] < 0, in order from out on.
        void (*store_compressed)(uint32_t *out, const int32_t *mask, const uint32_t *a) noexcept = nullptr;
        // The lanes of `a` that `bits` selects, in order from out on, and back from p on, through
        // lanes_of.
        void (*store_compressed_f32)(float *out, uint32_t bits, const float *a) noexcept = nullptr;
        void (*load_expanded)(const float *p, uint32_t bits, float *out) noexcept = nullptr;
        // out[i] = a[i] and b[i] as the 16-bit pair {a, b} in memory.
        void (*pack16)(const int32_t *a, const int32_t *b, int32_t *out) noexcept = nullptr;
        // unpack16 of what pack16 gave; out + 8 takes the second values.
        void (*unpack16)(const int32_t *pairs, int32_t *out) noexcept = nullptr;
        void (*dot16)(const int32_t *a, const int32_t *b, int32_t *out) noexcept = nullptr;
        // LinearSum, SrgbSum and the four ChannelSums of the quads.
        void (*texel_sums)(const TexelQuads &quads, TexelSums &out) noexcept = nullptr;
        // f64v on eight lanes made from the int32_t a and the float b.
        void (*doubles)(const int32_t *a, const float *b, F64Results &out) noexcept = nullptr;
        // The length of (3, 4, 12) through the global double ::length of src/math/dlinalg.h and
        // through the shared math's scalar and wide length, called from the same namespace.
        void (*lengths)(double *global, float *shared_scalar, float *shared_wide) noexcept = nullptr;
    };

    // The operations at the level `kernels` belongs to, one of available_kernels().
    [[nodiscard]] const SimdOps &simd_ops_at(const Kernels &kernels);
} // namespace render::cpu::checks
