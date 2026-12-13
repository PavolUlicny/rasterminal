#pragma once

// Four-lane halves on SSE2 for simd_msvc_pair.h. Where SSE2 lacks an operation (32-bit multiply,
// min, max and abs on integers, unsigned compares, floor) it is built from SSE2 ones.

namespace simd::detail
{
    using hf = __m128;
    using hi = __m128i;

    inline hf set_f(float s) noexcept
    {
        return _mm_set1_ps(s);
    }
    inline hi set_i(int32_t s) noexcept
    {
        return _mm_set1_epi32(s);
    }
    inline hf load_f(const float *p) noexcept
    {
        return _mm_loadu_ps(p);
    }
    inline hi load_i(const int32_t *p) noexcept
    {
        return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    }
    // Lane i of out[k] is p[3 i + k], from x = p[0..3], y = p[4..7] and z = p[8..11].
    inline void load3_f(const float *p, hf (&out)[3]) noexcept
    {
        const hf x = _mm_loadu_ps(p);
        const hf y = _mm_loadu_ps(p + 4);
        const hf z = _mm_loadu_ps(p + 8);
        out[0] = _mm_shuffle_ps(x, _mm_shuffle_ps(y, z, _MM_SHUFFLE(1, 0, 0, 2)), _MM_SHUFFLE(3, 0, 3, 0));
        out[1] = _mm_shuffle_ps(
            _mm_shuffle_ps(x, y, _MM_SHUFFLE(0, 0, 1, 1)), _mm_shuffle_ps(y, z, _MM_SHUFFLE(2, 2, 3, 3)),
            _MM_SHUFFLE(2, 0, 2, 0)
        );
        out[2] = _mm_shuffle_ps(_mm_shuffle_ps(x, y, _MM_SHUFFLE(1, 1, 2, 2)), z, _MM_SHUFFLE(3, 0, 2, 0));
    }
    inline void store_f(float *p, hf a) noexcept
    {
        _mm_storeu_ps(p, a);
    }
    inline void store_i(int32_t *p, hi a) noexcept
    {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(p), a);
    }

    inline hf as_f(hi a) noexcept
    {
        return _mm_castsi128_ps(a);
    }
    inline hi as_i(hf a) noexcept
    {
        return _mm_castps_si128(a);
    }
    inline hf cvt_f(hi a) noexcept
    {
        return _mm_cvtepi32_ps(a);
    }
    inline hi cvtt_i(hf a) noexcept
    {
        return _mm_cvttps_epi32(a);
    }
    inline hi cvtn_i(hf a) noexcept
    {
        return _mm_cvtps_epi32(a);
    }

    inline hi and_i(hi a, hi b) noexcept
    {
        return _mm_and_si128(a, b);
    }
    inline hi or_i(hi a, hi b) noexcept
    {
        return _mm_or_si128(a, b);
    }
    inline hi xor_i(hi a, hi b) noexcept
    {
        return _mm_xor_si128(a, b);
    }
    inline hi not_i(hi a) noexcept
    {
        return _mm_xor_si128(a, _mm_set1_epi32(-1));
    }
    inline uint32_t movemask(hi m) noexcept
    {
        return static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(m)));
    }
    // Eight-lane mask reductions over the low and the high half.
    inline uint32_t bitmask8(hi lo, hi high) noexcept
    {
        return movemask(lo) | (movemask(high) << 4);
    }
    inline bool any8(hi lo, hi high) noexcept
    {
        return movemask(or_i(lo, high)) != 0;
    }
    inline bool all8(hi lo, hi high) noexcept
    {
        return movemask(and_i(lo, high)) == 0xfu;
    }
    // a where the mask is set, else b.
    inline hi blend_i(hi m, hi a, hi b) noexcept
    {
        return _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b));
    }
    inline hf blend_f(hi m, hf a, hf b) noexcept
    {
        return as_f(blend_i(m, as_i(a), as_i(b)));
    }

    inline hf add_f(hf a, hf b) noexcept
    {
        return _mm_add_ps(a, b);
    }
    inline hf sub_f(hf a, hf b) noexcept
    {
        return _mm_sub_ps(a, b);
    }
    inline hf mul_f(hf a, hf b) noexcept
    {
        return _mm_mul_ps(a, b);
    }
    inline hf div_f(hf a, hf b) noexcept
    {
        return _mm_div_ps(a, b);
    }
    inline hf neg_f(hf a) noexcept
    {
        return _mm_xor_ps(a, _mm_set1_ps(-0.0f));
    }
    inline hi eq_f(hf a, hf b) noexcept
    {
        return as_i(_mm_cmpeq_ps(a, b));
    }
    inline hi ne_f(hf a, hf b) noexcept
    {
        return as_i(_mm_cmpneq_ps(a, b));
    }
    inline hi lt_f(hf a, hf b) noexcept
    {
        return as_i(_mm_cmplt_ps(a, b));
    }
    inline hi le_f(hf a, hf b) noexcept
    {
        return as_i(_mm_cmple_ps(a, b));
    }
    inline hi gt_f(hf a, hf b) noexcept
    {
        return as_i(_mm_cmpgt_ps(a, b));
    }
    inline hi ge_f(hf a, hf b) noexcept
    {
        return as_i(_mm_cmpge_ps(a, b));
    }
    inline hf min_f(hf a, hf b) noexcept
    {
        return _mm_min_ps(a, b);
    }
    inline hf max_f(hf a, hf b) noexcept
    {
        return _mm_max_ps(a, b);
    }
    inline hf abs_f(hf a) noexcept
    {
        return _mm_and_ps(a, as_f(_mm_set1_epi32(0x7fffffff)));
    }
    inline hf sqrt_f(hf a) noexcept
    {
        return _mm_sqrt_ps(a);
    }
    // As simd_vec.h's emulation: only magnitudes below 2^23 need rounding, and ORing in the
    // input's sign keeps -0.
    inline hf floor_f(hf a) noexcept
    {
        const hi small = lt_f(abs_f(a), set_f(8388608.0f));
        const hf t = cvt_f(cvtt_i(as_f(and_i(as_i(a), small))));
        const hf r = sub_f(t, as_f(and_i(gt_f(t, a), as_i(set_f(1.0f)))));
        const hi sign = and_i(as_i(a), set_i(std::numeric_limits<int32_t>::min()));
        return blend_f(small, as_f(or_i(as_i(r), sign)), a);
    }

    inline hi add_i(hi a, hi b) noexcept
    {
        return _mm_add_epi32(a, b);
    }
    inline hi sub_i(hi a, hi b) noexcept
    {
        return _mm_sub_epi32(a, b);
    }
    // The low 32 bits of each product: even and odd lanes through the 64-bit multiply.
    inline hi mul_i(hi a, hi b) noexcept
    {
        const hi even = _mm_mul_epu32(a, b);
        const hi odd = _mm_mul_epu32(_mm_srli_epi64(a, 32), _mm_srli_epi64(b, 32));
        return _mm_unpacklo_epi32(
            _mm_shuffle_epi32(even, _MM_SHUFFLE(0, 0, 2, 0)), _mm_shuffle_epi32(odd, _MM_SHUFFLE(0, 0, 2, 0))
        );
    }
    inline hi neg_i(hi a) noexcept
    {
        return _mm_sub_epi32(_mm_setzero_si128(), a);
    }
    inline hi shl_i(hi a, int n) noexcept
    {
        return _mm_sll_epi32(a, _mm_cvtsi32_si128(n));
    }
    inline hi sra_i(hi a, int n) noexcept
    {
        return _mm_sra_epi32(a, _mm_cvtsi32_si128(n));
    }
    inline hi srl_i(hi a, int n) noexcept
    {
        return _mm_srl_epi32(a, _mm_cvtsi32_si128(n));
    }
    inline hi eq_i(hi a, hi b) noexcept
    {
        return _mm_cmpeq_epi32(a, b);
    }
    inline hi gt_i(hi a, hi b) noexcept
    {
        return _mm_cmpgt_epi32(a, b);
    }
    // Unsigned, as a signed compare with the top bits flipped.
    inline hi gt_u(hi a, hi b) noexcept
    {
        const hi top = _mm_set1_epi32(std::numeric_limits<int32_t>::min());
        return _mm_cmpgt_epi32(_mm_xor_si128(a, top), _mm_xor_si128(b, top));
    }
    inline hi min_i(hi a, hi b) noexcept
    {
        return blend_i(gt_i(b, a), a, b);
    }
    inline hi max_i(hi a, hi b) noexcept
    {
        return blend_i(gt_i(a, b), a, b);
    }
    inline hi min_u(hi a, hi b) noexcept
    {
        return blend_i(gt_u(b, a), a, b);
    }
    inline hi max_u(hi a, hi b) noexcept
    {
        return blend_i(gt_u(a, b), a, b);
    }
    inline hi abs_i(hi a) noexcept
    {
        return blend_i(gt_i(_mm_setzero_si128(), a), neg_i(a), a);
    }
} // namespace simd::detail
