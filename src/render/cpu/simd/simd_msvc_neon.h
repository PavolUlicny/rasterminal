#pragma once

// Four-lane halves on NEON for simd_msvc_pair.h. MSVC gives every NEON vector type the one type
// __n128, so the operations have distinct names instead of overloads.

namespace simd::detail
{
    using hf = float32x4_t;
    using hi = int32x4_t;

    inline hf set_f(float s) noexcept
    {
        return vdupq_n_f32(s);
    }
    inline hi set_i(int32_t s) noexcept
    {
        return vdupq_n_s32(s);
    }
    inline hf load_f(const float *p) noexcept
    {
        return vld1q_f32(p);
    }
    inline hi load_i(const int32_t *p) noexcept
    {
        return vld1q_s32(p);
    }
    // Lane i of out[k] is p[3 i + k].
    inline void load3_f(const float *p, hf (&out)[3]) noexcept
    {
        const float32x4x3_t v = vld3q_f32(p);
        out[0] = v.val[0];
        out[1] = v.val[1];
        out[2] = v.val[2];
    }
    inline void store_f(float *p, hf a) noexcept
    {
        vst1q_f32(p, a);
    }
    inline void store_i(int32_t *p, hi a) noexcept
    {
        vst1q_s32(p, a);
    }

    inline hf as_f(hi a) noexcept
    {
        return vreinterpretq_f32_s32(a);
    }
    inline hi as_i(hf a) noexcept
    {
        return vreinterpretq_s32_f32(a);
    }
    inline hf cvt_f(hi a) noexcept
    {
        return vcvtq_f32_s32(a);
    }
    inline hi cvtt_i(hf a) noexcept
    {
        return vcvtq_s32_f32(a);
    }
    inline hi cvtn_i(hf a) noexcept
    {
        return vcvtnq_s32_f32(a);
    }

    inline hi and_i(hi a, hi b) noexcept
    {
        return vandq_s32(a, b);
    }
    inline hi or_i(hi a, hi b) noexcept
    {
        return vorrq_s32(a, b);
    }
    inline hi xor_i(hi a, hi b) noexcept
    {
        return veorq_s32(a, b);
    }
    inline hi not_i(hi a) noexcept
    {
        return vmvnq_s32(a);
    }
    // Eight-lane mask reductions over the low and the high half. For the bitmask, each lane's sign
    // bit shifts down to bit 0, then up to its lane's place, and an add across the lanes gathers
    // the bits. The places load from memory because MSVC's NEON types take no lane initializers.
    inline uint32_t bitmask8(hi lo, hi high) noexcept
    {
        static constexpr int32_t place[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        const uint32x4_t l = vshlq_u32(vshrq_n_u32(vreinterpretq_u32_s32(lo), 31), vld1q_s32(place));
        const uint32x4_t h = vshlq_u32(vshrq_n_u32(vreinterpretq_u32_s32(high), 31), vld1q_s32(place + 4));
        return vaddvq_u32(vorrq_u32(l, h));
    }
    // A lane's sign bit is set when the lane is negative, so the smallest or the largest lane
    // answers.
    inline bool any8(hi lo, hi high) noexcept
    {
        return vminvq_s32(vminq_s32(lo, high)) < 0;
    }
    inline bool all8(hi lo, hi high) noexcept
    {
        return vmaxvq_s32(vmaxq_s32(lo, high)) < 0;
    }
    // a where the mask is set, else b.
    inline hi blend_i(hi m, hi a, hi b) noexcept
    {
        return vbslq_s32(vreinterpretq_u32_s32(m), a, b);
    }
    inline hf blend_f(hi m, hf a, hf b) noexcept
    {
        return vbslq_f32(vreinterpretq_u32_s32(m), a, b);
    }

    inline hf add_f(hf a, hf b) noexcept
    {
        return vaddq_f32(a, b);
    }
    inline hf sub_f(hf a, hf b) noexcept
    {
        return vsubq_f32(a, b);
    }
    inline hf mul_f(hf a, hf b) noexcept
    {
        return vmulq_f32(a, b);
    }
    inline hf div_f(hf a, hf b) noexcept
    {
        return vdivq_f32(a, b);
    }
    inline hf neg_f(hf a) noexcept
    {
        return vnegq_f32(a);
    }
    inline hi eq_f(hf a, hf b) noexcept
    {
        return vreinterpretq_s32_u32(vceqq_f32(a, b));
    }
    inline hi ne_f(hf a, hf b) noexcept
    {
        return vmvnq_s32(eq_f(a, b));
    }
    inline hi lt_f(hf a, hf b) noexcept
    {
        return vreinterpretq_s32_u32(vcltq_f32(a, b));
    }
    inline hi le_f(hf a, hf b) noexcept
    {
        return vreinterpretq_s32_u32(vcleq_f32(a, b));
    }
    inline hi gt_f(hf a, hf b) noexcept
    {
        return vreinterpretq_s32_u32(vcgtq_f32(a, b));
    }
    inline hi ge_f(hf a, hf b) noexcept
    {
        return vreinterpretq_s32_u32(vcgeq_f32(a, b));
    }
    // vminq_f32 and vmaxq_f32 return NaN for a NaN in either input; simd.h's min and max do not.
    inline hf min_f(hf a, hf b) noexcept
    {
        return blend_f(lt_f(a, b), a, b);
    }
    inline hf max_f(hf a, hf b) noexcept
    {
        return blend_f(gt_f(a, b), a, b);
    }
    inline hf abs_f(hf a) noexcept
    {
        return vabsq_f32(a);
    }
    inline hf sqrt_f(hf a) noexcept
    {
        return vsqrtq_f32(a);
    }
    inline hf floor_f(hf a) noexcept
    {
        return vrndmq_f32(a);
    }

    inline hi add_i(hi a, hi b) noexcept
    {
        return vaddq_s32(a, b);
    }
    inline hi sub_i(hi a, hi b) noexcept
    {
        return vsubq_s32(a, b);
    }
    inline hi mul_i(hi a, hi b) noexcept
    {
        return vmulq_s32(a, b);
    }
    inline hi neg_i(hi a) noexcept
    {
        return vnegq_s32(a);
    }
    inline hi shl_i(hi a, int n) noexcept
    {
        return vshlq_s32(a, vdupq_n_s32(n));
    }
    // NEON shifts right by a negative left shift.
    inline hi sra_i(hi a, int n) noexcept
    {
        return vshlq_s32(a, vdupq_n_s32(-n));
    }
    inline hi srl_i(hi a, int n) noexcept
    {
        return vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(a), vdupq_n_s32(-n)));
    }
    inline hi eq_i(hi a, hi b) noexcept
    {
        return vreinterpretq_s32_u32(vceqq_s32(a, b));
    }
    inline hi gt_i(hi a, hi b) noexcept
    {
        return vreinterpretq_s32_u32(vcgtq_s32(a, b));
    }
    inline hi gt_u(hi a, hi b) noexcept
    {
        return vreinterpretq_s32_u32(vcgtq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)));
    }
    inline hi min_i(hi a, hi b) noexcept
    {
        return vminq_s32(a, b);
    }
    inline hi max_i(hi a, hi b) noexcept
    {
        return vmaxq_s32(a, b);
    }
    inline hi min_u(hi a, hi b) noexcept
    {
        return vreinterpretq_s32_u32(vminq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)));
    }
    inline hi max_u(hi a, hi b) noexcept
    {
        return vreinterpretq_s32_u32(vmaxq_u32(vreinterpretq_u32_s32(a), vreinterpretq_u32_s32(b)));
    }
    inline hi abs_i(hi a) noexcept
    {
        return vabsq_s32(a);
    }
} // namespace simd::detail
