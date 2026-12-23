#if defined(RT_TEXTURE_HALF_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_TEXTURE_HALF_H
#undef RT_TEXTURE_HALF_H
#else
#define RT_TEXTURE_HALF_H
#endif

// 16-bit floats, which textures and environments store.

#include "src/render/cpu/simd/simd.h" // IWYU pragma: export

namespace texture
{
    using simd::f32v;
    using simd::i32v;

    // 16-bit floats in the low halves of `bits` to float, subnormals, infinities and NaN
    // included: the exponent and mantissa shift into place and a multiply by 2^112 rebiases them.
    inline f32v half_to_float(const i32v &bits) noexcept
    {
        const i32v sign = (bits & 0x8000) << 16;
        const i32v magnitude = bits & 0x7fff;
        const i32v shifted = magnitude << 13;
        const f32v finite = simd::as_f32(shifted) * simd::as_f32(i32v(0x77800000));
        const f32v special = simd::as_f32(shifted | 0x7f800000);
        const f32v value = simd::select(magnitude >= 0x7c00, special, finite);
        return simd::as_f32(simd::as_i32(value) | sign);
    }
} // namespace texture

#endif
