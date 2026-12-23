#if defined(RT_TRANSPARENCY_BACKDROP_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_TRANSPARENCY_BACKDROP_H
#undef RT_TRANSPARENCY_BACKDROP_H
#else
#define RT_TRANSPARENCY_BACKDROP_H
#endif

// The refraction backdrop's buffer accesses on the CPU around the shared formulas of
// src/render/shaders/shared/backdrop.slang; src/render/shaders/backdrop.slang holds the GPU's,
// which take the same steps in the same order. `texels` is every level's texels in one array, two
// words each, as render::BackdropLevel places them.
// Needs: src/render/backdrop.h

#include "src/render/cpu/math/shared_math.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"        // IWYU pragma: export

struct BackdropTexel
{
    wide::real3 radiance;
    wide::real3 transmittance;
};

// The texels `at`, counted from the array's start.
inline BackdropTexel backdrop_texel(const uint32_t *texels, const simd::i32v &at) noexcept
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the gathers read the words as int32
    const auto *words = reinterpret_cast<const int32_t *>(texels);
    const simd::Pair<simd::i32v> texel = simd::gather_pair(words, at * 2);
    return { wide::rgb9e5_unpack(simd::as_u32(texel.first)), wide::unorm10x3_unpack(simd::as_u32(texel.second)) };
}

// Each lane's level k of `levels` read bilinearly at its level-0 position (x, y).
inline BackdropTexel backdrop_bilinear_at(
    const uint32_t *texels, const BackdropLevel *levels, const simd::i32v &k, const simd::f32v &x, const simd::f32v &y
) noexcept
{
    static_assert(sizeof(BackdropLevel) == 4 * sizeof(int32_t));
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the gathers read the members as int32
    const auto *members = reinterpret_cast<const int32_t *>(levels);
    const simd::Pair<simd::i32v> offset_width = simd::gather_pair(members, k * 4);
    const simd::Pair<simd::i32v> height_stride = simd::gather_pair(members, (k * 4) + 2);
    const simd::i32v width = offset_width.second;
    const simd::i32v height = height_stride.first;
    const simd::f32v scale = wide::backdrop_level_scale(simd::as_u32(k));
    const simd::f32v px = wide::backdrop_position(x, scale, simd::to_f32(width));
    const simd::f32v py = wide::backdrop_position(y, scale, simd::to_f32(height));
    const simd::f32v x0 = simd::floor(px);
    const simd::f32v y0 = simd::floor(py);
    const simd::i32v ix = simd::trunc_to_i32(x0);
    const simd::i32v iy = simd::trunc_to_i32(y0);
    const simd::i32v ix1 = simd::min(ix + 1, width - 1);
    const simd::i32v iy1 = simd::min(iy + 1, height - 1);
    const simd::i32v row0 = offset_width.first + (iy * height_stride.second);
    const simd::i32v row1 = offset_width.first + (iy1 * height_stride.second);
    const BackdropTexel c00 = backdrop_texel(texels, row0 + ix);
    const BackdropTexel c10 = backdrop_texel(texels, row0 + ix1);
    const BackdropTexel c01 = backdrop_texel(texels, row1 + ix);
    const BackdropTexel c11 = backdrop_texel(texels, row1 + ix1);
    const simd::f32v fx = px - x0;
    const simd::f32v fy = py - y0;
    return {
        wide::backdrop_bilinear(c00.radiance, c10.radiance, c01.radiance, c11.radiance, fx, fy),
        wide::backdrop_bilinear(c00.transmittance, c10.transmittance, c01.transmittance, c11.transmittance, fx, fy)
    };
}

// The backdrop at each lane's level-0 position (x, y) blurred to its level `lod`, mixed from the
// two levels backdrop_level_mix picks among levels[0] to levels[top].
inline BackdropTexel backdrop_sample(
    const uint32_t *texels,
    const BackdropLevel *levels,
    uint32_t top,
    const simd::f32v &x,
    const simd::f32v &y,
    const simd::f32v &lod
) noexcept
{
    const wide::real2 mix = wide::backdrop_level_mix(lod, simd::f32v(static_cast<float>(top)));
    const simd::i32v lower = simd::trunc_to_i32(mix.x);
    const BackdropTexel a = backdrop_bilinear_at(texels, levels, lower, x, y);
    // A share of 0 mixes to `a` whatever the upper level holds.
    if (!simd::any(mix.y > 0.0f))
    {
        return a;
    }
    const simd::i32v upper = simd::min(lower + 1, simd::i32v(static_cast<int32_t>(top)));
    const BackdropTexel b = backdrop_bilinear_at(texels, levels, upper, x, y);
    return { wide::lerp(a.radiance, b.radiance, mix.y), wide::lerp(a.transmittance, b.transmittance, mix.y) };
}

#endif
