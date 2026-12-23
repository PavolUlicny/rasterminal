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
// Needs: src/render/backdrop.h, <algorithm>

#include "src/render/cpu/math/shared_math.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"        // IWYU pragma: export

struct BackdropTexel
{
    scalar::real3 radiance;
    scalar::real3 transmittance;
};

inline BackdropTexel backdrop_texel(const uint32_t *texels, const BackdropLevel &level, uint32_t x, uint32_t y) noexcept
{
    const size_t i = 2 * (size_t{ level.offset } + (size_t{ y } * level.stride) + x);
    return { scalar::rgb9e5_unpack(texels[i]), scalar::unorm10x3_unpack(texels[i + 1]) };
}

// Level `k`, laid out as `level`, read bilinearly at level-0 position (x, y).
inline BackdropTexel
backdrop_bilinear_at(const uint32_t *texels, const BackdropLevel &level, uint32_t k, float x, float y) noexcept
{
    const float scale = scalar::backdrop_level_scale(k);
    const float px = scalar::backdrop_position(x, scale, static_cast<float>(level.width));
    const float py = scalar::backdrop_position(y, scale, static_cast<float>(level.height));
    const float x0 = scalar::floor(px);
    const float y0 = scalar::floor(py);
    const auto ix = static_cast<uint32_t>(x0);
    const auto iy = static_cast<uint32_t>(y0);
    const uint32_t ix1 = std::min(ix + 1, level.width - 1);
    const uint32_t iy1 = std::min(iy + 1, level.height - 1);
    const BackdropTexel c00 = backdrop_texel(texels, level, ix, iy);
    const BackdropTexel c10 = backdrop_texel(texels, level, ix1, iy);
    const BackdropTexel c01 = backdrop_texel(texels, level, ix, iy1);
    const BackdropTexel c11 = backdrop_texel(texels, level, ix1, iy1);
    const float fx = px - x0;
    const float fy = py - y0;
    return {
        scalar::backdrop_bilinear(c00.radiance, c10.radiance, c01.radiance, c11.radiance, fx, fy),
        scalar::backdrop_bilinear(c00.transmittance, c10.transmittance, c01.transmittance, c11.transmittance, fx, fy)
    };
}

// The backdrop at level-0 position (x, y) blurred to level `lod`, mixed from the two levels
// backdrop_level_mix picks among levels[0] to levels[top].
inline BackdropTexel
backdrop_sample(const uint32_t *texels, const BackdropLevel *levels, uint32_t top, float x, float y, float lod) noexcept
{
    const scalar::real2 mix = scalar::backdrop_level_mix(lod, static_cast<float>(top));
    const auto lower = static_cast<uint32_t>(mix.x);
    const uint32_t upper = std::min(lower + 1, top);
    const BackdropTexel a = backdrop_bilinear_at(texels, levels[lower], lower, x, y);
    const BackdropTexel b = backdrop_bilinear_at(texels, levels[upper], upper, x, y);
    return { scalar::lerp(a.radiance, b.radiance, mix.y), scalar::lerp(a.transmittance, b.transmittance, mix.y) };
}

#endif
