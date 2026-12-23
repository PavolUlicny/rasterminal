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
// Needs: src/render/backdrop.h, <algorithm>, <array>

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

// Tap `i` of 4 of the tent around texel `c` of the level above: 2c - 1 + i, clamped to `size`.
inline uint32_t backdrop_tap(uint32_t c, uint32_t i, uint32_t size) noexcept
{
    return std::min(std::max((2 * c) + i, 1U) - 1, size - 1);
}

// Row y of `target`, the level above `source`, LANES texels at a time: tent_combine along each of
// the four source rows, then down the four results. `lanes` holds 0 to LANES - 1.
inline void tent_downsample_row(
    uint32_t *texels, const BackdropLevel &source, const BackdropLevel &target, uint32_t y, const simd::i32v &lanes
) noexcept
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the gathers read the words as int32
    const auto *words = reinterpret_cast<const int32_t *>(texels);
    std::array<simd::i32v, 4> rows;
    for (uint32_t r = 0; r < 4; ++r)
    {
        rows[r] = simd::i32v(static_cast<int32_t>(source.offset + (backdrop_tap(y, r, source.height) * source.stride)));
    }
    const simd::i32v last_column(static_cast<int32_t>(target.width - 1));
    const simd::i32v last_tap(static_cast<int32_t>(source.width - 1));
    uint32_t *out = texels + (2 * (size_t{ target.offset } + (size_t{ y } * target.stride)));
    for (uint32_t x = 0; x < target.width; x += simd::LANES)
    {
        // Lanes past the row's end repeat its last texel and are not stored.
        const simd::i32v column = simd::min(lanes + static_cast<int32_t>(x), last_column);
        std::array<wide::real3, 4> radiance;
        std::array<wide::real3, 4> transmittance;
        for (uint32_t r = 0; r < 4; ++r)
        {
            std::array<wide::real3, 4> row_radiance;
            std::array<wide::real3, 4> row_transmittance;
            for (uint32_t c = 0; c < 4; ++c)
            {
                const simd::i32v tap =
                    simd::min(simd::max((column * 2) + static_cast<int32_t>(c), simd::i32v(1)) - 1, last_tap);
                const simd::Pair<simd::i32v> texel = simd::gather_pair(words, (rows[r] + tap) * 2);
                row_radiance[c] = wide::rgb9e5_unpack(simd::as_u32(texel.first));
                row_transmittance[c] = wide::unorm10x3_unpack(simd::as_u32(texel.second));
            }
            radiance[r] = wide::tent_combine(row_radiance[0], row_radiance[1], row_radiance[2], row_radiance[3]);
            transmittance[r] = wide::tent_combine(
                row_transmittance[0], row_transmittance[1], row_transmittance[2], row_transmittance[3]
            );
        }
        alignas(simd::LANE_ALIGN) std::array<uint32_t, simd::LANES> radiance_words{};
        alignas(simd::LANE_ALIGN) std::array<uint32_t, simd::LANES> transmittance_words{};
        simd::store(
            radiance_words.data(),
            wide::rgb9e5_pack(wide::tent_combine(radiance[0], radiance[1], radiance[2], radiance[3]))
        );
        simd::store(
            transmittance_words.data(), wide::unorm10x3_pack(wide::tent_combine(
                                            transmittance[0], transmittance[1], transmittance[2], transmittance[3]
                                        ))
        );
        const uint32_t count = std::min(target.width - x, uint32_t{ simd::LANES });
        for (size_t i = 0; i < count; ++i)
        {
            out[2 * (x + i)] = radiance_words[i];
            out[(2 * (x + i)) + 1] = transmittance_words[i];
        }
    }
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
