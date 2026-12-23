#if defined(RT_TEXTURE_SAMPLE_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_TEXTURE_SAMPLE_H
#undef RT_TEXTURE_SAMPLE_H
#else
#define RT_TEXTURE_SAMPLE_H
#endif

// Texture sampling for the CPU shading kernel, LANES at a time, with the rules of the Vulkan
// specification's "Image Operations" chapter that the GPU samples with: level of detail from the
// scale factors of the coordinate derivatives, magnification below or at level 0 of detail, nearest
// or linear mip selection, its anisotropic example of N probes along the major axis (each a full
// trilinear sample here), and the wrap modes on integer texel coordinates. The four TexelFormats
// are specializations of TexelFetch.
// Needs: data/materials.h, src/prep/prepared_scene.h

#include "src/render/cpu/math/shared_math.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"        // IWYU pragma: export

namespace texture
{
    using simd::f32v;
    using simd::i32v;
    using simd::LANE_ALIGN;
    using simd::LANES;
    using simd::m32v;

    // Normalized coordinates (s right, t down from the top row) and their screen derivatives.
    struct Coords
    {
        f32v s, t;
        f32v ds_dx, dt_dx;
        f32v ds_dy, dt_dy;
    };

    inline f32v ceil(const f32v &x) noexcept
    {
        return -simd::floor(-x);
    }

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

    template <prep::TexelFormat Format, bool Srgb> struct TexelFetch;

    // RGBA8 through the 256-entry sRGB table (R, G and B), or divided by 255. level_sample reads
    // its words itself and decodes them here.
    template <bool Srgb> struct TexelFetch<prep::TexelFormat::RGBA8, Srgb>
    {
        static constexpr int32_t WORDS = 1;

        static wide::real4 decode(const i32v &w, const float *srgb) noexcept
        {
            const i32v r = w & 0xff;
            const i32v g = (w >> 8) & 0xff;
            const i32v b = (w >> 16) & 0xff;
            const f32v a = simd::to_f32((w >> 24) & 0xff) * (1.0f / 255.0f);
            if constexpr (Srgb)
            {
                return { simd::gather(srgb, r), simd::gather(srgb, g), simd::gather(srgb, b), a };
            }
            else
            {
                constexpr float scale = 1.0f / 255.0f;
                return { simd::to_f32(r) * scale, simd::to_f32(g) * scale, simd::to_f32(b) * scale, a };
            }
        }
    };

    template <bool Srgb> struct TexelFetch<prep::TexelFormat::RGBA16, Srgb>
    {
        static constexpr int32_t WORDS = 2;

        static wide::real4 fetch(const int32_t *words, const i32v &texel, const float * /*srgb*/) noexcept
        {
            const i32v first = texel * 2;
            const i32v rg = simd::gather(words, first);
            const i32v ba = simd::gather(words, first + 1);
            constexpr float scale = 1.0f / 65535.0f;
            return { simd::to_f32(rg & 0xffff) * scale, simd::to_f32((rg >> 16) & 0xffff) * scale,
                     simd::to_f32(ba & 0xffff) * scale, simd::to_f32((ba >> 16) & 0xffff) * scale };
        }
    };

    template <bool Srgb> struct TexelFetch<prep::TexelFormat::RGBA16F, Srgb>
    {
        static constexpr int32_t WORDS = 2;

        static wide::real4 fetch(const int32_t *words, const i32v &texel, const float * /*srgb*/) noexcept
        {
            const i32v first = texel * 2;
            const i32v rg = simd::gather(words, first);
            const i32v ba = simd::gather(words, first + 1);
            return { half_to_float(rg), half_to_float(rg >> 16), half_to_float(ba), half_to_float(ba >> 16) };
        }
    };

    template <bool Srgb> struct TexelFetch<prep::TexelFormat::RGBA32F, Srgb>
    {
        static constexpr int32_t WORDS = 4;

        static wide::real4 fetch(const int32_t *words, const i32v &texel, const float * /*srgb*/) noexcept
        {
            const i32v first = texel * 4;
            return { simd::as_f32(simd::gather(words, first)), simd::as_f32(simd::gather(words, first + 1)),
                     simd::as_f32(simd::gather(words, first + 2)), simd::as_f32(simd::gather(words, first + 3)) };
        }
    };

    // Integer texel coordinates i and i + 1, held in a float, wrapped into [0, size): the floor
    // division wraps i, and i + 1 wraps one step on from it. Both are exact while |i| + size is at most 2^24;
    // the final clamps keep anything larger, and NaN, in the image.
    struct Wrapped
    {
        i32v first, second;
    };

    inline Wrapped wrap(prep::Wrap mode, const f32v &i, const f32v &size) noexcept
    {
        f32v a;
        f32v b;
        switch (mode)
        {
        case prep::Wrap::Repeat:
            a = i - (size * simd::floor(i / size));
            b = a + 1.0f;
            b = simd::select(b >= size, b - size, b);
            break;
        case prep::Wrap::MirroredRepeat:
        {
            const f32v period = size + size;
            const f32v t = i - (period * simd::floor(i / period));
            f32v u = t + 1.0f;
            u = simd::select(u >= period, u - period, u);
            a = simd::select(t < size, t, period - 1.0f - t);
            b = simd::select(u < size, u, period - 1.0f - u);
            break;
        }
        case prep::Wrap::ClampToEdge:
            a = i;
            b = i + 1.0f;
            break;
        }
        const f32v last = size - 1.0f;
        return { simd::trunc_to_i32(simd::min(simd::max(a, 0.0f), last)),
                 simd::trunc_to_i32(simd::min(simd::max(b, 0.0f), last)) };
    }

    inline wide::real4 lerp4(const wide::real4 &a, const wide::real4 &b, const f32v &t) noexcept
    {
        return { wide::lerp(a.x, b.x, t), wide::lerp(a.y, b.y, t), wide::lerp(a.z, b.z, t), wide::lerp(a.w, b.w, t) };
    }

    inline wide::real4 select4(const m32v &m, const wide::real4 &a, const wide::real4 &b) noexcept
    {
        return { simd::select(m, a.x, b.x), simd::select(m, a.y, b.y), simd::select(m, a.z, b.z),
                 simd::select(m, a.w, b.w) };
    }

    // One mip level per lane: its size and its first texel.
    struct Level
    {
        i32v width_i;
        f32v width;
        f32v height;
        i32v base;
    };

    // Neighboring pixels mostly share a level, which then needs no gathers.
    inline Level level_of(const ShadeTexture &tex, const i32v &level) noexcept
    {
        alignas(LANE_ALIGN) int32_t lanes[LANES];
        simd::store(lanes, level);
        if (simd::all(level == i32v(lanes[0])))
        {
            const int32_t k = lanes[0];
            return { i32v(tex.width[k]), f32v(static_cast<float>(tex.width[k])),
                     f32v(static_cast<float>(tex.height[k])), i32v(tex.first_texel[k]) };
        }
        const i32v width_i = simd::gather(tex.width, level);
        return { width_i, simd::to_f32(width_i), simd::to_f32(simd::gather(tex.height, level)),
                 simd::gather(tex.first_texel, level) };
    }

    // One level per lane: bilinear where `linear` holds, nearest elsewhere (a bilinear read with
    // zero weights, so both share the code).
    template <prep::TexelFormat Format, bool Srgb>
    wide::real4 level_sample(
        const ShadeTexture &tex,
        const int32_t *words,
        const Level &level,
        const m32v &linear,
        const f32v &s,
        const f32v &t,
        const float *srgb
    ) noexcept
    {
        using Fetch = TexelFetch<Format, Srgb>;
        const f32v half = simd::select(linear, f32v(0.5f), f32v(0.0f));
        const f32v u = (s * level.width) - half;
        const f32v v = (t * level.height) - half;
        const f32v i0 = simd::floor(u);
        const f32v j0 = simd::floor(v);
        const f32v alpha = simd::select(linear, u - i0, f32v(0.0f));
        const f32v beta = simd::select(linear, v - j0, f32v(0.0f));
        const Wrapped x = wrap(tex.wrap_u, i0, level.width);
        const Wrapped y = wrap(tex.wrap_v, j0, level.height);
        const i32v y0 = level.base + (y.first * level.width_i);
        const i32v y1 = level.base + (y.second * level.width_i);
        if constexpr (Fetch::WORDS == 1)
        {
            // A row's two texels are neighbors unless the wrap splits them, so one paired read
            // takes both, and split lanes read the second again. The image's tail
            // (prep::RGBA8_TAIL_BYTES) keeps the paired read of its last texel in its texels.
            simd::Pair<i32v> top = simd::gather_pair(words, y0 + x.first);
            simd::Pair<i32v> bottom = simd::gather_pair(words, y1 + x.first);
            const m32v split = x.second != x.first + 1;
            if (simd::any(split))
            {
                top.second = simd::select(split, simd::gather(words, y0 + x.second), top.second);
                bottom.second = simd::select(split, simd::gather(words, y1 + x.second), bottom.second);
            }
            const wide::real4 t00 = Fetch::decode(top.first, srgb);
            const wide::real4 t10 = Fetch::decode(top.second, srgb);
            const wide::real4 t01 = Fetch::decode(bottom.first, srgb);
            const wide::real4 t11 = Fetch::decode(bottom.second, srgb);
            return lerp4(lerp4(t00, t10, alpha), lerp4(t01, t11, alpha), beta);
        }
        else
        {
            const wide::real4 t00 = Fetch::fetch(words, y0 + x.first, srgb);
            const wide::real4 t10 = Fetch::fetch(words, y0 + x.second, srgb);
            const wide::real4 t01 = Fetch::fetch(words, y1 + x.first, srgb);
            const wide::real4 t11 = Fetch::fetch(words, y1 + x.second, srgb);
            return lerp4(lerp4(t00, t10, alpha), lerp4(t01, t11, alpha), beta);
        }
    }

    // The sample at `c` of the image whose words are `words` and whose sampler, format and levels are
    // `tex`'s: the anisotropic sum of N probes, each the trilinear (or nearest
    // mip) sample at the level of detail log2(rho_max / eta).
    template <prep::TexelFormat Format, bool Srgb>
    wide::real4 sample(const ShadeTexture &tex, const int32_t *words, const Coords &c, const float *srgb) noexcept
    {
        const auto base_width = static_cast<float>(tex.width[0]);
        const auto base_height = static_cast<float>(tex.height[0]);
        const f32v mux = c.ds_dx * base_width;
        const f32v mvx = c.dt_dx * base_height;
        const f32v muy = c.ds_dy * base_width;
        const f32v mvy = c.dt_dy * base_height;
        const f32v rho_x = simd::sqrt((mux * mux) + (mvx * mvx));
        const f32v rho_y = simd::sqrt((muy * muy) + (mvy * mvy));
        const f32v rho_max = simd::max(rho_x, rho_y);
        const f32v rho_min = simd::min(rho_x, rho_y);
        // A point footprint is isotropic and a line one takes the full ratio, as the
        // specification says they should.
        const f32v max_aniso(tex.anisotropy);
        const m32v has_min = rho_min > 0.0f;
        const f32v ratio = simd::min(rho_max / simd::select(has_min, rho_min, f32v(1.0f)), max_aniso);
        const f32v eta = simd::select(has_min, ratio, simd::select(rho_max > 0.0f, max_aniso, f32v(1.0f)));
        const i32v probes = simd::trunc_to_i32(ceil(eta));
        // log2(0) is -inf, which magnifies; lod_min is 0 and lod_max the last level.
        const f32v lambda = wide::log2(rho_max / eta);
        const auto last = static_cast<float>(tex.level_count - 1);
        const m32v minified = lambda > 0.0f;
        const f32v d = simd::min(simd::select(minified, lambda, f32v(0.0f)), f32v(last));
        // Minified lanes take the min filter and the others the mag filter.
        m32v filter_linear = tex.min == prep::Filter::Linear ? minified : minified & ~minified;
        if (tex.mag == prep::Filter::Linear)
        {
            filter_linear = filter_linear | ~minified;
        }
        i32v fine;
        i32v coarse;
        f32v delta(0.0f);
        if (tex.mip == prep::Filter::Nearest)
        {
            fine = simd::trunc_to_i32(ceil(d + 0.5f) - 1.0f);
            coarse = fine;
        }
        else
        {
            const f32v hi = simd::floor(d);
            fine = simd::trunc_to_i32(hi);
            coarse = simd::min(fine + 1, i32v(tex.level_count - 1));
            delta = d - hi;
        }
        const m32v blend = delta > 0.0f;
        const bool any_blend = simd::any(blend);

        // Probes run along the axis with the larger scale factor.
        const m32v along_x = rho_x > rho_y;
        const f32v step_s = simd::select(along_x, c.ds_dx, c.ds_dy);
        const f32v step_t = simd::select(along_x, c.dt_dx, c.dt_dy);
        const f32v spacing = 1.0f / (simd::to_f32(probes) + 1.0f);
        const Level fine_level = level_of(tex, fine);
        const Level coarse_level = any_blend ? level_of(tex, coarse) : fine_level;
        wide::real4 sum(0.0f);
        for (int32_t i = 1; simd::any(probes >= i32v(i)); ++i)
        {
            const f32v offset = (static_cast<float>(i) * spacing) - 0.5f;
            const f32v s = c.s + (step_s * offset);
            const f32v t = c.t + (step_t * offset);
            wide::real4 v = level_sample<Format, Srgb>(tex, words, fine_level, filter_linear, s, t, srgb);
            if (any_blend)
            {
                const wide::real4 w = level_sample<Format, Srgb>(tex, words, coarse_level, filter_linear, s, t, srgb);
                v = select4(blend, lerp4(v, w, delta), v);
            }
            const m32v active = i32v(i) <= probes;
            sum = select4(active, wide::real4(sum.x + v.x, sum.y + v.y, sum.z + v.z, sum.w + v.w), sum);
        }
        const f32v count = simd::to_f32(probes);
        return { sum.x / count, sum.y / count, sum.z / count, sum.w / count };
    }

    // `sample` in the image's format. `srgb` decodes RGBA8 color through `table` first, as the GPU's
    // sRGB views do. 16-bit images read as sRGB were decoded to linear by prep.
    inline wide::real4
    sample_image(const ShadeTexture &tex, const int32_t *words, const Coords &c, bool srgb, const float *table) noexcept
    {
        switch (tex.format)
        {
        case prep::TexelFormat::RGBA8:
            return srgb ? sample<prep::TexelFormat::RGBA8, true>(tex, words, c, table)
                        : sample<prep::TexelFormat::RGBA8, false>(tex, words, c, table);
        case prep::TexelFormat::RGBA16:
            return sample<prep::TexelFormat::RGBA16, false>(tex, words, c, table);
        case prep::TexelFormat::RGBA16F:
            return sample<prep::TexelFormat::RGBA16F, false>(tex, words, c, table);
        case prep::TexelFormat::RGBA32F:
            break;
        }
        return sample<prep::TexelFormat::RGBA32F, false>(tex, words, c, table);
    }
} // namespace texture

#endif
