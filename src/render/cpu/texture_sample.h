// Texture sampling for the CPU shading kernel, 8 lanes at a time, with the rules of the Vulkan
// specification's "Image Operations" chapter that the GPU samples with (PLAN 5.13): level of
// detail from the scale factors of the coordinate derivatives, magnification below or at level 0
// of detail, nearest or linear mip selection, its anisotropic example of N probes along the major
// axis (each a full trilinear sample here, as PLAN 5.13 states), and the wrap modes on integer
// texel coordinates. The four TexelFormats are specializations of TexelFetch.
//
// Include inside a per-ISA level namespace after simd/simd.h and shared_math.h, and after
// shading.h outside it. No include guard: each per-ISA source includes it once.

namespace texture
{
    using simd::f32x8;
    using simd::i32x8;
    using simd::m32x8;

    // Normalized coordinates (s right, t down from the top row) and their screen derivatives.
    struct Coords
    {
        f32x8 s, t;
        f32x8 ds_dx, dt_dx;
        f32x8 ds_dy, dt_dy;
    };

    inline f32x8 ceil(const f32x8 &x) noexcept
    {
        return -simd::floor(-x);
    }

    // 16-bit floats in the low halves of `bits` to float, subnormals, infinities and NaN
    // included: the exponent and mantissa shift into place and a multiply by 2^112 rebiases them.
    inline f32x8 half_to_float(const i32x8 &bits) noexcept
    {
        const i32x8 sign = (bits & 0x8000) << 16;
        const i32x8 magnitude = bits & 0x7fff;
        const i32x8 shifted = magnitude << 13;
        const f32x8 finite = simd::as_f32(shifted) * simd::as_f32(i32x8(0x77800000));
        const f32x8 special = simd::as_f32(shifted | 0x7f800000);
        const f32x8 value = simd::select(magnitude >= 0x7c00, special, finite);
        return simd::as_f32(simd::as_i32(value) | sign);
    }

    template <prep::TexelFormat Format, bool Srgb> struct TexelFetch;

    // RGBA8 through the 256-entry sRGB table (R, G and B), or divided by 255.
    template <bool Srgb> struct TexelFetch<prep::TexelFormat::RGBA8, Srgb>
    {
        static constexpr int32_t WORDS = 1;

        static wide::real4 fetch(const int32_t *words, const i32x8 &texel, const float *srgb) noexcept
        {
            const i32x8 w = simd::gather(words, texel);
            const i32x8 r = w & 0xff;
            const i32x8 g = (w >> 8) & 0xff;
            const i32x8 b = (w >> 16) & 0xff;
            const f32x8 a = simd::to_f32((w >> 24) & 0xff) * (1.0f / 255.0f);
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

        static wide::real4 fetch(const int32_t *words, const i32x8 &texel, const float * /*srgb*/) noexcept
        {
            const i32x8 first = texel * 2;
            const i32x8 rg = simd::gather(words, first);
            const i32x8 ba = simd::gather(words, first + 1);
            constexpr float scale = 1.0f / 65535.0f;
            return { simd::to_f32(rg & 0xffff) * scale, simd::to_f32((rg >> 16) & 0xffff) * scale,
                     simd::to_f32(ba & 0xffff) * scale, simd::to_f32((ba >> 16) & 0xffff) * scale };
        }
    };

    template <bool Srgb> struct TexelFetch<prep::TexelFormat::RGBA16F, Srgb>
    {
        static constexpr int32_t WORDS = 2;

        static wide::real4 fetch(const int32_t *words, const i32x8 &texel, const float * /*srgb*/) noexcept
        {
            const i32x8 first = texel * 2;
            const i32x8 rg = simd::gather(words, first);
            const i32x8 ba = simd::gather(words, first + 1);
            return { half_to_float(rg), half_to_float(rg >> 16), half_to_float(ba), half_to_float(ba >> 16) };
        }
    };

    template <bool Srgb> struct TexelFetch<prep::TexelFormat::RGBA32F, Srgb>
    {
        static constexpr int32_t WORDS = 4;

        static wide::real4 fetch(const int32_t *words, const i32x8 &texel, const float * /*srgb*/) noexcept
        {
            const i32x8 first = texel * 4;
            return { simd::as_f32(simd::gather(words, first)), simd::as_f32(simd::gather(words, first + 1)),
                     simd::as_f32(simd::gather(words, first + 2)), simd::as_f32(simd::gather(words, first + 3)) };
        }
    };

    // An integer texel coordinate held in a float, wrapped into [0, size). The floor divisions are
    // exact for |i| below 2^24; the final clamp keeps anything larger, and NaN, in the image.
    inline i32x8 wrap(prep::Wrap mode, const f32x8 &i, const f32x8 &size) noexcept
    {
        f32x8 r;
        switch (mode)
        {
        case prep::Wrap::Repeat:
            r = i - (size * simd::floor(i / size));
            break;
        case prep::Wrap::MirroredRepeat:
        {
            const f32x8 period = size + size;
            const f32x8 t = i - (period * simd::floor(i / period));
            r = simd::select(t < size, t, period - 1.0f - t);
            break;
        }
        case prep::Wrap::ClampToEdge:
            r = i;
            break;
        }
        return simd::trunc_to_i32(simd::min(simd::max(r, 0.0f), size - 1.0f));
    }

    // Every lane set when `b` holds, none otherwise.
    inline m32x8 all_lanes(bool b) noexcept
    {
        return i32x8(b ? 1 : 0) == 1;
    }

    inline wide::real4 lerp4(const wide::real4 &a, const wide::real4 &b, const f32x8 &t) noexcept
    {
        return { wide::lerp(a.x, b.x, t), wide::lerp(a.y, b.y, t), wide::lerp(a.z, b.z, t), wide::lerp(a.w, b.w, t) };
    }

    inline wide::real4 select4(const m32x8 &m, const wide::real4 &a, const wide::real4 &b) noexcept
    {
        return { simd::select(m, a.x, b.x), simd::select(m, a.y, b.y), simd::select(m, a.z, b.z),
                 simd::select(m, a.w, b.w) };
    }

    // One level per lane: bilinear where `linear` holds, nearest elsewhere (a bilinear read with
    // zero weights, so both share the code).
    template <prep::TexelFormat Format, bool Srgb>
    wide::real4 level_sample(
        const ShadeTexture &tex,
        const i32x8 &level,
        const m32x8 &linear,
        const f32x8 &s,
        const f32x8 &t,
        const float *srgb
    ) noexcept
    {
        using Fetch = TexelFetch<Format, Srgb>;
        const i32x8 width_i = simd::gather(tex.width, level);
        const f32x8 width = simd::to_f32(width_i);
        const f32x8 height = simd::to_f32(simd::gather(tex.height, level));
        const i32x8 base = simd::gather(tex.first_texel, level);
        const f32x8 half = simd::select(linear, f32x8(0.5f), f32x8(0.0f));
        const f32x8 u = (s * width) - half;
        const f32x8 v = (t * height) - half;
        const f32x8 i0 = simd::floor(u);
        const f32x8 j0 = simd::floor(v);
        const f32x8 alpha = simd::select(linear, u - i0, f32x8(0.0f));
        const f32x8 beta = simd::select(linear, v - j0, f32x8(0.0f));
        const i32x8 x0 = wrap(tex.wrap_u, i0, width);
        const i32x8 x1 = wrap(tex.wrap_u, i0 + 1.0f, width);
        const i32x8 y0 = wrap(tex.wrap_v, j0, height) * width_i;
        const i32x8 y1 = wrap(tex.wrap_v, j0 + 1.0f, height) * width_i;
        const wide::real4 t00 = Fetch::fetch(tex.words, base + y0 + x0, srgb);
        const wide::real4 t10 = Fetch::fetch(tex.words, base + y0 + x1, srgb);
        const wide::real4 t01 = Fetch::fetch(tex.words, base + y1 + x0, srgb);
        const wide::real4 t11 = Fetch::fetch(tex.words, base + y1 + x1, srgb);
        return lerp4(lerp4(t00, t10, alpha), lerp4(t01, t11, alpha), beta);
    }

    // The sample of `tex` at `c`: the anisotropic sum of N probes, each the trilinear (or nearest
    // mip) sample at the level of detail log2(rho_max / eta).
    template <prep::TexelFormat Format, bool Srgb>
    wide::real4 sample(const ShadeTexture &tex, const Coords &c, const float *srgb) noexcept
    {
        const auto base_width = static_cast<float>(tex.width[0]);
        const auto base_height = static_cast<float>(tex.height[0]);
        const f32x8 mux = c.ds_dx * base_width;
        const f32x8 mvx = c.dt_dx * base_height;
        const f32x8 muy = c.ds_dy * base_width;
        const f32x8 mvy = c.dt_dy * base_height;
        const f32x8 rho_x = simd::sqrt((mux * mux) + (mvx * mvx));
        const f32x8 rho_y = simd::sqrt((muy * muy) + (mvy * mvy));
        const f32x8 rho_max = simd::max(rho_x, rho_y);
        const f32x8 rho_min = simd::min(rho_x, rho_y);
        // A point footprint is isotropic and a line one takes the full ratio, as the
        // specification says they should.
        const f32x8 max_aniso(tex.anisotropy);
        const m32x8 has_min = rho_min > 0.0f;
        const f32x8 ratio = simd::min(rho_max / simd::select(has_min, rho_min, f32x8(1.0f)), max_aniso);
        const f32x8 eta = simd::select(has_min, ratio, simd::select(rho_max > 0.0f, max_aniso, f32x8(1.0f)));
        const i32x8 probes = simd::trunc_to_i32(ceil(eta));
        // log2(0) is -inf, which magnifies; lod_min is 0 and lod_max the last level.
        const f32x8 lambda = wide::log2(rho_max / eta);
        const auto last = static_cast<float>(tex.level_count - 1);
        const m32x8 minified = lambda > 0.0f;
        const f32x8 d = simd::min(simd::select(minified, lambda, f32x8(0.0f)), f32x8(last));
        const m32x8 filter_linear = (minified & all_lanes(tex.min == prep::Filter::Linear)) |
                                    (~minified & all_lanes(tex.mag == prep::Filter::Linear));
        i32x8 fine;
        i32x8 coarse;
        f32x8 delta(0.0f);
        if (tex.mip == prep::Filter::Nearest)
        {
            fine = simd::trunc_to_i32(ceil(d + 0.5f) - 1.0f);
            coarse = fine;
        }
        else
        {
            const f32x8 hi = simd::floor(d);
            fine = simd::trunc_to_i32(hi);
            coarse = simd::min(fine + 1, i32x8(tex.level_count - 1));
            delta = d - hi;
        }
        const m32x8 blend = delta > 0.0f;
        const bool any_blend = simd::any(blend);

        // Probes run along the axis with the larger scale factor.
        const m32x8 along_x = rho_x > rho_y;
        const f32x8 step_s = simd::select(along_x, c.ds_dx, c.ds_dy);
        const f32x8 step_t = simd::select(along_x, c.dt_dx, c.dt_dy);
        const f32x8 spacing = 1.0f / (simd::to_f32(probes) + 1.0f);
        wide::real4 sum(0.0f);
        for (int32_t i = 1; simd::any(probes >= i32x8(i)); ++i)
        {
            const f32x8 offset = (static_cast<float>(i) * spacing) - 0.5f;
            const f32x8 s = c.s + (step_s * offset);
            const f32x8 t = c.t + (step_t * offset);
            wide::real4 v = level_sample<Format, Srgb>(tex, fine, filter_linear, s, t, srgb);
            if (any_blend)
            {
                const wide::real4 w = level_sample<Format, Srgb>(tex, coarse, filter_linear, s, t, srgb);
                v = select4(blend, lerp4(v, w, delta), v);
            }
            const m32x8 active = i32x8(i) <= probes;
            sum = select4(active, wide::real4(sum.x + v.x, sum.y + v.y, sum.z + v.z, sum.w + v.w), sum);
        }
        const f32x8 count = simd::to_f32(probes);
        return { sum.x / count, sum.y / count, sum.z / count, sum.w / count };
    }
} // namespace texture
