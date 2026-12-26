#if defined(RT_TEXTURE_FOOTPRINT_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_TEXTURE_FOOTPRINT_H
#undef RT_TEXTURE_FOOTPRINT_H
#else
#define RT_TEXTURE_FOOTPRINT_H
#endif

// Which texels a filtered texture read takes, and their weights, with the rules of the Vulkan
// specification's "Image Operations" chapter that the GPU samples with: level of detail from the scale
// factors of the coordinate derivatives, magnification below or at level 0 of detail, nearest or linear
// mip selection, its anisotropic example of N probes along the major axis (each a full trilinear
// sample here), and the wrap modes. Coordinates round to 1/256 texel, and weights add up to
// simd::TEXEL_ONE. for_quads gives the filters of sample.h one bilinear sample at a time.
// Needs: data/materials.h, src/platform/compiler.h, src/prep/prepared_scene.h, <array>

#include "src/render/cpu/math/shared_math.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"        // IWYU pragma: export
#include "src/render/cpu/simd/texel.h"       // IWYU pragma: export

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

    // One mip level per lane: its size and its first texel.
    struct Level
    {
        i32v width;
        i32v height;
        i32v first;
    };

    // The levels of an image all lanes read.
    class OneImage
    {
      public:
        explicit OneImage(const ShadeTexture &image) noexcept : m_image(&image) {}

        [[nodiscard]] f32v width() const noexcept { return { static_cast<float>(m_image->width[0]) }; }
        [[nodiscard]] f32v height() const noexcept { return { static_cast<float>(m_image->height[0]) }; }
        [[nodiscard]] i32v last_level() const noexcept { return { m_image->level_count - 1 }; }
        [[nodiscard]] Level level(const i32v &k) const noexcept
        {
            // Neighboring pixels mostly share a level.
            alignas(LANE_ALIGN) std::array<int32_t, LANES> of;
            simd::store(of.data(), k);
            if (simd::all(k == i32v(of[0])))
            {
                return { i32v(m_image->width[of[0]]), i32v(m_image->height[of[0]]), i32v(m_image->first_texel[of[0]]) };
            }
            return { simd::gather(m_image->width, k), simd::gather(m_image->height, k),
                     simd::gather(m_image->first_texel, k) };
        }

      private:
        const ShadeTexture *m_image;
    };

    // The levels of an image per lane.
    class LaneImages
    {
      public:
        // `size_of(l)` is lane l's GroupSize.
        template <class SizeOf> SIMD_INLINE explicit LaneImages(const SizeOf &size_of) noexcept
        {
            alignas(LANE_ALIGN) std::array<float, LANES> widths;
            alignas(LANE_ALIGN) std::array<float, LANES> heights;
            alignas(LANE_ALIGN) std::array<int32_t, LANES> last;
            for (size_t l = 0; l < LANES; ++l)
            {
                const GroupSize &size = size_of(l);
                widths[l] = size.width;
                heights[l] = size.height;
                last[l] = size.last_level;
                m_levels[l] = size.levels;
            }
            m_width = simd::load(widths.data());
            m_height = simd::load(heights.data());
            m_last = simd::load(last.data());
        }

        [[nodiscard]] f32v width() const noexcept { return m_width; }
        [[nodiscard]] f32v height() const noexcept { return m_height; }
        [[nodiscard]] i32v last_level() const noexcept { return m_last; }
        [[nodiscard]] Level level(const i32v &k) const noexcept
        {
            alignas(LANE_ALIGN) std::array<int32_t, LANES> of;
            alignas(LANE_ALIGN) std::array<int32_t, LANES> widths;
            alignas(LANE_ALIGN) std::array<int32_t, LANES> heights;
            alignas(LANE_ALIGN) std::array<int32_t, LANES> first;
            simd::store(of.data(), k);
            for (size_t l = 0; l < LANES; ++l)
            {
                widths[l] = m_levels[l]->width[of[l]];
                heights[l] = m_levels[l]->height[of[l]];
                first[l] = m_levels[l]->first_texel[of[l]];
            }
            return { simd::load(widths.data()), simd::load(heights.data()), simd::load(first.data()) };
        }

      private:
        f32v m_width;
        f32v m_height;
        i32v m_last;
        std::array<const ShadeTexture *, LANES> m_levels;
    };

    inline f32v ceil(const f32v &x) noexcept
    {
        return -simd::floor(-x);
    }

    // The bilinear samples that make up a filtered texel.
    struct Probes
    {
        // `count` of them per lane, along the line through the coordinates with this step from its first
        // to its last end, `spacing` of it apart.
        f32v count;
        f32v step_s, step_t;
        f32v spacing;
        // Each reads `fine`, and where any lane blends also `coarse` with the weight `delta`.
        Level fine;
        Level coarse;
        f32v delta;
        bool blend;
        // Linear lanes sample around the texels' centers. Nearest ones ignore the fraction, and half a
        // unit less turns the rounding of the coordinates into a floor.
        f32v center;   // in 1/256 texel
        i32v fraction; // the bits of it that count
    };

    template <class Images>
    Probes probes_of(const prep::Sampler &sampler, const Images &images, const Coords &c) noexcept
    {
        const f32v width = images.width();
        const f32v height = images.height();
        const f32v mux = c.ds_dx * width;
        const f32v mvx = c.dt_dx * height;
        const f32v muy = c.ds_dy * width;
        const f32v mvy = c.dt_dy * height;
        // The specification's lengths of the two derivatives stand in for the axes of the footprint's
        // ellipse, which GPUs use. The two agree unless a surface tilts about a diagonal of the
        // screen, where these read up to half a level sharper or, with anisotropy, blurrier. The
        // true axes cost 7% of a textured frame.
        const f32v rho_x = simd::sqrt((mux * mux) + (mvx * mvx));
        const f32v rho_y = simd::sqrt((muy * muy) + (mvy * mvy));
        const f32v rho_max = simd::max(rho_x, rho_y);
        const f32v rho_min = simd::min(rho_x, rho_y);
        // A point footprint is isotropic and a line one takes the full ratio, as the
        // specification says they should.
        const f32v max_aniso(sampler.anisotropy);
        const m32v has_min = rho_min > 0.0f;
        const f32v ratio = simd::min(rho_max / simd::select(has_min, rho_min, f32v(1.0f)), max_aniso);
        const f32v eta = simd::select(has_min, ratio, simd::select(rho_max > 0.0f, max_aniso, f32v(1.0f)));
        Probes p;
        p.count = ceil(eta);
        p.spacing = 1.0f / (p.count + 1.0f);
        // They run along the axis with the larger scale factor.
        const m32v along_x = rho_x > rho_y;
        p.step_s = simd::select(along_x, c.ds_dx, c.ds_dy);
        p.step_t = simd::select(along_x, c.dt_dx, c.dt_dy);

        // log2(0) is -inf, which magnifies; lod_min is 0 and lod_max the last level.
        const f32v lambda = wide::log2(rho_max / eta);
        const m32v minified = lambda > 0.0f;
        const i32v last = images.last_level();
        const f32v d = simd::min(simd::select(minified, lambda, f32v(0.0f)), simd::to_f32(last));
        p.delta = f32v(0.0f);
        if (sampler.mip == prep::Filter::Nearest)
        {
            p.fine = images.level(simd::trunc_to_i32(ceil(d + 0.5f) - 1.0f));
        }
        else
        {
            const f32v whole = simd::floor(d);
            const i32v level = simd::trunc_to_i32(whole);
            p.fine = images.level(level);
            p.delta = d - whole;
            if (simd::any(p.delta > 0.0f))
            {
                p.coarse = images.level(simd::min(level + 1, last));
            }
        }
        p.blend = simd::any(p.delta > 0.0f);

        // Minified lanes take the min filter and the others the mag filter.
        const auto filter = [&](const auto &linear, const auto &nearest) SIMD_LAMBDA
        {
            return simd::select(
                minified, sampler.min == prep::Filter::Linear ? linear : nearest,
                sampler.mag == prep::Filter::Linear ? linear : nearest
            );
        };
        p.center = filter(f32v(128.0f), f32v(0.5f));
        p.fraction = filter(i32v(255), i32v(0));
        return p;
    }

    // The two texels a coordinate lies between, wrapped into an image, and how far it is past the
    // first, of 256. NaN and infinity stay in the image.
    struct Axis
    {
        i32v first;
        i32v second;
        i32v fraction;
    };

    inline Axis axis_of(prep::Wrap wrap, const f32v &s, const i32v &size, const Probes &p) noexcept
    {
        f32v at;
        switch (wrap)
        {
        case prep::Wrap::Repeat:
            at = s - simd::floor(s);
            break;
        case prep::Wrap::MirroredRepeat:
            at = simd::abs(s - (2.0f * simd::floor((s * 0.5f) + 0.5f)));
            break;
        case prep::Wrap::ClampToEdge:
            at = simd::min(simd::max(s, 0.0f), 1.0f);
            break;
        }
        const f32v scale = simd::to_f32(size) * 256.0f;
        // `at` is 0 or more, or NaN, which the minimum turns into its second operand.
        const i32v u = simd::round_to_i32(simd::min((at * scale) - p.center, scale - 1.0f));
        Axis a;
        a.first = u >> 8;
        a.fraction = u & p.fraction;
        const i32v next = a.first + 1;
        if (wrap == prep::Wrap::Repeat)
        {
            a.first = a.first + ((a.first >> 31) & size);
            a.second = simd::select(next == size, i32v(0), next);
        }
        else
        {
            // A mirrored image continues with its edge texel, as a clamped one does.
            a.first = simd::max(a.first, 0);
            a.second = simd::min(next, size - 1);
        }
        return a;
    }

    // The bilinear sample of `level` at (s, t) with weight `weight`.
    SIMD_INLINE simd::TexelQuad quad_of(
        const prep::Sampler &sampler,
        const Level &level,
        const Probes &p,
        const f32v &s,
        const f32v &t,
        const i32v &weight
    ) noexcept
    {
        const Axis x = axis_of(sampler.wrap_u, s, level.width, p);
        const Axis y = axis_of(sampler.wrap_v, t, level.height, p);
        const i32v top = level.first + (y.first * level.width);
        const i32v bottom = level.first + (y.second * level.width);
        simd::TexelQuad quad;
        quad.top = top + x.first;
        quad.bottom = bottom + x.first;
        quad.split = x.second != x.first + 1;
        quad.any_split = simd::any(quad.split);
        if (quad.any_split)
        {
            quad.top_right = top + x.second;
            quad.bottom_right = bottom + x.second;
        }
        quad.across = x.fraction;
        quad.low = simd::round_to_i32(simd::to_f32(weight) * (simd::to_f32(y.fraction) * (1.0f / 256.0f)));
        quad.high = weight - quad.low;
        return quad;
    }

    // Calls each(quad) for the bilinear samples of every lane's texel at `c`.
    template <class Images, class Each>
    RASTERMINAL_ALWAYS_INLINE void
    for_quads(const prep::Sampler &sampler, const Images &images, const Coords &c, Each each) noexcept
    {
        const Probes p = probes_of(sampler, images, c);
        const f32v share = static_cast<float>(simd::TEXEL_ONE) / p.count;
        i32v given(0);
        for (int32_t i = 1; simd::any(p.count >= f32v(static_cast<float>(i))); ++i)
        {
            const f32v number(static_cast<float>(i));
            const f32v offset = (number * p.spacing) - 0.5f;
            const f32v s = c.s + (p.step_s * offset);
            const f32v t = c.t + (p.step_t * offset);
            // Rounding the running sum keeps the total exact, and gives lanes without a probe 0.
            const i32v sum = simd::round_to_i32(simd::min(number, p.count) * share);
            const i32v weight = sum - given;
            given = sum;
            if (!p.blend)
            {
                each(quad_of(sampler, p.fine, p, s, t, weight));
                continue;
            }
            const i32v coarse = simd::round_to_i32(simd::to_f32(weight) * p.delta);
            each(quad_of(sampler, p.fine, p, s, t, weight - coarse));
            each(quad_of(sampler, p.coarse, p, s, t, coarse));
        }
    }
} // namespace texture

#endif
