#if defined(RT_SIMD_TEXEL_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SIMD_TEXEL_H
#undef RT_SIMD_TEXEL_H
#else
#define RT_SIMD_TEXEL_H
#endif

// Weighted sums of RGBA8 texels in 16-bit integers. A sum adds up the bilinear samples that make up
// one filtered texel per lane, whose weights add up to TEXEL_ONE.
//
// Each sum has add(words, quad), or add(words, quad, weights), where words(l) is the image of lane l
// as 32-bit words, one per texel with the bytes R, G, B and A in memory, and result(). add reads the
// word after the left texel of each row, whether or not that is the right texel. LinearSum and SrgbSum
// are unset until clear().
//
// Every implementation gives the same bits. With l and r the bytes of a row's texels and mul15(a, b) the
// product a b / 2^15, rounded with halves up:
// - LinearSum takes all four bytes. A row adds mul15((l - 128) (255 - f) + (r - 128) f, its weight),
//   where f is `across` in 255ths, across - (across >= 128). They fit a byte, for up to 1/514 texel
//   of error.
// - SrgbSum decodes R, G and B from sRGB, with a polynomial whose error is below 0.015 / 255. Alpha is
//   linear, within 0.01 / 255. A texel adds mul15(the linear value, its weight).
// - ChannelSum takes one byte and adds its exact product with each texel's weight.

#include "src/render/cpu/simd/simd.h" // IWYU pragma: export

namespace simd
{
    inline constexpr int32_t TEXEL_ONE = 32767;

    // One bilinear sample per lane, as indices of words and as weights.
    struct TexelQuad
    {
        // The left texels of the two rows, and the right ones, which are set only when any_split.
        i32v top;
        i32v bottom;
        i32v top_right;
        i32v bottom_right;
        // The lanes whose right texels are not the next words, where a row wraps or ends.
        m32v split;
        bool any_split = false;
        i32v across; // the right texels' part of 256
        // The rows' weights, at least 0 each and at most TEXEL_ONE together.
        i32v high;
        i32v low;
    };

    namespace detail
    {
        // `row` split between its left and its right texel.
        SIMD_INLINE Pair<i32v> split_row(const i32v &row, const f32v &across) noexcept
        {
            const i32v right = round_to_i32(to_f32(row) * across);
            return { row - right, right };
        }
        SIMD_INLINE f32v fraction_of(const TexelQuad &quad) noexcept
        {
            return to_f32(quad.across) * (1.0f / 256.0f);
        }

        // sRGB decoding of x = code / 255 in 32767ths. Below the toe it is a line, whose slope is in
        // 2^15ths, and from there a polynomial of degree 5 in Horner's form: `p` starts as the leading
        // coefficient, and step(p, c) is mul15(p, x) + c. Alpha takes the line up to its last code.
        inline constexpr int16_t SRGB_TOE = 1350;
        inline constexpr int16_t SRGB_SLOPE = 2536;
        inline constexpr int16_t ALPHA_TOE = 32767;
        inline constexpr int16_t ALPHA_SLOPE = 32767;
        inline constexpr int16_t SRGB_LEADING = 1913;
        template <class V, class Step> SIMD_INLINE V srgb_curve(const V &p, const Step &step) noexcept
        {
            // Fitted to the 256 codes, with white exact and the mean error near 0.
            return step(step(step(step(step(p, -7794), 19947), 17683), 987), 33);
        }

        // The channels in [0, 1] from the sums LinearSum and SrgbSum keep.
        SIMD_INLINE void from_linear_sum(const i32v (&sum)[4], f32v (&out)[4]) noexcept
        {
            constexpr float one = TEXEL_ONE;
            for (int c = 0; c < 4; ++c)
            {
                // Rounding every row can leave [0, 1] by a few units.
                const f32v value = (to_f32(sum[c]) * (32768.0f / (one * 255.0f * 255.0f))) + (128.0f / 255.0f);
                out[c] = min(max(value, 0.0f), 1.0f);
            }
        }
        SIMD_INLINE void from_srgb_sum(const i32v (&sum)[4], f32v (&out)[4]) noexcept
        {
            constexpr float one = TEXEL_ONE;
            for (int c = 0; c < 4; ++c)
            {
                // A weight above half loses a unit to the 2^15 of its product, so white sums to
                // TEXEL_ONE or a unit less.
                out[c] = min(to_f32(sum[c]) * (32768.0f / (one * one)), 1.0f);
            }
        }
    } // namespace detail

    // One of the texels' four bytes, in [0, 1].
    class ChannelSum
    {
      public:
        // `channel` counts the bytes in memory.
        SIMD_INLINE explicit ChannelSum(int channel) noexcept
            : m_sum(0), m_shift(std::endian::native == std::endian::little ? 8 * channel : 24 - (8 * channel))
        {
        }

        template <class Words> SIMD_INLINE void add(const Words &words, const TexelQuad &quad) noexcept
        {
            const f32v across = detail::fraction_of(quad);
            m_sum = m_sum + row(words, quad, quad.top, quad.top_right, detail::split_row(quad.high, across)) +
                    row(words, quad, quad.bottom, quad.bottom_right, detail::split_row(quad.low, across));
        }

        [[nodiscard]] SIMD_INLINE f32v result() const noexcept
        {
            constexpr float scale = 1.0f / (255.0f * TEXEL_ONE);
            static_assert(255.0f * TEXEL_ONE * scale == 1.0f);
            return to_f32(m_sum) * scale;
        }

      private:
        template <class Words>
        [[nodiscard]] SIMD_INLINE i32v
        row(const Words &words, const TexelQuad &quad, const i32v &left, const i32v &right, const Pair<i32v> &weight
        ) const noexcept
        {
            Pair<i32v> two = pairs(words, left);
            if (quad.any_split)
            {
                two.second = select(quad.split, pairs(words, select(quad.split, right, left)).first, two.second);
            }
            const i32v codes = ((two.first >> m_shift) & 255) | (((two.second >> m_shift) & 255) << 16);
            return dot16(codes, weight.first | (weight.second << 16));
        }
        template <class Words> static SIMD_INLINE Pair<i32v> pairs(const Words &words, const i32v &index) noexcept
        {
            alignas(LANE_ALIGN) int32_t at[LANES];
            store(at, index);
            return load_pairs([&](int l) SIMD_LAMBDA { return words(l) + at[l]; });
        }

        i32v m_sum;
        int m_shift;
    };
} // namespace simd

#if SIMD_PLAIN
#include "src/render/cpu/simd/texel_plain.h" // IWYU pragma: export
#else
#include "src/render/cpu/simd/texel_hwy.h" // IWYU pragma: export
#endif

#endif
