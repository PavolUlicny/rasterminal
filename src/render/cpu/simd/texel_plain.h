// texel.h's sums on arrays, as texel.h states them. texel.h alone includes this file, so it needs no guard.

namespace simd
{
    namespace detail
    {
        SIMD_INLINE int32_t mul15(int32_t a, int32_t b) noexcept
        {
            return ((a * b) + 16384) >> 15;
        }

        // Channel c of a sum's lanes.
        using Channels = i32v[4];

        // Calls each(c, lane, code) for the four bytes of the texel every lane has at words(lane) + at.
        template <class Words, class Each>
        SIMD_INLINE void each_byte(const Words &words, const i32v &at, const Each &each) noexcept
        {
            uint8_t bytes[LANES][4];
            for (int i = 0; i < LANES; ++i)
            {
                std::memcpy(bytes[i], words(i) + at.v[i], sizeof bytes[i]);
            }
            for (int c = 0; c < 4; ++c)
            {
                for (int i = 0; i < LANES; ++i)
                {
                    each(c, i, int32_t{ bytes[i][c] });
                }
            }
        }

        SIMD_INLINE i32v right_of(const TexelQuad &quad, const i32v &left, const i32v &right) noexcept
        {
            return quad.any_split ? select(quad.split, right, left + 1) : left + 1;
        }
    } // namespace detail

    class LinearSum
    {
      public:
        class Weights
        {
          public:
            SIMD_INLINE explicit Weights(const TexelQuad &quad) noexcept
                : m_across(quad.across - (quad.across >> 7)), m_high(quad.high), m_low(quad.low)
            {
            }

          private:
            friend LinearSum;
            i32v m_across, m_high, m_low;
        };

        SIMD_INLINE void clear() noexcept
        {
            for (i32v &channel : m_sum)
            {
                channel = i32v(0);
            }
        }

        template <class Words>
        SIMD_INLINE void add(const Words &words, const TexelQuad &quad, const Weights &weights) noexcept
        {
            row(words, quad.top, detail::right_of(quad, quad.top, quad.top_right), weights.m_across, weights.m_high);
            row(words, quad.bottom, detail::right_of(quad, quad.bottom, quad.bottom_right), weights.m_across,
                weights.m_low);
        }

        SIMD_INLINE void result(f32v (&out)[4]) const noexcept { detail::from_linear_sum(m_sum, out); }

      private:
        template <class Words>
        SIMD_INLINE void
        row(const Words &words, const i32v &left, const i32v &right, const i32v &across, const i32v &down) noexcept
        {
            detail::Channels mixed;
            detail::each_byte(
                words, left, [&](int c, int i, int32_t code) { mixed[c].v[i] = (code - 128) * (255 - across.v[i]); }
            );
            detail::each_byte(
                words, right, [&](int c, int i, int32_t code) { mixed[c].v[i] += (code - 128) * across.v[i]; }
            );
            for (int c = 0; c < 4; ++c)
            {
                m_sum[c] =
                    detail::lanes<i32v>([&](int i) { return m_sum[c].v[i] + detail::mul15(mixed[c].v[i], down.v[i]); });
            }
        }

        detail::Channels m_sum;
    };

    class SrgbSum
    {
      public:
        class Weights
        {
          public:
            SIMD_INLINE explicit Weights(const TexelQuad &quad) noexcept
                : m_high(detail::split_row(quad.high, detail::fraction_of(quad))),
                  m_low(detail::split_row(quad.low, detail::fraction_of(quad)))
            {
            }

          private:
            friend SrgbSum;
            Pair<i32v> m_high, m_low;
        };

        SIMD_INLINE void clear() noexcept
        {
            for (i32v &channel : m_sum)
            {
                channel = i32v(0);
            }
        }

        template <class Words>
        SIMD_INLINE void add(const Words &words, const TexelQuad &quad, const Weights &weights) noexcept
        {
            texel(words, quad.top, weights.m_high.first);
            texel(words, detail::right_of(quad, quad.top, quad.top_right), weights.m_high.second);
            texel(words, quad.bottom, weights.m_low.first);
            texel(words, detail::right_of(quad, quad.bottom, quad.bottom_right), weights.m_low.second);
        }

        SIMD_INLINE void result(f32v (&out)[4]) const noexcept { detail::from_srgb_sum(m_sum, out); }

      private:
        static SIMD_INLINE int32_t linear(int32_t x, bool alpha) noexcept
        {
            const int32_t curve = detail::srgb_curve(
                int32_t{ detail::SRGB_LEADING }, [x](int32_t p, int32_t c) { return detail::mul15(p, x) + c; }
            );
            const int32_t line = detail::mul15(x, alpha ? detail::ALPHA_SLOPE : detail::SRGB_SLOPE);
            return x < (alpha ? detail::ALPHA_TOE : detail::SRGB_TOE) ? line : curve;
        }
        template <class Words> SIMD_INLINE void texel(const Words &words, const i32v &at, const i32v &weight) noexcept
        {
            detail::each_byte(
                words, at, [&](int c, int i, int32_t code)
                { m_sum[c].v[i] += detail::mul15(linear((code * 257) >> 1, c == 3), weight.v[i]); }
            );
        }

        detail::Channels m_sum;
    };
} // namespace simd
