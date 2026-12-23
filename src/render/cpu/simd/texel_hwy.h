// texel.h's sums on Highway's vectors. texel.h alone includes this file, so it needs no guard.
//
// A sum keeps the 16-bit channels of a lane together, 64 bits per lane, as a texel pair is loaded. A part
// (hwy.h) then takes two vectors: `even` holds lanes 0 and 2 of every block of 4, and `odd` lanes 1 and 3,
// which interleave into rows of lanes. The classes name their alignment for Microsoft's std::array, as
// i32v does.

namespace simd
{
    namespace detail
    {
        using D16 = hn::Repartition<int16_t, DI>;
        using D8 = hn::Repartition<uint8_t, DI>;
        inline constexpr D16 d16;
        inline constexpr D8 d8;
        using V16 = hn::Vec<D16>;

        struct LanePairs
        {
            V16 even;
            V16 odd;
        };

        SIMD_INLINE V16 mul15(const V16 &a, const V16 &b) noexcept
        {
#if HWY_TARGET == HWY_SSE2
            // SSE2 lacks the instruction, and Highway's substitute widens every product to 32 bits.
            const hn::RebindToUnsigned<D16> unsigned16;
            const auto rest = hn::ShiftRight<14>(hn::BitCast(unsigned16, hn::Mul(a, b)));
            const auto carry = hn::BitCast(d16, hn::AverageRound(rest, hn::Zero(unsigned16)));
            return hn::Add(hn::ShiftLeft<1>(hn::MulHigh(a, b)), carry);
#else
            return hn::MulFixedPoint15(a, b);
#endif
        }

        // A 32-bit lane of part k twice, in its lane's 64 bits.
        SIMD_INLINE LanePairs doubled(const i32v &lanes, int k) noexcept
        {
            return { hn::BitCast(d16, hn::DupEven(lanes.v[k])), hn::BitCast(d16, hn::DupOdd(lanes.v[k])) };
        }

        // Two words from at(l) on in the 64 bits of each lane l of the part whose first lane is `first`.
        template <class At> SIMD_INLINE LanePairs word_pairs(const At &at, int first) noexcept
        {
            const auto vector = [&](int l) SIMD_LAMBDA
            {
                if constexpr (PART_LANES == 4)
                {
                    return hn::BitCast(d16, two_pairs(at(l), at(l + 2)));
                }
                else
                {
                    return hn::BitCast(
                        d16, hn::Combine(di, two_pairs(at(l + 4), at(l + 6)), two_pairs(at(l), at(l + 2)))
                    );
                }
            };
            return { vector(first), vector(first + 1) };
        }

        // The texels of a row, the left one before the right one.
        template <class Words>
        SIMD_INLINE Parts<LanePairs>
        texel_pairs(const Words &words, const TexelQuad &quad, const i32v &left, const i32v &right) noexcept
        {
            alignas(LANE_ALIGN) int32_t at[LANES];
            store(at, left);
            const auto next = [&](int l) SIMD_LAMBDA { return words(l) + at[l]; };
            Parts<LanePairs> texels = each([&](int k) SIMD_LAMBDA { return word_pairs(next, k * PART_LANES); });
            if (quad.any_split)
            {
                store(at, select(quad.split, right, left));
                const Parts<LanePairs> moved =
                    each([&](int k) SIMD_LAMBDA { return word_pairs(next, k * PART_LANES); });
                for (int k = 0; k < PARTS; ++k)
                {
                    const auto merged = [&](const V16 &kept, const V16 &other, const auto &split) SIMD_LAMBDA
                    {
                        const VI both = hn::InterleaveEven(di, hn::BitCast(di, kept), hn::BitCast(di, other));
                        return hn::BitCast(d16, hn::IfVecThenElse(split, both, hn::BitCast(di, kept)));
                    };
                    const VI split = hn::VecFromMask(di, quad.split.v[k]);
                    texels[k] = { merged(texels[k].even, moved[k].even, hn::DupEven(split)),
                                  merged(texels[k].odd, moved[k].odd, hn::DupOdd(split)) };
                }
            }
            return texels;
        }

        // The four channels of every lane.
        SIMD_INLINE void channels(const Parts<LanePairs> &sum, i32v (&out)[4]) noexcept
        {
            for (int k = 0; k < PARTS; ++k)
            {
                const VI even = hn::BitCast(di, sum[k].even);
                const VI odd = hn::BitCast(di, sum[k].odd);
                const V16 first = hn::BitCast(d16, hn::InterleaveEven(di, even, odd));
                const V16 second = hn::BitCast(d16, hn::InterleaveOdd(di, even, odd));
                out[0].v[k] = hn::PromoteEvenTo(di, first);
                out[1].v[k] = hn::PromoteOddTo(di, first);
                out[2].v[k] = hn::PromoteEvenTo(di, second);
                out[3].v[k] = hn::PromoteOddTo(di, second);
            }
        }

        SIMD_INLINE i32v halves(const i32v &a) noexcept
        {
            return a | (a << 16);
        }
    } // namespace detail

    class alignas(detail::V16) LinearSum
    {
      public:
        // Shared by the sums over one quad.
        class Weights
        {
          public:
            SIMD_INLINE explicit Weights(const TexelQuad &quad) noexcept
            {
                const i32v right = quad.across - (quad.across >> 7);
                const i32v left = 255 - right;
                // The left weight comes first in memory.
                const bool little = std::endian::native == std::endian::little;
                const i32v bytes = detail::halves(little ? left | (right << 8) : right | (left << 8));
                const i32v high = detail::halves(quad.high);
                const i32v low = detail::halves(quad.low);
                m_across = detail::each([&](int k) SIMD_LAMBDA { return detail::doubled(bytes, k); });
                m_high = detail::each([&](int k) SIMD_LAMBDA { return detail::doubled(high, k); });
                m_low = detail::each([&](int k) SIMD_LAMBDA { return detail::doubled(low, k); });
            }

          private:
            friend LinearSum;
            detail::Parts<detail::LanePairs> m_across, m_high, m_low;
        };

        SIMD_INLINE void clear() noexcept
        {
            for (int k = 0; k < detail::PARTS; ++k)
            {
                m_sum[k] = { hn::Zero(detail::d16), hn::Zero(detail::d16) };
            }
        }

        template <class Words>
        SIMD_INLINE void add(const Words &words, const TexelQuad &quad, const Weights &weights) noexcept
        {
            row(detail::texel_pairs(words, quad, quad.top, quad.top_right), weights.m_across, weights.m_high);
            row(detail::texel_pairs(words, quad, quad.bottom, quad.bottom_right), weights.m_across, weights.m_low);
        }

        SIMD_INLINE void result(f32v (&out)[4]) const noexcept
        {
            i32v sum[4];
            detail::channels(m_sum, sum);
            detail::from_linear_sum(sum, out);
        }

      private:
        using Pairs = detail::Parts<detail::LanePairs>;

        SIMD_INLINE void row(const Pairs &texels, const Pairs &across, const Pairs &down) noexcept
        {
            for (int k = 0; k < detail::PARTS; ++k)
            {
                m_sum[k].even = hn::Add(m_sum[k].even, weighted(texels[k].even, across[k].even, down[k].even));
                m_sum[k].odd = hn::Add(m_sum[k].odd, weighted(texels[k].odd, across[k].odd, down[k].odd));
            }
        }
        static SIMD_INLINE detail::V16
        weighted(const detail::V16 &texels, const detail::V16 &across, const detail::V16 &down) noexcept
        {
            using detail::d8;
            const hn::RebindToSigned<detail::D8> signed8;
            const auto centered = hn::Xor(hn::BitCast(d8, texels), hn::Set(d8, uint8_t{ 0x80 }));
#if HWY_TARGET == HWY_SSE2
            // SSE2 has no byte shuffle, and Highway's substitute moves one byte at a time.
            const auto right = hn::ShiftRightBytes<4>(d8, centered);
            const auto by_channel =
                detail::low_pairs(hn::InterleaveLower(d8, centered, right), hn::InterleaveUpper(d8, centered, right));
#else
            const auto order = hn::Dup128VecFromValues(d8, 0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
            const auto by_channel = hn::TableLookupBytes(centered, order);
#endif
            return detail::mul15(
                hn::SatWidenMulPairwiseAdd(detail::d16, hn::BitCast(d8, across), hn::BitCast(signed8, by_channel)), down
            );
        }

        Pairs m_sum;
    };

    class alignas(detail::V16) SrgbSum
    {
      public:
        // Shared by the sums over one quad.
        class Weights
        {
          public:
            SIMD_INLINE explicit Weights(const TexelQuad &quad) noexcept
            {
                const f32v across = detail::fraction_of(quad);
                spread(detail::split_row(quad.high, across), m_high);
                spread(detail::split_row(quad.low, across), m_low);
            }

          private:
            friend SrgbSum;
            // Vector l holds the weights of lane l of each block, the left texel's four times and then the
            // right one's.
            using Rows = detail::V16[detail::PARTS][4];

            static SIMD_INLINE void spread(const Pair<i32v> &weight, Rows &out) noexcept
            {
                const i32v left = detail::halves(weight.first);
                const i32v right = detail::halves(weight.second);
                for (int k = 0; k < detail::PARTS; ++k)
                {
                    const detail::LanePairs l = detail::doubled(left, k);
                    const detail::LanePairs r = detail::doubled(right, k);
                    out[k][0] = detail::low_pairs(l.even, r.even);
                    out[k][1] = detail::low_pairs(l.odd, r.odd);
                    out[k][2] = detail::high_pairs(l.even, r.even);
                    out[k][3] = detail::high_pairs(l.odd, r.odd);
                }
            }

            Rows m_high;
            Rows m_low;
        };

        SIMD_INLINE void clear() noexcept
        {
            for (auto &part : m_sum)
            {
                part[0] = part[1] = part[2] = part[3] = hn::Zero(detail::d16);
            }
        }

        template <class Words>
        SIMD_INLINE void add(const Words &words, const TexelQuad &quad, const Weights &weights) noexcept
        {
            row(detail::texel_pairs(words, quad, quad.top, quad.top_right), weights.m_high);
            row(detail::texel_pairs(words, quad, quad.bottom, quad.bottom_right), weights.m_low);
        }

        SIMD_INLINE void result(f32v (&out)[4]) const noexcept
        {
            const auto sides = [](const detail::V16 &a, const detail::V16 &b) SIMD_LAMBDA
            { return hn::Add(detail::low_pairs(a, b), detail::high_pairs(a, b)); };
            i32v sum[4];
            detail::channels(
                detail::each(
                    [&](int k) SIMD_LAMBDA
                    { return detail::LanePairs{ sides(m_sum[k][0], m_sum[k][2]), sides(m_sum[k][1], m_sum[k][3]) }; }
                ),
                sum
            );
            detail::from_srgb_sum(sum, out);
        }

      private:
        SIMD_INLINE void row(const detail::Parts<detail::LanePairs> &texels, const Weights::Rows &weight) noexcept
        {
            using detail::d8;
            for (int k = 0; k < detail::PARTS; ++k)
            {
                const auto even = hn::BitCast(d8, texels[k].even);
                const auto odd = hn::BitCast(d8, texels[k].odd);
                add(hn::InterleaveLower(d8, even, even), weight[k][0], m_sum[k][0]);
                add(hn::InterleaveLower(d8, odd, odd), weight[k][1], m_sum[k][1]);
                add(hn::InterleaveUpper(d8, even, even), weight[k][2], m_sum[k][2]);
                add(hn::InterleaveUpper(d8, odd, odd), weight[k][3], m_sum[k][3]);
            }
        }
        // `twice` holds each byte twice, x 257.
        static SIMD_INLINE void
        add(const hn::Vec<detail::D8> &twice, const detail::V16 &weight, detail::V16 &sum) noexcept
        {
            const hn::RebindToUnsigned<detail::D16> unsigned16;
            const detail::V16 code = hn::BitCast(detail::d16, hn::ShiftRight<1>(hn::BitCast(unsigned16, twice)));
            sum = hn::Add(sum, detail::mul15(linear(code), weight));
        }
        static SIMD_INLINE detail::V16 linear(const detail::V16 &x) noexcept
        {
            using detail::d16;
            using detail::mul15;
            const detail::V16 curve = detail::srgb_curve(
                hn::Set(d16, detail::SRGB_LEADING), [&](const detail::V16 &p, int16_t constant) SIMD_LAMBDA
                { return hn::Add(mul15(p, x), hn::Set(d16, constant)); }
            );
            const auto slope = hn::Dup128VecFromValues(
                d16, detail::SRGB_SLOPE, detail::SRGB_SLOPE, detail::SRGB_SLOPE, detail::ALPHA_SLOPE,
                detail::SRGB_SLOPE, detail::SRGB_SLOPE, detail::SRGB_SLOPE, detail::ALPHA_SLOPE
            );
            const auto toe = hn::Dup128VecFromValues(
                d16, detail::SRGB_TOE, detail::SRGB_TOE, detail::SRGB_TOE, detail::ALPHA_TOE, detail::SRGB_TOE,
                detail::SRGB_TOE, detail::SRGB_TOE, detail::ALPHA_TOE
            );
            return hn::IfThenElse(hn::Lt(x, toe), mul15(x, slope), curve);
        }

        detail::V16 m_sum[detail::PARTS][4];
    };
} // namespace simd
