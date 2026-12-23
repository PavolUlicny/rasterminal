// The operations that move lanes between a vector per component and memory laid out per lane, for
// Highway's vectors. simd.h includes it after hwy.h, so it needs no guard.

namespace simd
{
    namespace detail
    {
        using D128 = hn::FixedTag<float, 4>;
        inline constexpr D128 d128;
        // 64-bit elements, each a pair of 32-bit lanes.
        using DP = hn::Repartition<uint64_t, DF>;
        inline constexpr DP dp;

        // Block b of the result is the four floats from at(first + 4 b) on.
        template <class At> SIMD_INLINE VF blocks(const At &at, int first) noexcept
        {
            if constexpr (PART_LANES == 4)
            {
                return hn::LoadU(d128, at(first));
            }
            else
            {
                return hn::Combine(df, hn::LoadU(d128, at(first + 4)), hn::LoadU(d128, at(first)));
            }
        }
        // The first or the second pair of a's and then of b's block, in every block of 4 lanes.
        template <class V> SIMD_INLINE V low_pairs(const V &a, const V &b) noexcept
        {
            const hn::DFromV<V> d;
            return hn::BitCast(d, hn::InterleaveLower(dp, hn::BitCast(dp, a), hn::BitCast(dp, b)));
        }
        template <class V> SIMD_INLINE V high_pairs(const V &a, const V &b) noexcept
        {
            const hn::DFromV<V> d;
            return hn::BitCast(d, hn::InterleaveUpper(dp, hn::BitCast(dp, a), hn::BitCast(dp, b)));
        }
        // Transposes the rows a, b, c and d in every block of 4 lanes.
        template <class V> SIMD_INLINE void transpose4(V &a, V &b, V &c, V &d) noexcept
        {
            const hn::DFromV<V> tag;
            const V t0 = hn::InterleaveLower(tag, a, b);
            const V t1 = hn::InterleaveUpper(tag, a, b);
            const V t2 = hn::InterleaveLower(tag, c, d);
            const V t3 = hn::InterleaveUpper(tag, c, d);
            a = low_pairs(t0, t2);
            b = high_pairs(t0, t2);
            c = low_pairs(t1, t3);
            d = high_pairs(t1, t3);
        }
        // The elements of `low` and then those of `high`.
        template <class T> SIMD_INLINE auto two_pairs(const T *low, const T *high) noexcept
        {
            const hn::FixedTag<T, 4> d;
            const hn::Half<decltype(d)> half;
            return hn::Combine(d, hn::LoadU(half, high), hn::LoadU(half, low));
        }
    } // namespace detail

    template <class At> SIMD_INLINE void load_rows4(const At &at, f32v (&out)[4]) noexcept
    {
        for (int k = 0; k < detail::PARTS; ++k)
        {
            const int l = k * detail::PART_LANES;
            detail::VF row[4] = { detail::blocks(at, l), detail::blocks(at, l + 1), detail::blocks(at, l + 2),
                                  detail::blocks(at, l + 3) };
            detail::transpose4(row[0], row[1], row[2], row[3]);
            for (int c = 0; c < 4; ++c)
            {
                out[c].v[k] = row[c];
            }
        }
    }

    template <class At> SIMD_INLINE Pair<i32v> load_pairs(const At &at) noexcept
    {
        using detail::di;
        using detail::two_pairs;
        Pair<i32v> r;
        for (int k = 0; k < detail::PARTS; ++k)
        {
            const int l = k * detail::PART_LANES;
            if constexpr (detail::PART_LANES == 4)
            {
                const detail::VI a = two_pairs(at(l), at(l + 1));
                const detail::VI b = two_pairs(at(l + 2), at(l + 3));
                r.first.v[k] = hn::ConcatEven(di, b, a);
                r.second.v[k] = hn::ConcatOdd(di, b, a);
            }
            else
            {
                // Shuffles within blocks: ConcatEven crosses them, which costs more.
                const detail::VI a = hn::Combine(di, two_pairs(at(l + 4), at(l + 5)), two_pairs(at(l), at(l + 1)));
                const detail::VI b = hn::Combine(di, two_pairs(at(l + 6), at(l + 7)), two_pairs(at(l + 2), at(l + 3)));
                const detail::VI even_odd_a = hn::Per4LaneBlockShuffle<3, 1, 2, 0>(a);
                const detail::VI even_odd_b = hn::Per4LaneBlockShuffle<3, 1, 2, 0>(b);
                r.first.v[k] = detail::low_pairs(even_odd_a, even_odd_b);
                r.second.v[k] = detail::high_pairs(even_odd_a, even_odd_b);
            }
        }
        return r;
    }

    template <class To> SIMD_INLINE void store_rows8(const To &to, const u32v (&column)[8]) noexcept
    {
        // Bytes, which may alias the members of the struct a row is.
        const hn::Repartition<uint8_t, detail::DU> bytes;
        for (int k = 0; k < detail::PARTS; ++k)
        {
            const int l = k * detail::PART_LANES;
            detail::VU q[8] = { column[0].v[k], column[1].v[k], column[2].v[k], column[3].v[k],
                                column[4].v[k], column[5].v[k], column[6].v[k], column[7].v[k] };
            detail::transpose4(q[0], q[1], q[2], q[3]);
            detail::transpose4(q[4], q[5], q[6], q[7]);
            for (int r = 0; r < 4; ++r)
            {
                auto *row = static_cast<uint8_t *>(to(l + r));
                if constexpr (detail::PART_LANES == 4)
                {
                    hn::StoreU(hn::BitCast(bytes, q[r]), bytes, row);
                    hn::StoreU(hn::BitCast(bytes, q[r + 4]), bytes, row + 16);
                }
                else
                {
                    hn::StoreU(hn::BitCast(bytes, hn::ConcatLowerLower(detail::du, q[r + 4], q[r])), bytes, row);
                    auto *upper = static_cast<uint8_t *>(to(l + r + 4));
                    hn::StoreU(hn::BitCast(bytes, hn::ConcatUpperUpper(detail::du, q[r + 4], q[r])), bytes, upper);
                }
            }
        }
    }

    SIMD_INLINE Pair<f32v> load_interleaved2(const float *p) noexcept
    {
        Pair<f32v> r;
        for (int k = 0; k < detail::PARTS; ++k)
        {
            hn::LoadInterleaved2(detail::df, p + (2 * detail::lane(k)), r.first.v[k], r.second.v[k]);
        }
        return r;
    }

    SIMD_INLINE Pair<i32v> load_interleaved2(const int32_t *p) noexcept
    {
        Pair<i32v> r;
        for (int k = 0; k < detail::PARTS; ++k)
        {
            hn::LoadInterleaved2(detail::di, p + (2 * detail::lane(k)), r.first.v[k], r.second.v[k]);
        }
        return r;
    }

    SIMD_INLINE void store_interleaved2(int32_t *p, const i32v &a, const i32v &b) noexcept
    {
        for (int k = 0; k < detail::PARTS; ++k)
        {
            hn::StoreInterleaved2(a.v[k], b.v[k], detail::di, p + (2 * detail::lane(k)));
        }
    }

    SIMD_INLINE void store_compressed(uint32_t *p, const u32v &a, const m32v &m) noexcept
    {
        for (int k = 0; k < detail::PARTS; ++k)
        {
            p += hn::CompressStore(a.v[k], hn::RebindMask(detail::du, m.v[k]), detail::du, p);
        }
    }
    SIMD_INLINE void store_compressed(float *p, const f32v &a, const m32v &m) noexcept
    {
        for (int k = 0; k < detail::PARTS; ++k)
        {
            p += hn::CompressStore(a.v[k], hn::RebindMask(detail::df, m.v[k]), detail::df, p);
        }
    }

    SIMD_INLINE f32v load_expanded(const float *p, const m32v &m) noexcept
    {
        f32v r;
        for (int k = 0; k < detail::PARTS; ++k)
        {
            const auto selected = hn::RebindMask(detail::df, m.v[k]);
            r.v[k] = hn::LoadExpand(selected, detail::df, p);
            if (k + 1 < detail::PARTS)
            {
                p += hn::CountTrue(detail::df, selected);
            }
        }
        return r;
    }
} // namespace simd
