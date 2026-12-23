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
        // p[0], p[1], p[2] and 0.
        SIMD_INLINE hn::Vec<D128> three(const float *p) noexcept
        {
            const hn::Half<D128> pair;
            const hn::Half<decltype(pair)> one;
            return hn::Combine(d128, hn::ZeroExtendVector(pair, hn::LoadU(one, p + 2)), hn::LoadU(pair, p));
        }
        // `blocks` with a block's fourth float 0 instead of read.
        template <class At> SIMD_INLINE VF blocks3(const At &at, int first) noexcept
        {
            if constexpr (PART_LANES == 4)
            {
                return three(at(first));
            }
            else
            {
                return hn::Combine(df, three(at(first + 4)), three(at(first)));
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
        // The type that holds LANES elements of T, float or int32_t.
        template <class T> using LanesOf = std::conditional_t<std::same_as<T, float>, f32v, i32v>;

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

    template <class At> SIMD_INLINE void load_rows3(const At &at, f32v (&out)[3]) noexcept
    {
        for (int k = 0; k < detail::PARTS; ++k)
        {
            const int l = k * detail::PART_LANES;
            detail::VF row[4] = { detail::blocks3(at, l), detail::blocks3(at, l + 1), detail::blocks3(at, l + 2),
                                  detail::blocks3(at, l + 3) };
            detail::transpose4(row[0], row[1], row[2], row[3]);
            for (int c = 0; c < 3; ++c)
            {
                out[c].v[k] = row[c];
            }
        }
    }

    template <class At>
    SIMD_INLINE void sum_triples(const At &at, const TripleWeights *weights, int count, f32v (&out)[3]) noexcept
    {
        using detail::df;
        using detail::VF;
        for (int k = 0; k < detail::PARTS; ++k)
        {
            const int first = k * detail::PART_LANES;
            if constexpr (detail::PART_LANES == 4)
            {
                VF row[4];
                for (int l = 0; l < 4; ++l)
                {
                    VF left = hn::Zero(df);
                    VF right = hn::Zero(df);
                    for (int n = 0; n < count; ++n)
                    {
                        const float *from = at(n, first + l);
                        left = hn::Add(left, hn::Mul(hn::LoadU(df, from), hn::Set(df, weights[n].left[first + l])));
                        right =
                            hn::Add(right, hn::Mul(hn::LoadU(df, from + 3), hn::Set(df, weights[n].right[first + l])));
                    }
                    row[l] = hn::Add(left, right);
                }
                detail::transpose4(row[0], row[1], row[2], row[3]);
                for (int c = 0; c < 3; ++c)
                {
                    out[c].v[k] = row[c];
                }
            }
            else
            {
                // Both triples in a register, whose blocks hold components 0 to 3 and 4 and 5.
                const auto in_left = hn::FirstN(df, 3);
                VF row[8];
                for (int l = 0; l < 8; ++l)
                {
                    row[l] = hn::Zero(df);
                    for (int n = 0; n < count; ++n)
                    {
                        const VF weight = hn::IfThenElse(
                            in_left, hn::Set(df, weights[n].left[first + l]), hn::Set(df, weights[n].right[first + l])
                        );
                        row[l] = hn::Add(row[l], hn::Mul(hn::LoadU(df, at(n, first + l)), weight));
                    }
                }
                detail::transpose4(row[0], row[1], row[2], row[3]);
                detail::transpose4(row[4], row[5], row[6], row[7]);
                out[0].v[k] =
                    hn::Add(hn::ConcatLowerLower(df, row[4], row[0]), hn::ConcatLowerLower(df, row[7], row[3]));
                out[1].v[k] =
                    hn::Add(hn::ConcatLowerLower(df, row[5], row[1]), hn::ConcatUpperUpper(df, row[4], row[0]));
                out[2].v[k] =
                    hn::Add(hn::ConcatLowerLower(df, row[6], row[2]), hn::ConcatUpperUpper(df, row[5], row[1]));
            }
        }
    }

    template <class At> SIMD_INLINE auto load_pairs(const At &at) noexcept
    {
        using detail::two_pairs;
        using T = std::remove_cvref_t<decltype(*at(0))>;
        const hn::Rebind<T, detail::DF> d;
        using P = hn::Vec<decltype(d)>;
        Pair<detail::LanesOf<T>> r;
        for (int k = 0; k < detail::PARTS; ++k)
        {
            const int l = k * detail::PART_LANES;
            if constexpr (detail::PART_LANES == 4)
            {
                const P a = two_pairs(at(l), at(l + 1));
                const P b = two_pairs(at(l + 2), at(l + 3));
                r.first.v[k] = hn::ConcatEven(d, b, a);
                r.second.v[k] = hn::ConcatOdd(d, b, a);
            }
            else
            {
                // Shuffles within blocks: ConcatEven crosses them, which costs more.
                const P a = hn::Combine(d, two_pairs(at(l + 4), at(l + 5)), two_pairs(at(l), at(l + 1)));
                const P b = hn::Combine(d, two_pairs(at(l + 6), at(l + 7)), two_pairs(at(l + 2), at(l + 3)));
                const P even_odd_a = hn::Per4LaneBlockShuffle<3, 1, 2, 0>(a);
                const P even_odd_b = hn::Per4LaneBlockShuffle<3, 1, 2, 0>(b);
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
