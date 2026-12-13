#pragma once

// The SIMD types on MSVC as two four-lane halves (simd.h states the semantics), over the half
// operations of simd_msvc_sse2.h or simd_msvc_neon.h. Gathers and masked stores go lane by lane.

namespace simd
{
    // MSVC rejects by-value parameters of over-aligned types on 32-bit x86 (C2719), and the shared
    // math passes vectors by value, so there the types keep their lanes unaligned and each
    // operation loads and stores them.
    // The integer broadcasts take integers only, so a float literal converts to f32x8 alone.
    // NOLINTBEGIN(google-explicit-constructor, hicpp-explicit-conversions)
#ifdef _M_IX86
    struct m32x8
    {
        int32_t v[8]{};
    };
    struct f32x8
    {
        float v[8]{};
        f32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        f32x8(float s) noexcept;
    };
    struct i32x8
    {
        int32_t v[8]{};
        i32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> i32x8(T s) noexcept;
    };
    struct u32x8
    {
        int32_t v[8]{};
        u32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> u32x8(T s) noexcept;
    };

    namespace detail
    {
        inline hf fl(const f32x8 &a) noexcept
        {
            return load_f(a.v);
        }
        inline hf fh(const f32x8 &a) noexcept
        {
            return load_f(a.v + 4);
        }
        template <class T> hi il(const T &a) noexcept
        {
            return load_i(a.v);
        }
        template <class T> hi ih(const T &a) noexcept
        {
            return load_i(a.v + 4);
        }
        inline f32x8 mkf(hf l, hf h) noexcept
        {
            f32x8 a;
            store_f(a.v, l);
            store_f(a.v + 4, h);
            return a;
        }
        template <class T> T mk(hi l, hi h) noexcept
        {
            T a;
            store_i(a.v, l);
            store_i(a.v + 4, h);
            return a;
        }
    } // namespace detail
#else
    struct m32x8
    {
        detail::hi l{}, h{};
    };
    struct f32x8
    {
        detail::hf l{}, h{};
        f32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        f32x8(float s) noexcept;
    };
    struct i32x8
    {
        detail::hi l{}, h{};
        i32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> i32x8(T s) noexcept;
    };
    struct u32x8
    {
        detail::hi l{}, h{};
        u32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> u32x8(T s) noexcept;
    };

    namespace detail
    {
        inline hf fl(const f32x8 &a) noexcept
        {
            return a.l;
        }
        inline hf fh(const f32x8 &a) noexcept
        {
            return a.h;
        }
        template <class T> hi il(const T &a) noexcept
        {
            return a.l;
        }
        template <class T> hi ih(const T &a) noexcept
        {
            return a.h;
        }
        inline f32x8 mkf(hf l, hf h) noexcept
        {
            f32x8 a;
            a.l = l;
            a.h = h;
            return a;
        }
        template <class T> T mk(hi l, hi h) noexcept
        {
            T a;
            a.l = l;
            a.h = h;
            return a;
        }
    } // namespace detail
#endif
    // NOLINTEND(google-explicit-constructor, hicpp-explicit-conversions)

    inline f32x8::f32x8(float s) noexcept : f32x8(detail::mkf(detail::set_f(s), detail::set_f(s))) {}
    template <std::integral T>
    inline i32x8::i32x8(T s) noexcept
        : i32x8(detail::mk<i32x8>(detail::set_i(static_cast<int32_t>(s)), detail::set_i(static_cast<int32_t>(s))))
    {
    }
    template <std::integral T>
    inline u32x8::u32x8(T s) noexcept
        : u32x8(detail::mk<u32x8>(detail::set_i(static_cast<int32_t>(s)), detail::set_i(static_cast<int32_t>(s))))
    {
    }

    namespace detail
    {
        // Apply a half operation to both halves.
        template <class Op> f32x8 f1(const f32x8 &a, Op op) noexcept
        {
            return mkf(op(fl(a)), op(fh(a)));
        }
        template <class Op> f32x8 f2(const f32x8 &a, const f32x8 &b, Op op) noexcept
        {
            return mkf(op(fl(a), fl(b)), op(fh(a), fh(b)));
        }
        template <class Op> m32x8 fcmp(const f32x8 &a, const f32x8 &b, Op op) noexcept
        {
            return mk<m32x8>(op(fl(a), fl(b)), op(fh(a), fh(b)));
        }
        template <class R, class T, class Op> R i1(const T &a, Op op) noexcept
        {
            return mk<R>(op(il(a)), op(ih(a)));
        }
        template <class R, class T, class Op> R i2(const T &a, const T &b, Op op) noexcept
        {
            return mk<R>(op(il(a), il(b)), op(ih(a), ih(b)));
        }
        template <class T> T shift(const T &a, int n, hi (*op)(hi, int) noexcept) noexcept
        {
            return mk<T>(op(il(a), n), op(ih(a), n));
        }
        template <class T> T blend(const m32x8 &m, const T &a, const T &b) noexcept
        {
            return mk<T>(blend_i(il(m), il(a), il(b)), blend_i(ih(m), ih(a), ih(b)));
        }
    } // namespace detail

    // Masks.

    inline m32x8 operator&(const m32x8 &a, const m32x8 &b) noexcept
    {
        return detail::i2<m32x8>(a, b, detail::and_i);
    }
    inline m32x8 operator|(const m32x8 &a, const m32x8 &b) noexcept
    {
        return detail::i2<m32x8>(a, b, detail::or_i);
    }
    inline m32x8 operator^(const m32x8 &a, const m32x8 &b) noexcept
    {
        return detail::i2<m32x8>(a, b, detail::xor_i);
    }
    inline m32x8 operator~(const m32x8 &a) noexcept
    {
        return detail::i1<m32x8>(a, detail::not_i);
    }
    inline uint32_t bitmask(const m32x8 &a) noexcept
    {
        return detail::bitmask8(detail::il(a), detail::ih(a));
    }
    inline bool any(const m32x8 &a) noexcept
    {
        return detail::any8(detail::il(a), detail::ih(a));
    }
    inline bool all(const m32x8 &a) noexcept
    {
        return detail::all8(detail::il(a), detail::ih(a));
    }

    // Bit casts and conversions.

    inline f32x8 as_f32(const i32x8 &a) noexcept
    {
        return detail::mkf(detail::as_f(detail::il(a)), detail::as_f(detail::ih(a)));
    }
    inline f32x8 as_f32(const u32x8 &a) noexcept
    {
        return detail::mkf(detail::as_f(detail::il(a)), detail::as_f(detail::ih(a)));
    }
    inline i32x8 as_i32(const f32x8 &a) noexcept
    {
        return detail::mk<i32x8>(detail::as_i(detail::fl(a)), detail::as_i(detail::fh(a)));
    }
    inline i32x8 as_i32(const u32x8 &a) noexcept
    {
        return detail::mk<i32x8>(detail::il(a), detail::ih(a));
    }
    inline u32x8 as_u32(const f32x8 &a) noexcept
    {
        return detail::mk<u32x8>(detail::as_i(detail::fl(a)), detail::as_i(detail::fh(a)));
    }
    inline u32x8 as_u32(const i32x8 &a) noexcept
    {
        return detail::mk<u32x8>(detail::il(a), detail::ih(a));
    }
    inline f32x8 to_f32(const i32x8 &a) noexcept
    {
        return detail::mkf(detail::cvt_f(detail::il(a)), detail::cvt_f(detail::ih(a)));
    }
    inline i32x8 trunc_to_i32(const f32x8 &a) noexcept
    {
        return detail::mk<i32x8>(detail::cvtt_i(detail::fl(a)), detail::cvtt_i(detail::fh(a)));
    }
    inline i32x8 round_to_i32(const f32x8 &a) noexcept
    {
        return detail::mk<i32x8>(detail::cvtn_i(detail::fl(a)), detail::cvtn_i(detail::fh(a)));
    }

    // Floats.

    inline f32x8 operator+(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f2(a, b, detail::add_f);
    }
    inline f32x8 operator-(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f2(a, b, detail::sub_f);
    }
    inline f32x8 operator*(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f2(a, b, detail::mul_f);
    }
    inline f32x8 operator/(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f2(a, b, detail::div_f);
    }
    inline f32x8 operator-(const f32x8 &a) noexcept
    {
        return detail::f1(a, detail::neg_f);
    }
    inline m32x8 operator==(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::fcmp(a, b, detail::eq_f);
    }
    inline m32x8 operator!=(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::fcmp(a, b, detail::ne_f);
    }
    inline m32x8 operator<(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::fcmp(a, b, detail::lt_f);
    }
    inline m32x8 operator<=(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::fcmp(a, b, detail::le_f);
    }
    inline m32x8 operator>(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::fcmp(a, b, detail::gt_f);
    }
    inline m32x8 operator>=(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::fcmp(a, b, detail::ge_f);
    }
    inline f32x8 select(const m32x8 &m, const f32x8 &a, const f32x8 &b) noexcept
    {
        return as_f32(detail::blend(m, as_i32(a), as_i32(b)));
    }
    inline f32x8 min(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f2(a, b, detail::min_f);
    }
    inline f32x8 max(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f2(a, b, detail::max_f);
    }
    inline f32x8 abs(const f32x8 &a) noexcept
    {
        return detail::f1(a, detail::abs_f);
    }
    inline f32x8 floor(const f32x8 &a) noexcept
    {
        return detail::f1(a, detail::floor_f);
    }
    inline f32x8 sqrt(const f32x8 &a) noexcept
    {
        return detail::f1(a, detail::sqrt_f);
    }

    // Signed integers.

    inline i32x8 operator+(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<i32x8>(a, b, detail::add_i);
    }
    inline i32x8 operator-(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<i32x8>(a, b, detail::sub_i);
    }
    inline i32x8 operator*(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<i32x8>(a, b, detail::mul_i);
    }
    inline i32x8 operator-(const i32x8 &a) noexcept
    {
        return detail::i1<i32x8>(a, detail::neg_i);
    }
    inline i32x8 operator&(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<i32x8>(a, b, detail::and_i);
    }
    inline i32x8 operator|(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<i32x8>(a, b, detail::or_i);
    }
    inline i32x8 operator^(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<i32x8>(a, b, detail::xor_i);
    }
    inline i32x8 operator~(const i32x8 &a) noexcept
    {
        return detail::i1<i32x8>(a, detail::not_i);
    }
    inline i32x8 operator<<(const i32x8 &a, int n) noexcept
    {
        return detail::shift(a, n, detail::shl_i);
    }
    inline i32x8 operator>>(const i32x8 &a, int n) noexcept
    {
        return detail::shift(a, n, detail::sra_i);
    }
    inline m32x8 operator==(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<m32x8>(a, b, detail::eq_i);
    }
    inline m32x8 operator!=(const i32x8 &a, const i32x8 &b) noexcept
    {
        return ~(a == b);
    }
    inline m32x8 operator>(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<m32x8>(a, b, detail::gt_i);
    }
    inline m32x8 operator<(const i32x8 &a, const i32x8 &b) noexcept
    {
        return b > a;
    }
    inline m32x8 operator<=(const i32x8 &a, const i32x8 &b) noexcept
    {
        return ~(a > b);
    }
    inline m32x8 operator>=(const i32x8 &a, const i32x8 &b) noexcept
    {
        return ~(b > a);
    }
    inline i32x8 select(const m32x8 &m, const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::blend(m, a, b);
    }
    inline i32x8 min(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<i32x8>(a, b, detail::min_i);
    }
    inline i32x8 max(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i2<i32x8>(a, b, detail::max_i);
    }
    inline i32x8 abs(const i32x8 &a) noexcept
    {
        return detail::i1<i32x8>(a, detail::abs_i);
    }

    // Unsigned integers.

    inline u32x8 operator+(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<u32x8>(a, b, detail::add_i);
    }
    inline u32x8 operator-(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<u32x8>(a, b, detail::sub_i);
    }
    inline u32x8 operator*(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<u32x8>(a, b, detail::mul_i);
    }
    inline u32x8 operator&(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<u32x8>(a, b, detail::and_i);
    }
    inline u32x8 operator|(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<u32x8>(a, b, detail::or_i);
    }
    inline u32x8 operator^(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<u32x8>(a, b, detail::xor_i);
    }
    inline u32x8 operator~(const u32x8 &a) noexcept
    {
        return detail::i1<u32x8>(a, detail::not_i);
    }
    inline u32x8 operator<<(const u32x8 &a, int n) noexcept
    {
        return detail::shift(a, n, detail::shl_i);
    }
    inline u32x8 operator>>(const u32x8 &a, int n) noexcept
    {
        return detail::shift(a, n, detail::srl_i);
    }
    inline m32x8 operator==(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<m32x8>(a, b, detail::eq_i);
    }
    inline m32x8 operator!=(const u32x8 &a, const u32x8 &b) noexcept
    {
        return ~(a == b);
    }
    inline m32x8 operator>(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<m32x8>(a, b, detail::gt_u);
    }
    inline m32x8 operator<(const u32x8 &a, const u32x8 &b) noexcept
    {
        return b > a;
    }
    inline m32x8 operator<=(const u32x8 &a, const u32x8 &b) noexcept
    {
        return ~(a > b);
    }
    inline m32x8 operator>=(const u32x8 &a, const u32x8 &b) noexcept
    {
        return ~(b > a);
    }
    inline u32x8 select(const m32x8 &m, const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::blend(m, a, b);
    }
    inline u32x8 min(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<u32x8>(a, b, detail::min_u);
    }
    inline u32x8 max(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::i2<u32x8>(a, b, detail::max_u);
    }

    // Memory. The halves load and store without an alignment requirement, which serves both
    // kinds.

    inline f32x8 loadu(const float *p) noexcept
    {
        return detail::mkf(detail::load_f(p), detail::load_f(p + 4));
    }
    inline i32x8 loadu(const int32_t *p) noexcept
    {
        return detail::mk<i32x8>(detail::load_i(p), detail::load_i(p + 4));
    }
    inline u32x8 loadu(const uint32_t *p) noexcept
    {
        const auto *q = reinterpret_cast<const int32_t *>(p);
        return detail::mk<u32x8>(detail::load_i(q), detail::load_i(q + 4));
    }
    inline f32x8 load(const float *p) noexcept
    {
        return loadu(p);
    }
    inline i32x8 load(const int32_t *p) noexcept
    {
        return loadu(p);
    }
    inline u32x8 load(const uint32_t *p) noexcept
    {
        return loadu(p);
    }
    inline void storeu(float *p, const f32x8 &a) noexcept
    {
        detail::store_f(p, detail::fl(a));
        detail::store_f(p + 4, detail::fh(a));
    }
    inline void storeu(int32_t *p, const i32x8 &a) noexcept
    {
        detail::store_i(p, detail::il(a));
        detail::store_i(p + 4, detail::ih(a));
    }
    inline void storeu(uint32_t *p, const u32x8 &a) noexcept
    {
        auto *q = reinterpret_cast<int32_t *>(p);
        detail::store_i(q, detail::il(a));
        detail::store_i(q + 4, detail::ih(a));
    }
    inline void store(float *p, const f32x8 &a) noexcept
    {
        storeu(p, a);
    }
    inline void store(int32_t *p, const i32x8 &a) noexcept
    {
        storeu(p, a);
    }
    inline void store(uint32_t *p, const u32x8 &a) noexcept
    {
        storeu(p, a);
    }

    inline void store_masked(float *p, const m32x8 &m, const f32x8 &a) noexcept
    {
        int32_t mask[8];
        float lanes[8];
        storeu(mask, detail::mk<i32x8>(detail::il(m), detail::ih(m)));
        storeu(lanes, a);
        for (int i = 0; i < 8; ++i)
        {
            if (mask[i] < 0)
            {
                p[i] = lanes[i];
            }
        }
    }
    inline void store_masked(int32_t *p, const m32x8 &m, const i32x8 &a) noexcept
    {
        int32_t mask[8];
        int32_t lanes[8];
        storeu(mask, detail::mk<i32x8>(detail::il(m), detail::ih(m)));
        storeu(lanes, a);
        for (int i = 0; i < 8; ++i)
        {
            if (mask[i] < 0)
            {
                p[i] = lanes[i];
            }
        }
    }
    inline f32x8 gather(const float *base, const i32x8 &index) noexcept
    {
        int32_t at[8];
        float lanes[8];
        storeu(at, index);
        for (int i = 0; i < 8; ++i)
        {
            lanes[i] = base[at[i]];
        }
        return loadu(lanes);
    }
    inline i32x8 gather(const int32_t *base, const i32x8 &index) noexcept
    {
        int32_t at[8];
        int32_t lanes[8];
        storeu(at, index);
        for (int i = 0; i < 8; ++i)
        {
            lanes[i] = base[at[i]];
        }
        return loadu(lanes);
    }

    template <class V> struct Triple
    {
        V first, second, third;
    };

    inline Triple<f32x8> load_deinterleaved3(const float *p) noexcept
    {
        detail::hf lo[3];
        detail::hf hi[3];
        detail::load3_f(p, lo);
        detail::load3_f(p + 12, hi);
        return { detail::mkf(lo[0], hi[0]), detail::mkf(lo[1], hi[1]), detail::mkf(lo[2], hi[2]) };
    }

    template <class V> struct Pair
    {
        V first, second;
    };

    inline Pair<i32x8> gather_pair(const int32_t *base, const i32x8 &index) noexcept
    {
        int32_t at[8];
        int32_t first[8];
        int32_t second[8];
        storeu(at, index);
        for (int i = 0; i < 8; ++i)
        {
            first[i] = base[at[i]];
            second[i] = base[at[i] + 1];
        }
        return { loadu(first), loadu(second) };
    }
    inline Pair<f32x8> gather_pair(const float *base, const i32x8 &index) noexcept
    {
        int32_t at[8];
        float first[8];
        float second[8];
        storeu(at, index);
        for (int i = 0; i < 8; ++i)
        {
            first[i] = base[at[i]];
            second[i] = base[at[i] + 1];
        }
        return { loadu(first), loadu(second) };
    }
} // namespace simd
