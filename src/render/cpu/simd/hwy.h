// The SIMD types on Highway's vectors (vendor/highway). simd.h states what each operation does, and
// alone includes this file, so it needs no guard.
//
// A part is Highway's widest vector of up to LANES lanes: one part from 32-byte vectors up, two of 16
// bytes. Operations use Highway's portable functions only, and nothing outside this folder sees a part.

namespace simd
{
    namespace hn = hwy::HWY_NAMESPACE;

    namespace detail
    {
        using DF = hn::CappedTag<float, LANES>;
        using DI = hn::RebindToSigned<DF>;
        using DU = hn::RebindToUnsigned<DF>;
        inline constexpr DF df;
        inline constexpr DI di;
        inline constexpr DU du;
        inline constexpr int PART_LANES = static_cast<int>(hn::MaxLanes(df));
        inline constexpr int PARTS = LANES / PART_LANES;
        static_assert(PARTS == 1 || PARTS == 2);

        // The first lane of part k.
        constexpr size_t lane(int k) noexcept
        {
            return static_cast<size_t>(k) * PART_LANES;
        }

        // A lone part is a plain member, since compilers keep an array of one in registers less well.
        template <class T, int N = PARTS> struct Parts
        {
            T part[static_cast<size_t>(N)];
            SIMD_INLINE T &operator[](int k) noexcept { return part[k]; }
            SIMD_INLINE const T &operator[](int k) const noexcept { return part[k]; }
        };
        template <class T> struct Parts<T, 1>
        {
            T part;
            SIMD_INLINE T &operator[](int /*k*/) noexcept { return part; }
            SIMD_INLINE const T &operator[](int /*k*/) const noexcept { return part; }
        };

        // f(k) for every part k.
        template <class F> SIMD_INLINE auto each(F f) noexcept
        {
            if constexpr (PARTS == 1)
            {
                return Parts<decltype(f(0))>{ f(0) };
            }
            else
            {
                return Parts<decltype(f(0))>{ { f(0), f(1) } };
            }
        }

        using VF = hn::Vec<DF>;
        using VI = hn::Vec<DI>;
        using VU = hn::Vec<DU>;
        using M = hn::Mask<DI>;
    } // namespace detail

// detail::each of an expression in k.
#define SIMD_EACH(expression) detail::each([&]([[maybe_unused]] int k) SIMD_LAMBDA { return expression; })

    // The alignment is spelled out because Microsoft's library headers set #pragma pack(8), which
    // caps a vector member's natural alignment inside std::array but not an explicit one.
    struct alignas(detail::M) m32v
    {
        detail::Parts<detail::M> v;
    };

    // The broadcasting constructors are implicit so scalars mix with vectors in expressions, as
    // the shared math needs. The integer ones take integers only, so a float literal converts to
    // f32v alone and calls such as select(m, 0.5f, x) are not ambiguous.
    // NOLINTBEGIN(google-explicit-constructor, hicpp-explicit-conversions)
    struct alignas(detail::VF) f32v
    {
        detail::Parts<detail::VF> v;
        f32v() = default;
        SIMD_INLINE f32v(float s) noexcept : v(SIMD_EACH(hn::Set(detail::df, s))) {}
        SIMD_INLINE explicit f32v(const detail::Parts<detail::VF> &x) noexcept : v(x) {}
    };
    struct alignas(detail::VI) i32v
    {
        detail::Parts<detail::VI> v;
        i32v() = default;
        template <std::integral T>
        SIMD_INLINE i32v(T s) noexcept : v(SIMD_EACH(hn::Set(detail::di, static_cast<int32_t>(s))))
        {
        }
        SIMD_INLINE explicit i32v(const detail::Parts<detail::VI> &x) noexcept : v(x) {}
    };
    struct alignas(detail::VU) u32v
    {
        detail::Parts<detail::VU> v;
        u32v() = default;
        template <std::integral T>
        SIMD_INLINE u32v(T s) noexcept : v(SIMD_EACH(hn::Set(detail::du, static_cast<uint32_t>(s))))
        {
        }
        SIMD_INLINE explicit u32v(const detail::Parts<detail::VU> &x) noexcept : v(x) {}
    };
    // NOLINTEND(google-explicit-constructor, hicpp-explicit-conversions)

    // NOLINTBEGIN(bugprone-macro-parentheses) the arguments it names are types
#define SIMD_UNARY(V, name, op)                                                                                        \
    SIMD_INLINE V name(const V &a) noexcept                                                                            \
    {                                                                                                                  \
        return V{ SIMD_EACH(op(a.v[k])) };                                                                             \
    }
#define SIMD_BINARY(V, name, op)                                                                                       \
    SIMD_INLINE V name(const V &a, const V &b) noexcept                                                                \
    {                                                                                                                  \
        return V{ SIMD_EACH(op(a.v[k], b.v[k])) };                                                                     \
    }
#define SIMD_CAST(R, name, V, tag)                                                                                     \
    SIMD_INLINE R name(const V &a) noexcept                                                                            \
    {                                                                                                                  \
        return R(SIMD_EACH(hn::BitCast(tag, a.v[k])));                                                                 \
    }
#define SIMD_COMPARE(V, name, op)                                                                                      \
    SIMD_INLINE m32v name(const V &a, const V &b) noexcept                                                             \
    {                                                                                                                  \
        return m32v{ SIMD_EACH(hn::RebindMask(detail::di, op(a.v[k], b.v[k]))) };                                      \
    }
// Highway's Ne is false for a NaN on x86, C++'s != is true.
#define SIMD_NOT_EQUAL(a, b) hn::Not(hn::Eq(a, b))
// What the three kinds of lanes share.
#define SIMD_COMMON(V, T, tag)                                                                                         \
    SIMD_COMPARE(V, operator==, hn::Eq)                                                                                \
    SIMD_COMPARE(V, operator!=, SIMD_NOT_EQUAL)                                                                        \
    SIMD_COMPARE(V, operator<, hn::Lt)                                                                                 \
    SIMD_COMPARE(V, operator<=, hn::Le)                                                                                \
    SIMD_COMPARE(V, operator>, hn::Gt)                                                                                 \
    SIMD_COMPARE(V, operator>=, hn::Ge)                                                                                \
    SIMD_INLINE V select(const m32v &m, const V &a, const V &b) noexcept                                               \
    {                                                                                                                  \
        return V(SIMD_EACH(hn::IfThenElse(hn::RebindMask(tag, m.v[k]), a.v[k], b.v[k])));                              \
    }                                                                                                                  \
    SIMD_INLINE V load(const T *p) noexcept                                                                            \
    {                                                                                                                  \
        return V(SIMD_EACH(hn::Load(tag, p + detail::lane(k))));                                                       \
    }                                                                                                                  \
    SIMD_INLINE V loadu(const T *p) noexcept                                                                           \
    {                                                                                                                  \
        return V(SIMD_EACH(hn::LoadU(tag, p + detail::lane(k))));                                                      \
    }                                                                                                                  \
    SIMD_INLINE void store(T *p, const V &a) noexcept                                                                  \
    {                                                                                                                  \
        for (int k = 0; k < detail::PARTS; ++k)                                                                        \
        {                                                                                                              \
            hn::Store(a.v[k], tag, p + detail::lane(k));                                                               \
        }                                                                                                              \
    }                                                                                                                  \
    SIMD_INLINE void storeu(T *p, const V &a) noexcept                                                                 \
    {                                                                                                                  \
        for (int k = 0; k < detail::PARTS; ++k)                                                                        \
        {                                                                                                              \
            hn::StoreU(a.v[k], tag, p + detail::lane(k));                                                              \
        }                                                                                                              \
    }

    SIMD_COMMON(f32v, float, detail::df)
    SIMD_COMMON(i32v, int32_t, detail::di)
    SIMD_COMMON(u32v, uint32_t, detail::du)

    // Masks.
    SIMD_BINARY(m32v, operator&, hn::And)
    SIMD_BINARY(m32v, operator|, hn::Or)
    SIMD_BINARY(m32v, operator^, hn::Xor)
    SIMD_UNARY(m32v, operator~, hn::Not)
    SIMD_INLINE uint32_t bitmask(const m32v &m) noexcept
    {
        uint32_t bits = 0;
        for (int k = 0; k < detail::PARTS; ++k)
        {
            bits |= static_cast<uint32_t>(hn::BitsFromMask(detail::di, m.v[k])) << detail::lane(k);
        }
        return bits;
    }
    SIMD_INLINE bool any(const m32v &m) noexcept
    {
        if constexpr (detail::PARTS == 1)
        {
            return !hn::AllFalse(detail::di, m.v[0]);
        }
        else
        {
            return !hn::AllFalse(detail::di, hn::Or(m.v[0], m.v[1]));
        }
    }
    SIMD_INLINE bool all(const m32v &m) noexcept
    {
        if constexpr (detail::PARTS == 1)
        {
            return hn::AllTrue(detail::di, m.v[0]);
        }
        else
        {
            return hn::AllTrue(detail::di, hn::And(m.v[0], m.v[1]));
        }
    }

    // Bit casts and conversions.
    SIMD_CAST(f32v, as_f32, i32v, detail::df)
    SIMD_CAST(f32v, as_f32, u32v, detail::df)
    SIMD_CAST(i32v, as_i32, f32v, detail::di)
    SIMD_CAST(i32v, as_i32, u32v, detail::di)
    SIMD_CAST(u32v, as_u32, f32v, detail::du)
    SIMD_CAST(u32v, as_u32, i32v, detail::du)
    SIMD_INLINE f32v to_f32(const i32v &a) noexcept
    {
        return f32v(SIMD_EACH(hn::ConvertTo(detail::df, a.v[k])));
    }
    // ConvertTo would saturate, which takes more instructions on x86.
    SIMD_INLINE i32v trunc_to_i32(const f32v &a) noexcept
    {
        return i32v(SIMD_EACH(hn::ConvertInRangeTo(detail::di, a.v[k])));
    }
    SIMD_INLINE i32v round_to_i32(const f32v &a) noexcept
    {
        return i32v(SIMD_EACH(hn::NearestInt(a.v[k])));
    }

    // Floats.
    SIMD_BINARY(f32v, operator+, hn::Add)
    SIMD_BINARY(f32v, operator-, hn::Sub)
    SIMD_BINARY(f32v, operator*, hn::Mul)
    SIMD_BINARY(f32v, operator/, hn::Div)
    SIMD_UNARY(f32v, operator-, hn::Neg)
    SIMD_UNARY(f32v, abs, hn::Abs)
    SIMD_UNARY(f32v, sqrt, hn::Sqrt)
#if HWY_ARCH_X86
    // minps and maxps treat NaN and -0 as simd.h states. Other CPUs' instructions do not.
    SIMD_BINARY(f32v, min, hn::Min)
    SIMD_BINARY(f32v, max, hn::Max)
#else
    SIMD_INLINE f32v min(const f32v &a, const f32v &b) noexcept
    {
        return select(a < b, a, b);
    }
    SIMD_INLINE f32v max(const f32v &a, const f32v &b) noexcept
    {
        return select(a > b, a, b);
    }
#endif
    SIMD_INLINE f32v floor(const f32v &a) noexcept
    {
#if HWY_TARGET == HWY_SSE2
        // SSE2 has no such instruction, and Highway's substitute turns -0 into 0.
        return f32v(SIMD_EACH(hn::CopySign(hn::Floor(a.v[k]), a.v[k])));
#else
        return f32v(SIMD_EACH(hn::Floor(a.v[k])));
#endif
    }

    // Integers. >> on i32v copies the sign bit in.
#define SIMD_INTEGER(V)                                                                                                \
    SIMD_BINARY(V, operator+, hn::Add)                                                                                 \
    SIMD_BINARY(V, operator-, hn::Sub)                                                                                 \
    SIMD_BINARY(V, operator*, hn::Mul)                                                                                 \
    SIMD_BINARY(V, operator&, hn::And)                                                                                 \
    SIMD_BINARY(V, operator|, hn::Or)                                                                                  \
    SIMD_BINARY(V, operator^, hn::Xor)                                                                                 \
    SIMD_UNARY(V, operator~, hn::Not)                                                                                  \
    SIMD_BINARY(V, min, hn::Min)                                                                                       \
    SIMD_BINARY(V, max, hn::Max)                                                                                       \
    SIMD_INLINE V operator<<(const V &a, int count) noexcept                                                           \
    {                                                                                                                  \
        return V(SIMD_EACH(hn::ShiftLeftSame(a.v[k], count)));                                                         \
    }                                                                                                                  \
    SIMD_INLINE V operator>>(const V &a, int count) noexcept                                                           \
    {                                                                                                                  \
        return V(SIMD_EACH(hn::ShiftRightSame(a.v[k], count)));                                                        \
    }
    SIMD_INTEGER(i32v)
    SIMD_INTEGER(u32v)
    SIMD_UNARY(i32v, operator-, hn::Neg)
    SIMD_UNARY(i32v, abs, hn::Abs)
    SIMD_INLINE i32v dot16(const i32v &a, const i32v &b) noexcept
    {
        const hn::Repartition<int16_t, detail::DI> halves;
        return i32v(
            SIMD_EACH(hn::WidenMulPairwiseAdd(detail::di, hn::BitCast(halves, a.v[k]), hn::BitCast(halves, b.v[k])))
        );
    }
    SIMD_INLINE i32v lane_indices() noexcept
    {
        return i32v(SIMD_EACH(hn::Iota(detail::di, detail::lane(k))));
    }

    // Memory.
    SIMD_INLINE Triple<f32v> load_deinterleaved3(const float *p) noexcept
    {
        Triple<f32v> r;
        for (int k = 0; k < detail::PARTS; ++k)
        {
            hn::LoadInterleaved3(detail::df, p + (3 * detail::lane(k)), r.first.v[k], r.second.v[k], r.third.v[k]);
        }
        return r;
    }

    namespace detail
    {
        template <class D, class V, class T>
        SIMD_INLINE void store_masked(D d, T *p, const m32v &m, const V &a) noexcept
        {
#if HWY_ARCH_X86 && HWY_MAX_BYTES >= 32
            hn::BlendedStore(a.v[0], hn::RebindMask(d, m.v[0]), d, p);
#else
            // BlendedStore writes the other lanes' old values back where the CPU has no masked store.
            alignas(LANE_ALIGN) T lanes[LANES];
            for (int k = 0; k < PARTS; ++k)
            {
                hn::Store(a.v[k], d, lanes + lane(k));
            }
            for (uint32_t rest = bitmask(m); rest != 0; rest &= rest - 1)
            {
                const int i = std::countr_zero(rest);
                p[i] = lanes[i];
            }
#endif
        }
    } // namespace detail
    SIMD_INLINE void store_masked(float *p, const m32v &m, const f32v &a) noexcept
    {
        detail::store_masked(detail::df, p, m, a);
    }
    SIMD_INLINE void store_masked(int32_t *p, const m32v &m, const i32v &a) noexcept
    {
        detail::store_masked(detail::di, p, m, a);
    }

    SIMD_INLINE f32v gather(const float *base, const i32v &index) noexcept
    {
        return f32v(SIMD_EACH(hn::GatherIndex(detail::df, base, index.v[k])));
    }
    SIMD_INLINE i32v gather(const int32_t *base, const i32v &index) noexcept
    {
        return i32v(SIMD_EACH(hn::GatherIndex(detail::di, base, index.v[k])));
    }
    SIMD_INLINE Pair<i32v> gather_pair(const int32_t *base, const i32v &index) noexcept
    {
#if HWY_ARCH_X86 && HWY_MAX_BYTES >= 32
        // Reads the pairs of the even and then of the odd lanes as 64-bit elements: two gathers of 4
        // instead of two of 8.
        const hn::Repartition<int64_t, detail::DI> d64;
        const auto lanes = hn::BitCast(d64, index.v[0]);
        const auto *pairs = reinterpret_cast<const int64_t *>(base);
        const auto even = hn::BitCast(
            detail::di, hn::GatherOffset(d64, pairs, hn::ShiftLeft<2>(hn::And(lanes, hn::Set(d64, 0xffffffff))))
        );
        const auto odd =
            hn::BitCast(detail::di, hn::GatherOffset(d64, pairs, hn::ShiftLeft<2>(hn::ShiftRight<32>(lanes))));
        Pair<i32v> r;
        r.first.v[0] = hn::InterleaveEven(detail::di, even, odd);
        r.second.v[0] = hn::InterleaveOdd(detail::di, even, odd);
        return r;
#else
        return { gather(base, index), gather(base + 1, index) };
#endif
    }
    SIMD_INLINE Pair<f32v> gather_pair(const float *base, const i32v &index) noexcept
    {
#if HWY_ARCH_X86 && HWY_MAX_BYTES >= 32
        const Pair<i32v> r = gather_pair(reinterpret_cast<const int32_t *>(base), index);
        return { as_f32(r.first), as_f32(r.second) };
#else
        return { gather(base, index), gather(base + 1, index) };
#endif
    }

    namespace detail
    {
        using DD = hn::Repartition<double, DF>;
        inline constexpr DD dd;
        using VD = hn::Vec<DD>;

        // As f32v's.
        SIMD_INLINE VD max(const VD &a, const VD &b) noexcept
        {
#if HWY_ARCH_X86
            return hn::Max(a, b);
#else
            return hn::IfThenElse(hn::Gt(a, b), a, b);
#endif
        }
    } // namespace detail

    // The lower and the upper half of each part's lanes.
    struct alignas(detail::VD) f64v
    {
        detail::Parts<detail::VD> low;
        detail::Parts<detail::VD> high;
        f64v() = default;
        // NOLINTNEXTLINE(google-explicit-constructor, hicpp-explicit-conversions): as f32v's
        SIMD_INLINE f64v(double s) noexcept : low(SIMD_EACH(hn::Set(detail::dd, s))), high(low) {}
        SIMD_INLINE explicit f64v(const i32v &a) noexcept
            : low(SIMD_EACH(hn::PromoteLowerTo(detail::dd, a.v[k]))),
              high(SIMD_EACH(hn::PromoteUpperTo(detail::dd, a.v[k])))
        {
        }
        SIMD_INLINE explicit f64v(const f32v &a) noexcept
            : low(SIMD_EACH(hn::PromoteLowerTo(detail::dd, a.v[k]))),
              high(SIMD_EACH(hn::PromoteUpperTo(detail::dd, a.v[k])))
        {
        }
        SIMD_INLINE f64v(const detail::Parts<detail::VD> &l, const detail::Parts<detail::VD> &h) noexcept
            : low(l), high(h)
        {
        }
    };

#define SIMD_BINARY_WIDE(name, op)                                                                                     \
    SIMD_INLINE f64v name(const f64v &a, const f64v &b) noexcept                                                       \
    {                                                                                                                  \
        return f64v(SIMD_EACH(op(a.low[k], b.low[k])), SIMD_EACH(op(a.high[k], b.high[k])));                           \
    }
#define SIMD_COMPARE_WIDE(name, op)                                                                                    \
    SIMD_INLINE m32v name(const f64v &a, const f64v &b) noexcept                                                       \
    {                                                                                                                  \
        return m32v{ SIMD_EACH(                                                                                        \
            hn::OrderedDemote2MasksTo(detail::di, detail::dd, op(a.low[k], b.low[k]), op(a.high[k], b.high[k]))        \
        ) };                                                                                                           \
    }
    SIMD_BINARY_WIDE(operator+, hn::Add)
    SIMD_BINARY_WIDE(operator-, hn::Sub)
    SIMD_BINARY_WIDE(operator*, hn::Mul)
    SIMD_BINARY_WIDE(operator/, hn::Div)
    SIMD_COMPARE_WIDE(operator==, hn::Eq)
    SIMD_COMPARE_WIDE(operator<, hn::Lt)
    SIMD_BINARY_WIDE(max, detail::max)
    SIMD_INLINE f64v abs(const f64v &a) noexcept
    {
        return { SIMD_EACH(hn::Abs(a.low[k])), SIMD_EACH(hn::Abs(a.high[k])) };
    }
    SIMD_INLINE f32v to_f32(const f64v &a) noexcept
    {
        const hn::Half<detail::DF> half;
        return f32v(SIMD_EACH(hn::Combine(detail::df, hn::DemoteTo(half, a.high[k]), hn::DemoteTo(half, a.low[k]))));
    }
#undef SIMD_BINARY_WIDE
#undef SIMD_COMPARE_WIDE

// NOLINTEND(bugprone-macro-parentheses)
#undef SIMD_EACH
#undef SIMD_UNARY
#undef SIMD_BINARY
#undef SIMD_CAST
#undef SIMD_COMPARE
#undef SIMD_NOT_EQUAL
#undef SIMD_COMMON
#undef SIMD_INTEGER
} // namespace simd
