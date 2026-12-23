// The SIMD types as arrays, for targets without vectors that fit simd.h's types, and for tests. Each
// operation is written as simd.h states it, so this file is also the reference the other
// implementations are tested against. simd.h alone includes it, so it needs no guard.
//
// Every loop runs over all lanes without a branch where it can, which compilers turn into vector
// code on CPUs that have vectors of another kind.
//
// RASTERMINAL_CPU_ALL_LEVELS builds check the rules the types cannot enforce: an unset vector holds
// values no code expects, and a conversion out of range or a gather below the array stops the program.

namespace simd
{
    namespace detail
    {
#ifdef RASTERMINAL_CPU_ALL_LEVELS
        inline constexpr bool CHECKED = true;
#else
        inline constexpr bool CHECKED = false;
#endif
        inline void require(bool condition) noexcept
        {
            if (CHECKED && !condition)
            {
                __builtin_trap();
            }
        }

        template <class R, class F> SIMD_INLINE R lanes(F f) noexcept
        {
            R r;
            for (int i = 0; i < LANES; ++i)
            {
                r.v[i] = f(i);
            }
            return r;
        }

        // A value no caller can mistake for a result, different in every lane.
        template <class T> constexpr T unset(int lane) noexcept
        {
            return static_cast<T>(0x4badbad0 + lane);
        }
    } // namespace detail

    // A lane is all ones or all zeros.
    struct alignas(LANE_ALIGN) m32v
    {
        int32_t v[LANES];

#ifdef RASTERMINAL_CPU_ALL_LEVELS
        m32v() noexcept
        {
            for (int i = 0; i < LANES; ++i)
            {
                v[i] = i % 3 == 0 ? -1 : 0;
            }
        }
#else
        m32v() = default;
#endif
    };

    // NOLINTBEGIN(google-explicit-constructor, hicpp-explicit-conversions)
#ifdef RASTERMINAL_CPU_ALL_LEVELS
#define SIMD_UNSET(V, T)                                                                                               \
    V() noexcept                                                                                                       \
    {                                                                                                                  \
        for (int i = 0; i < LANES; ++i)                                                                                \
        {                                                                                                              \
            v[i] = detail::unset<T>(i);                                                                                \
        }                                                                                                              \
    }
#else
#define SIMD_UNSET(V, T) V() = default;
#endif

    struct alignas(LANE_ALIGN) f32v
    {
        float v[LANES];
        SIMD_UNSET(f32v, float)
        // cppcheck-suppress noExplicitConstructor
        SIMD_INLINE f32v(float s) noexcept
        {
            for (float &lane : v)
            {
                lane = s;
            }
        }
    };
    struct alignas(LANE_ALIGN) i32v
    {
        int32_t v[LANES];
        SIMD_UNSET(i32v, int32_t)
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> SIMD_INLINE i32v(T s) noexcept
        {
            for (int32_t &lane : v)
            {
                lane = static_cast<int32_t>(s);
            }
        }
    };
    struct alignas(LANE_ALIGN) u32v
    {
        uint32_t v[LANES];
        SIMD_UNSET(u32v, uint32_t)
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> SIMD_INLINE u32v(T s) noexcept
        {
            for (uint32_t &lane : v)
            {
                lane = static_cast<uint32_t>(s);
            }
        }
    };
    // NOLINTEND(google-explicit-constructor, hicpp-explicit-conversions)
#undef SIMD_UNSET

    namespace detail
    {
        // Chooses on whole arrays of integers: some compilers turn a ? : on floats into instructions
        // that treat NaN and -0 otherwise, and 32-bit x86 may move a lone float through the x87 stack.
        // `Bits` is an unsigned integer of a lane's size.
        template <class Bits = uint32_t, class V> SIMD_INLINE V choose(const m32v &m, const V &a, const V &b) noexcept
        {
            Bits x[LANES];
            Bits y[LANES];
            std::memcpy(x, a.v, sizeof x);
            std::memcpy(y, b.v, sizeof y);
            for (int i = 0; i < LANES; ++i)
            {
                const auto k = static_cast<Bits>(m.v[i]);
                x[i] = (x[i] & k) | (y[i] & ~k);
            }
            V r;
            std::memcpy(r.v, x, sizeof x);
            return r;
        }
        template <class To, class From> SIMD_INLINE To cast(const From &a) noexcept
        {
            To r;
            std::memcpy(r.v, a.v, sizeof r.v);
            return r;
        }
        template <class V, class T> SIMD_INLINE V load(const T *p) noexcept
        {
            V r;
            std::memcpy(r.v, p, sizeof r.v);
            return r;
        }
        template <class V, class T> SIMD_INLINE V gather(const T *base, const i32v &index) noexcept
        {
            return lanes<V>(
                [&](int i)
                {
                    require(index.v[i] >= 0);
                    return base[index.v[i]];
                }
            );
        }
    } // namespace detail

    // `x` and `y` are the lanes of a and b in `expression`, and `lane` that of a.
#define SIMD_UNARY(R, name, V, expression)                                                                             \
    SIMD_INLINE R name(const V &a) noexcept                                                                            \
    {                                                                                                                  \
        return detail::lanes<R>(                                                                                       \
            [&](int i)                                                                                                 \
            {                                                                                                          \
                const auto x = a.v[i];                                                                                 \
                return expression;                                                                                     \
            }                                                                                                          \
        );                                                                                                             \
    }
#define SIMD_BINARY(R, name, V, expression)                                                                            \
    SIMD_INLINE R name(const V &a, const V &b) noexcept                                                                \
    {                                                                                                                  \
        return detail::lanes<R>(                                                                                       \
            [&](int i)                                                                                                 \
            {                                                                                                          \
                const auto x = a.v[i];                                                                                 \
                const auto y = b.v[i];                                                                                 \
                return expression;                                                                                     \
            }                                                                                                          \
        );                                                                                                             \
    }
    // What the three kinds of lanes share.
#define SIMD_COMMON(V, T)                                                                                              \
    SIMD_BINARY(m32v, operator==, V, x == y ? -1 : 0)                                                                  \
    SIMD_BINARY(m32v, operator!=, V, x != y ? -1 : 0)                                                                  \
    SIMD_BINARY(m32v, operator<, V, x < y ? -1 : 0)                                                                    \
    SIMD_BINARY(m32v, operator<=, V, x <= y ? -1 : 0)                                                                  \
    SIMD_BINARY(m32v, operator>, V, x > y ? -1 : 0)                                                                    \
    SIMD_BINARY(m32v, operator>=, V, x >= y ? -1 : 0)                                                                  \
    SIMD_INLINE V select(const m32v &m, const V &a, const V &b) noexcept                                               \
    {                                                                                                                  \
        return detail::choose(m, a, b);                                                                                \
    }                                                                                                                  \
    SIMD_INLINE V min(const V &a, const V &b) noexcept                                                                 \
    {                                                                                                                  \
        return detail::choose(a < b, a, b);                                                                            \
    }                                                                                                                  \
    SIMD_INLINE V max(const V &a, const V &b) noexcept                                                                 \
    {                                                                                                                  \
        return detail::choose(a > b, a, b);                                                                            \
    }                                                                                                                  \
    SIMD_INLINE V load(const T *p) noexcept                                                                            \
    {                                                                                                                  \
        return detail::load<V>(p);                                                                                     \
    }                                                                                                                  \
    SIMD_INLINE V loadu(const T *p) noexcept                                                                           \
    {                                                                                                                  \
        return detail::load<V>(p);                                                                                     \
    }                                                                                                                  \
    SIMD_INLINE void store(T *p, const V &a) noexcept                                                                  \
    {                                                                                                                  \
        std::memcpy(p, a.v, sizeof a.v);                                                                               \
    }                                                                                                                  \
    SIMD_INLINE void storeu(T *p, const V &a) noexcept                                                                 \
    {                                                                                                                  \
        std::memcpy(p, a.v, sizeof a.v);                                                                               \
    }

    // Masks.
    SIMD_BINARY(m32v, operator&, m32v, (x & y))
    SIMD_BINARY(m32v, operator|, m32v, x | y)
    SIMD_BINARY(m32v, operator^, m32v, x ^ y)
    SIMD_UNARY(m32v, operator~, m32v, ~x)

    SIMD_INLINE uint32_t bitmask(const m32v &m) noexcept
    {
        uint32_t bits = 0;
        for (int i = 0; i < LANES; ++i)
        {
            bits |= (static_cast<uint32_t>(m.v[i]) >> 31U) << i;
        }
        return bits;
    }
    SIMD_INLINE bool any(const m32v &m) noexcept
    {
        int32_t r = 0;
        for (const int32_t lane : m.v)
        {
            r |= lane;
        }
        return r != 0;
    }
    SIMD_INLINE bool all(const m32v &m) noexcept
    {
        int32_t r = -1;
        for (const int32_t lane : m.v)
        {
            r &= lane;
        }
        return r != 0;
    }

    SIMD_COMMON(f32v, float)
    SIMD_COMMON(i32v, int32_t)
    SIMD_COMMON(u32v, uint32_t)

    // Bit casts and conversions.
    SIMD_INLINE f32v as_f32(const i32v &a) noexcept
    {
        return detail::cast<f32v>(a);
    }
    SIMD_INLINE f32v as_f32(const u32v &a) noexcept
    {
        return detail::cast<f32v>(a);
    }
    SIMD_INLINE i32v as_i32(const f32v &a) noexcept
    {
        return detail::cast<i32v>(a);
    }
    SIMD_INLINE i32v as_i32(const u32v &a) noexcept
    {
        return detail::cast<i32v>(a);
    }
    SIMD_INLINE u32v as_u32(const f32v &a) noexcept
    {
        return detail::cast<u32v>(a);
    }
    SIMD_INLINE u32v as_u32(const i32v &a) noexcept
    {
        return detail::cast<u32v>(a);
    }

    SIMD_UNARY(f32v, to_f32, i32v, static_cast<float>(x))

    namespace detail
    {
        SIMD_INLINE int32_t to_int(float x) noexcept
        {
            const bool in_range = x >= -2147483648.0f && x < 2147483648.0f;
            require(in_range);
            // C++ leaves the conversion of any other value undefined.
            return in_range ? static_cast<int32_t>(x) : std::numeric_limits<int32_t>::min();
        }
        // The nearest integer, ties to even. From 2^23 up, and for NaN, the value itself.
        SIMD_INLINE float nearest(float x) noexcept
        {
            // The sum has no fraction bits left, and the rounding mode is the default.
            const float shift = std::copysign(8388608.0f, x);
            return std::fabs(x) < 8388608.0f ? (x + shift) - shift : x;
        }
        // The sign of -0 stays.
        SIMD_INLINE float floor(float x) noexcept
        {
            const bool small = std::fabs(x) < 8388608.0f;
            const auto whole = static_cast<float>(static_cast<int32_t>(small ? x : 0.0f));
            return small ? std::copysign(whole > x ? whole - 1.0f : whole, x) : x;
        }
    } // namespace detail

    SIMD_UNARY(i32v, trunc_to_i32, f32v, detail::to_int(x))
    SIMD_UNARY(i32v, round_to_i32, f32v, detail::to_int(detail::nearest(x)))

    // Floats.
    SIMD_BINARY(f32v, operator+, f32v, x + y)
    SIMD_BINARY(f32v, operator-, f32v, x - y)
    SIMD_BINARY(f32v, operator*, f32v, (x * y))
    SIMD_BINARY(f32v, operator/, f32v, x / y)
    SIMD_UNARY(f32v, operator-, f32v, -x)
    SIMD_UNARY(f32v, abs, f32v, std::fabs(x))
    SIMD_UNARY(f32v, floor, f32v, detail::floor(x))
    SIMD_UNARY(f32v, sqrt, f32v, std::sqrt(x))

    namespace detail
    {
        // Lanes that wrap, as unsigned arithmetic does.
        template <class T> SIMD_INLINE T sum(T x, T y) noexcept
        {
            return static_cast<T>(static_cast<uint32_t>(x) + static_cast<uint32_t>(y));
        }
        template <class T> SIMD_INLINE T difference(T x, T y) noexcept
        {
            return static_cast<T>(static_cast<uint32_t>(x) - static_cast<uint32_t>(y));
        }
        template <class T> SIMD_INLINE T product(T x, T y) noexcept
        {
            return static_cast<T>(static_cast<uint32_t>(x) * static_cast<uint32_t>(y));
        }
        template <class T> SIMD_INLINE T shifted_left(T x, int count) noexcept
        {
            return static_cast<T>(static_cast<uint32_t>(x) << count);
        }
    } // namespace detail

    // Integers.
#define SIMD_INTEGER(V)                                                                                                \
    SIMD_BINARY(V, operator+, V, detail::sum(x, y))                                                                    \
    SIMD_BINARY(V, operator-, V, detail::difference(x, y))                                                             \
    SIMD_BINARY(V, operator*, V, detail::product(x, y))                                                                \
    SIMD_BINARY(V, operator&, V, (x & y))                                                                              \
    SIMD_BINARY(V, operator|, V, x | y)                                                                                \
    SIMD_BINARY(V, operator^, V, x ^ y)                                                                                \
    SIMD_UNARY(V, operator~, V, ~x)                                                                                    \
    SIMD_INLINE V operator<<(const V &a, int count) noexcept                                                           \
    {                                                                                                                  \
        return detail::lanes<V>([&](int i) { return detail::shifted_left(a.v[i], count); });                           \
    }                                                                                                                  \
    SIMD_INLINE V operator>>(const V &a, int count) noexcept                                                           \
    {                                                                                                                  \
        return detail::lanes<V>([&](int i) { return a.v[i] >> count; });                                               \
    }
    SIMD_INTEGER(i32v)
    SIMD_INTEGER(u32v)
    SIMD_UNARY(i32v, operator-, i32v, static_cast<int32_t>(0U - static_cast<uint32_t>(x)))
    SIMD_UNARY(i32v, abs, i32v, static_cast<int32_t>(x < 0 ? 0U - static_cast<uint32_t>(x) : static_cast<uint32_t>(x)))
#undef SIMD_INTEGER
#undef SIMD_COMMON

    namespace detail
    {
        SIMD_INLINE int32_t low16(int32_t x) noexcept
        {
            return static_cast<int16_t>(x);
        }
    } // namespace detail
    SIMD_BINARY(i32v, dot16, i32v, detail::sum((detail::low16(x) * detail::low16(y)), ((x >> 16) * (y >> 16))))
    SIMD_INLINE i32v lane_indices() noexcept
    {
        return detail::lanes<i32v>([](int i) { return i; });
    }

    // Memory.
    SIMD_INLINE Triple<f32v> load_deinterleaved3(const float *p) noexcept
    {
        return { detail::lanes<f32v>([p](int i) { return p[3 * i]; }),
                 detail::lanes<f32v>([p](int i) { return p[(3 * i) + 1]; }),
                 detail::lanes<f32v>([p](int i) { return p[(3 * i) + 2]; }) };
    }
    SIMD_INLINE void store_masked(float *p, const m32v &m, const f32v &a) noexcept
    {
        for (int i = 0; i < LANES; ++i)
        {
            if (m.v[i] != 0)
            {
                p[i] = a.v[i];
            }
        }
    }
    SIMD_INLINE void store_masked(int32_t *p, const m32v &m, const i32v &a) noexcept
    {
        for (int i = 0; i < LANES; ++i)
        {
            if (m.v[i] != 0)
            {
                p[i] = a.v[i];
            }
        }
    }
    SIMD_INLINE f32v gather(const float *base, const i32v &index) noexcept
    {
        return detail::gather<f32v>(base, index);
    }
    SIMD_INLINE i32v gather(const int32_t *base, const i32v &index) noexcept
    {
        return detail::gather<i32v>(base, index);
    }
    SIMD_INLINE Pair<f32v> gather_pair(const float *base, const i32v &index) noexcept
    {
        return { gather(base, index), gather(base + 1, index) };
    }
    SIMD_INLINE Pair<i32v> gather_pair(const int32_t *base, const i32v &index) noexcept
    {
        return { gather(base, index), gather(base + 1, index) };
    }

    // Rows and pairs.
    template <class At> SIMD_INLINE void load_rows4(const At &at, f32v (&out)[4]) noexcept
    {
        for (int i = 0; i < LANES; ++i)
        {
            const float *row = at(i);
            for (int c = 0; c < 4; ++c)
            {
                out[c].v[i] = row[c];
            }
        }
    }
    template <class At> SIMD_INLINE void load_rows3(const At &at, f32v (&out)[3]) noexcept
    {
        for (int i = 0; i < LANES; ++i)
        {
            const float *row = at(i);
            for (int c = 0; c < 3; ++c)
            {
                out[c].v[i] = row[c];
            }
        }
    }
    template <class At>
    SIMD_INLINE void sum_triples(const At &at, const TripleWeights *weights, int count, f32v (&out)[3]) noexcept
    {
        for (int i = 0; i < LANES; ++i)
        {
            float left[3] = {};
            float right[3] = {};
            for (int n = 0; n < count; ++n)
            {
                const float *from = at(n, i);
                for (int c = 0; c < 3; ++c)
                {
                    left[c] += from[c] * weights[n].left[i];
                    right[c] += from[c + 3] * weights[n].right[i];
                }
            }
            for (int c = 0; c < 3; ++c)
            {
                out[c].v[i] = left[c] + right[c];
            }
        }
    }
    template <class At> SIMD_INLINE auto load_pairs(const At &at) noexcept
    {
        using T = std::remove_cvref_t<decltype(*at(0))>;
        Pair<std::conditional_t<std::same_as<T, float>, f32v, i32v>> r;
        for (int i = 0; i < LANES; ++i)
        {
            const T *pair = at(i);
            r.first.v[i] = pair[0];
            r.second.v[i] = pair[1];
        }
        return r;
    }
    template <class To> SIMD_INLINE void store_rows8(const To &to, const u32v (&column)[8]) noexcept
    {
        for (int i = 0; i < LANES; ++i)
        {
            const uint32_t row[8] = { column[0].v[i], column[1].v[i], column[2].v[i], column[3].v[i],
                                      column[4].v[i], column[5].v[i], column[6].v[i], column[7].v[i] };
            std::memcpy(to(i), row, sizeof row);
        }
    }
    SIMD_INLINE Pair<f32v> load_interleaved2(const float *p) noexcept
    {
        return { detail::lanes<f32v>([p](int i) { return p[2 * i]; }),
                 detail::lanes<f32v>([p](int i) { return p[(2 * i) + 1]; }) };
    }
    SIMD_INLINE Pair<i32v> load_interleaved2(const int32_t *p) noexcept
    {
        return { detail::lanes<i32v>([p](int i) { return p[2 * i]; }),
                 detail::lanes<i32v>([p](int i) { return p[(2 * i) + 1]; }) };
    }
    SIMD_INLINE void store_interleaved2(int32_t *p, const i32v &a, const i32v &b) noexcept
    {
        for (int i = 0; i < LANES; ++i)
        {
            p[2 * i] = a.v[i];
            p[(2 * i) + 1] = b.v[i];
        }
    }
    SIMD_INLINE void store_compressed(uint32_t *p, const u32v &a, const m32v &m) noexcept
    {
        for (int i = 0; i < LANES; ++i)
        {
            *p = a.v[i];
            p += m.v[i] & 1;
        }
    }
    SIMD_INLINE void store_compressed(float *p, const f32v &a, const m32v &m) noexcept
    {
        for (int i = 0; i < LANES; ++i)
        {
            *p = a.v[i];
            p += m.v[i] & 1;
        }
    }
    SIMD_INLINE f32v load_expanded(const float *p, const m32v &m) noexcept
    {
        f32v r;
        for (int i = 0; i < LANES; ++i)
        {
            r.v[i] = m.v[i] != 0 ? *p : 0.0f;
            p += m.v[i] & 1;
        }
        return r;
    }

    struct f64v
    {
        double v[LANES];
#ifdef RASTERMINAL_CPU_ALL_LEVELS
        f64v() noexcept
        {
            for (int i = 0; i < LANES; ++i)
            {
                v[i] = detail::unset<int32_t>(i);
            }
        }
#else
        f64v() = default;
#endif
        // NOLINTNEXTLINE(google-explicit-constructor, hicpp-explicit-conversions): as f32v's
        SIMD_INLINE f64v(double s) noexcept // cppcheck-suppress noExplicitConstructor
        {
            for (double &lane : v)
            {
                lane = s;
            }
        }
        SIMD_INLINE explicit f64v(const i32v &a) noexcept { convert(a); }
        SIMD_INLINE explicit f64v(const f32v &a) noexcept { convert(a); }

      private:
        template <class V> SIMD_INLINE void convert(const V &a) noexcept
        {
            for (int i = 0; i < LANES; ++i)
            {
                v[i] = static_cast<double>(a.v[i]);
            }
        }
    };
    SIMD_BINARY(f64v, operator+, f64v, x + y)
    SIMD_BINARY(f64v, operator-, f64v, x - y)
    SIMD_BINARY(f64v, operator*, f64v, (x * y))
    SIMD_BINARY(f64v, operator/, f64v, x / y)
    SIMD_BINARY(m32v, operator==, f64v, x == y ? -1 : 0)
    SIMD_BINARY(m32v, operator<, f64v, x < y ? -1 : 0)
    SIMD_INLINE f64v max(const f64v &a, const f64v &b) noexcept
    {
        return detail::choose<uint64_t>(b < a, a, b);
    }
    SIMD_UNARY(f64v, abs, f64v, std::fabs(x))
    SIMD_UNARY(f32v, to_f32, f64v, static_cast<float>(x))
#undef SIMD_BINARY
#undef SIMD_UNARY
} // namespace simd
