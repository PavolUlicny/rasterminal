#pragma once

// The SIMD types on GCC and Clang vector extensions (simd.h states the semantics). Bit casts use
// the builtin rather than std::bit_cast: that template is defined before the per-ISA region, so
// in the avx2 level Clang rejects passing it 256-bit vectors across the ABI difference. Intrinsics
// cover what the extensions cannot express: square root, floor, float to int conversions with
// defined results out of range, gathers, masked stores and mask reductions. Without intrinsics
// for the target, those fall back to lane loops.

namespace simd
{
    using vf = float __attribute__((vector_size(32)));
    using vi = int32_t __attribute__((vector_size(32)));
    using vu = uint32_t __attribute__((vector_size(32)));

    namespace detail
    {
#ifdef RASTERMINAL_SIMD_SSE2
        struct f128x2
        {
            __m128 lo, hi;
        };
        struct i128x2
        {
            __m128i lo, hi;
        };
#elif defined(RASTERMINAL_SIMD_NEON)
        struct f128x2
        {
            float32x4_t lo, hi;
        };
        struct i128x2
        {
            int32x4_t lo, hi;
        };
#endif

        inline vu to_vu(vi v) noexcept
        {
            return __builtin_bit_cast(vu, v);
        }
        inline vi to_vi(vu v) noexcept
        {
            return __builtin_bit_cast(vi, v);
        }

        // GCC compares 256-bit vectors lane by lane in scalar code on a target without them, so
        // on the SSE2 and NEON levels it compares the 128-bit halves, which stay in vector
        // registers. Clang splits the 8-wide compare into halves itself, but given the halves it
        // merges them into one compare again, holds that 8-lane mask in 16-bit lanes, and
        // narrows and widens it around every use.
        template <class E, class V, class Compare> vi compare(V a, V b, Compare compare) noexcept
        {
#if (defined(RASTERMINAL_SIMD_SSE2) || defined(RASTERMINAL_SIMD_NEON)) && !defined(__clang__)
            // GCC ignores vector_size on an alias of a dependent type, but not on a member.
            struct Halves
            {
                E __attribute__((vector_size(16))) lo, hi;
            };
            using HalfMask = int32_t __attribute__((vector_size(16)));
            struct MaskHalves
            {
                HalfMask lo, hi;
            };
            const auto x = __builtin_bit_cast(Halves, a);
            const auto y = __builtin_bit_cast(Halves, b);
            return __builtin_bit_cast(vi, MaskHalves{ compare(x.lo, y.lo), compare(x.hi, y.hi) });
#else
            return compare(a, b);
#endif
        }

        // Clang turns a mask operation on two compares into one operation on an 8-lane boolean
        // vector, which it holds in 16-bit lanes on the SSE2 and NEON levels, so it narrows both
        // masks and widens the result again. Hiding one operand from the optimizer keeps the
        // masks in 32-bit lanes.
        inline vi opaque(vi v) noexcept
        {
#if defined(__clang__) && (defined(RASTERMINAL_SIMD_SSE2) || defined(RASTERMINAL_SIMD_NEON))
            auto h = __builtin_bit_cast(i128x2, v);
#ifdef RASTERMINAL_SIMD_SSE2
            // NOLINTNEXTLINE(hicpp-no-assembler) empty, it emits no instruction
            asm("" : "+x"(h.lo), "+x"(h.hi));
#else
            // NOLINTNEXTLINE(hicpp-no-assembler) empty, it emits no instruction
            asm("" : "+w"(h.lo), "+w"(h.hi));
#endif
            return __builtin_bit_cast(vi, h);
#else
            return v;
#endif
        }
    } // namespace detail

    // The alignment is spelled out because Microsoft's library headers set #pragma pack(8), which
    // caps a vector member's natural alignment inside std::array but not an explicit one.
    struct alignas(vi) m32x8
    {
        vi v{};
    };

    // The broadcasting constructors are implicit so scalars mix with vectors in expressions, as
    // the shared math needs. The integer ones take integers only, so a float literal converts to
    // f32x8 alone and calls such as select(m, 0.5f, x) are not ambiguous.
    // NOLINTBEGIN(google-explicit-constructor, hicpp-explicit-conversions)
    struct alignas(vf) f32x8
    {
        vf v{};
        f32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        f32x8(float s) noexcept : v{ s, s, s, s, s, s, s, s } {}
        explicit f32x8(vf x) noexcept : v(x) {}
    };

    struct alignas(vi) i32x8
    {
        vi v{};
        i32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> i32x8(T s) noexcept : v(vi{} + static_cast<int32_t>(s)) {}
        explicit i32x8(vi x) noexcept : v(x) {}
    };

    struct alignas(vu) u32x8
    {
        vu v{};
        u32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> u32x8(T s) noexcept : v(vu{} + static_cast<uint32_t>(s)) {}
        explicit u32x8(vu x) noexcept : v(x) {}
    };
    // NOLINTEND(google-explicit-constructor, hicpp-explicit-conversions)

    // Masks.

    inline m32x8 operator&(const m32x8 &a, const m32x8 &b) noexcept
    {
        return m32x8{ a.v & detail::opaque(b.v) };
    }
    inline m32x8 operator|(const m32x8 &a, const m32x8 &b) noexcept
    {
        return m32x8{ a.v | detail::opaque(b.v) };
    }
    inline m32x8 operator^(const m32x8 &a, const m32x8 &b) noexcept
    {
        return m32x8{ a.v ^ detail::opaque(b.v) };
    }
    inline m32x8 operator~(const m32x8 &a) noexcept
    {
        return m32x8{ ~a.v };
    }

    // Bit i is lane i's sign bit.
    inline uint32_t bitmask(const m32x8 &m) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return static_cast<uint32_t>(_mm256_movemask_ps(__builtin_bit_cast(__m256, m.v)));
#elif defined(RASTERMINAL_SIMD_SSE2)
        const auto h = __builtin_bit_cast(detail::f128x2, m.v);
        return static_cast<uint32_t>(_mm_movemask_ps(h.lo)) | (static_cast<uint32_t>(_mm_movemask_ps(h.hi)) << 4u);
#elif defined(RASTERMINAL_SIMD_NEON)
        // Each lane's sign bit shifts down to bit 0, then up to its lane's place, and an add
        // across the lanes gathers the eight bits.
        const auto h = __builtin_bit_cast(detail::i128x2, m.v);
        const int32x4_t low = { 0, 1, 2, 3 };
        const int32x4_t high = { 4, 5, 6, 7 };
        const uint32x4_t lo = vshlq_u32(vshrq_n_u32(vreinterpretq_u32_s32(h.lo), 31), low);
        const uint32x4_t hi = vshlq_u32(vshrq_n_u32(vreinterpretq_u32_s32(h.hi), 31), high);
        return vaddvq_u32(vorrq_u32(lo, hi));
#else
        uint32_t bits = 0;
        for (int i = 0; i < 8; ++i)
        {
            bits |= static_cast<uint32_t>(m.v[i] < 0) << i;
        }
        return bits;
#endif
    }
    // A lane's sign bit is set when the lane is negative, so NEON reduces to the smallest or the
    // largest lane.
    inline bool any(const m32x8 &m) noexcept
    {
#ifdef RASTERMINAL_SIMD_NEON
        const auto h = __builtin_bit_cast(detail::i128x2, m.v);
        return vminvq_s32(vminq_s32(h.lo, h.hi)) < 0;
#else
        return bitmask(m) != 0;
#endif
    }
    inline bool all(const m32x8 &m) noexcept
    {
#ifdef RASTERMINAL_SIMD_NEON
        const auto h = __builtin_bit_cast(detail::i128x2, m.v);
        return vmaxvq_s32(vmaxq_s32(h.lo, h.hi)) < 0;
#else
        return bitmask(m) == 0xffu;
#endif
    }

    // Bit casts and conversions.

    inline f32x8 as_f32(const i32x8 &a) noexcept
    {
        return f32x8(__builtin_bit_cast(vf, a.v));
    }
    inline f32x8 as_f32(const u32x8 &a) noexcept
    {
        return f32x8(__builtin_bit_cast(vf, a.v));
    }
    inline i32x8 as_i32(const f32x8 &a) noexcept
    {
        return i32x8(__builtin_bit_cast(vi, a.v));
    }
    inline i32x8 as_i32(const u32x8 &a) noexcept
    {
        return i32x8(detail::to_vi(a.v));
    }
    inline u32x8 as_u32(const f32x8 &a) noexcept
    {
        return u32x8(__builtin_bit_cast(vu, a.v));
    }
    inline u32x8 as_u32(const i32x8 &a) noexcept
    {
        return u32x8(detail::to_vu(a.v));
    }

    // GCC converts a 256-bit vector lane by lane in scalar code on NEON.
    inline f32x8 to_f32(const i32x8 &a) noexcept
    {
#ifdef RASTERMINAL_SIMD_NEON
        const auto h = __builtin_bit_cast(detail::i128x2, a.v);
        return f32x8(__builtin_bit_cast(vf, detail::f128x2{ vcvtq_f32_s32(h.lo), vcvtq_f32_s32(h.hi) }));
#else
        return f32x8(__builtin_convertvector(a.v, vf));
#endif
    }

    // Rounds toward zero.
    inline i32x8 trunc_to_i32(const f32x8 &a) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return i32x8(__builtin_bit_cast(vi, _mm256_cvttps_epi32(__builtin_bit_cast(__m256, a.v))));
#elif defined(RASTERMINAL_SIMD_SSE2)
        const auto h = __builtin_bit_cast(detail::f128x2, a.v);
        return i32x8(__builtin_bit_cast(vi, detail::i128x2{ _mm_cvttps_epi32(h.lo), _mm_cvttps_epi32(h.hi) }));
#elif defined(RASTERMINAL_SIMD_NEON)
        const auto h = __builtin_bit_cast(detail::f128x2, a.v);
        return i32x8(__builtin_bit_cast(vi, detail::i128x2{ vcvtq_s32_f32(h.lo), vcvtq_s32_f32(h.hi) }));
#else
        vi r{};
        for (int i = 0; i < 8; ++i)
        {
            const float x = a.v[i];
            r[i] = x >= -2147483648.0f && x < 2147483648.0f ? static_cast<int32_t>(x)
                                                            : std::numeric_limits<int32_t>::min();
        }
        return i32x8(r);
#endif
    }

    // Rounds to nearest, ties to even (the default rounding mode, which the program never changes).
    // cppcheck-suppress unusedFunction -- only tests call it.
    inline i32x8 round_to_i32(const f32x8 &a) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return i32x8(__builtin_bit_cast(vi, _mm256_cvtps_epi32(__builtin_bit_cast(__m256, a.v))));
#elif defined(RASTERMINAL_SIMD_SSE2)
        const auto h = __builtin_bit_cast(detail::f128x2, a.v);
        return i32x8(__builtin_bit_cast(vi, detail::i128x2{ _mm_cvtps_epi32(h.lo), _mm_cvtps_epi32(h.hi) }));
#elif defined(RASTERMINAL_SIMD_NEON)
        const auto h = __builtin_bit_cast(detail::f128x2, a.v);
        return i32x8(__builtin_bit_cast(vi, detail::i128x2{ vcvtnq_s32_f32(h.lo), vcvtnq_s32_f32(h.hi) }));
#else
        vi r{};
        for (int i = 0; i < 8; ++i)
        {
            const float x = __builtin_rintf(a.v[i]);
            r[i] = x >= -2147483648.0f && x < 2147483648.0f ? static_cast<int32_t>(x)
                                                            : std::numeric_limits<int32_t>::min();
        }
        return i32x8(r);
#endif
    }

    // Floats.

    inline f32x8 operator+(const f32x8 &a, const f32x8 &b) noexcept
    {
        return f32x8(a.v + b.v);
    }
    inline f32x8 operator-(const f32x8 &a, const f32x8 &b) noexcept
    {
        return f32x8(a.v - b.v);
    }
    inline f32x8 operator*(const f32x8 &a, const f32x8 &b) noexcept
    {
        return f32x8(a.v * b.v);
    }
    inline f32x8 operator/(const f32x8 &a, const f32x8 &b) noexcept
    {
        return f32x8(a.v / b.v);
    }
    inline f32x8 operator-(const f32x8 &a) noexcept
    {
        return f32x8(-a.v);
    }

    inline m32x8 operator==(const f32x8 &a, const f32x8 &b) noexcept
    {
        return m32x8{ detail::compare<float>(a.v, b.v, [](auto x, auto y) { return x == y; }) };
    }
    inline m32x8 operator!=(const f32x8 &a, const f32x8 &b) noexcept
    {
        return m32x8{ detail::compare<float>(a.v, b.v, [](auto x, auto y) { return x != y; }) };
    }
    inline m32x8 operator<(const f32x8 &a, const f32x8 &b) noexcept
    {
        return m32x8{ detail::compare<float>(a.v, b.v, [](auto x, auto y) { return x < y; }) };
    }
    inline m32x8 operator<=(const f32x8 &a, const f32x8 &b) noexcept
    {
        return m32x8{ detail::compare<float>(a.v, b.v, [](auto x, auto y) { return x <= y; }) };
    }
    inline m32x8 operator>(const f32x8 &a, const f32x8 &b) noexcept
    {
        return m32x8{ detail::compare<float>(a.v, b.v, [](auto x, auto y) { return x > y; }) };
    }
    inline m32x8 operator>=(const f32x8 &a, const f32x8 &b) noexcept
    {
        return m32x8{ detail::compare<float>(a.v, b.v, [](auto x, auto y) { return x >= y; }) };
    }

    // AVX2's blend reads each lane's sign bit alone, which a mask's lanes agree with. minps and
    // maxps return their second operand unless the first compares less (greater), as simd.h's
    // min and max do. NEON's vminq_f32 and vmaxq_f32 return NaN for a NaN in either input, so it
    // compares and selects.
    inline f32x8 select(const m32x8 &m, const f32x8 &a, const f32x8 &b) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return f32x8(__builtin_bit_cast(
            vf, _mm256_blendv_ps(
                    __builtin_bit_cast(__m256, b.v), __builtin_bit_cast(__m256, a.v), __builtin_bit_cast(__m256, m.v)
                )
        ));
#else
        const vi bits = (__builtin_bit_cast(vi, a.v) & m.v) | (__builtin_bit_cast(vi, b.v) & ~m.v);
        return f32x8(__builtin_bit_cast(vf, bits));
#endif
    }
    // NOLINTBEGIN(portability-simd-intrinsics): this header is the portable layer the check asks for.
    inline f32x8 min(const f32x8 &a, const f32x8 &b) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return f32x8(
            __builtin_bit_cast(vf, _mm256_min_ps(__builtin_bit_cast(__m256, a.v), __builtin_bit_cast(__m256, b.v)))
        );
#elif defined(RASTERMINAL_SIMD_SSE2)
        const auto x = __builtin_bit_cast(detail::f128x2, a.v);
        const auto y = __builtin_bit_cast(detail::f128x2, b.v);
        return f32x8(__builtin_bit_cast(vf, detail::f128x2{ _mm_min_ps(x.lo, y.lo), _mm_min_ps(x.hi, y.hi) }));
#else
        return select(a < b, a, b);
#endif
    }
    inline f32x8 max(const f32x8 &a, const f32x8 &b) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return f32x8(
            __builtin_bit_cast(vf, _mm256_max_ps(__builtin_bit_cast(__m256, a.v), __builtin_bit_cast(__m256, b.v)))
        );
#elif defined(RASTERMINAL_SIMD_SSE2)
        const auto x = __builtin_bit_cast(detail::f128x2, a.v);
        const auto y = __builtin_bit_cast(detail::f128x2, b.v);
        return f32x8(__builtin_bit_cast(vf, detail::f128x2{ _mm_max_ps(x.lo, y.lo), _mm_max_ps(x.hi, y.hi) }));
#else
        return select(a > b, a, b);
#endif
    }
    // NOLINTEND(portability-simd-intrinsics)
    inline f32x8 abs(const f32x8 &a) noexcept
    {
        return f32x8(__builtin_bit_cast(vf, __builtin_bit_cast(vi, a.v) & 0x7fffffff));
    }

    inline f32x8 floor(const f32x8 &a) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return f32x8(__builtin_bit_cast(
            vf, _mm256_round_ps(__builtin_bit_cast(__m256, a.v), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)
        ));
#elif defined(RASTERMINAL_SIMD_NEON)
        const auto h = __builtin_bit_cast(detail::f128x2, a.v);
        return f32x8(__builtin_bit_cast(vf, detail::f128x2{ vrndmq_f32(h.lo), vrndmq_f32(h.hi) }));
#else
        // Values at or above 2^23 in magnitude are integers already; so are infinities, and NaN
        // stays itself. Converting only the small ones keeps the conversion in range. ORing in
        // the input's sign keeps -0 and makes no other change: a negative input's floor is
        // negative already.
        const m32x8 small = abs(a) < f32x8(8388608.0f);
        const f32x8 t(__builtin_convertvector(__builtin_convertvector(select(small, a, 0.0f).v, vi), vf));
        const f32x8 r = select(t > a, t - 1.0f, t);
        const vi sign = __builtin_bit_cast(vi, a.v) & std::numeric_limits<int32_t>::min();
        return select(small, f32x8(__builtin_bit_cast(vf, __builtin_bit_cast(vi, r.v) | sign)), a);
#endif
    }

    inline f32x8 sqrt(const f32x8 &a) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return f32x8(__builtin_bit_cast(vf, _mm256_sqrt_ps(__builtin_bit_cast(__m256, a.v))));
#elif defined(RASTERMINAL_SIMD_SSE2)
        const auto h = __builtin_bit_cast(detail::f128x2, a.v);
        return f32x8(__builtin_bit_cast(vf, detail::f128x2{ _mm_sqrt_ps(h.lo), _mm_sqrt_ps(h.hi) }));
#elif defined(RASTERMINAL_SIMD_NEON)
        const auto h = __builtin_bit_cast(detail::f128x2, a.v);
        return f32x8(__builtin_bit_cast(vf, detail::f128x2{ vsqrtq_f32(h.lo), vsqrtq_f32(h.hi) }));
#else
        vf r{};
        for (int i = 0; i < 8; ++i)
        {
            r[i] = __builtin_sqrtf(a.v[i]);
        }
        return f32x8(r);
#endif
    }

    // Signed integers.

    inline i32x8 operator+(const i32x8 &a, const i32x8 &b) noexcept
    {
        return i32x8(detail::to_vi(detail::to_vu(a.v) + detail::to_vu(b.v)));
    }
    inline i32x8 operator-(const i32x8 &a, const i32x8 &b) noexcept
    {
        return i32x8(detail::to_vi(detail::to_vu(a.v) - detail::to_vu(b.v)));
    }
    inline i32x8 operator*(const i32x8 &a, const i32x8 &b) noexcept
    {
        return i32x8(detail::to_vi(detail::to_vu(a.v) * detail::to_vu(b.v)));
    }
    inline i32x8 operator-(const i32x8 &a) noexcept
    {
        return i32x8(detail::to_vi(-detail::to_vu(a.v)));
    }
    inline i32x8 operator&(const i32x8 &a, const i32x8 &b) noexcept
    {
        return i32x8(a.v & b.v);
    }
    inline i32x8 operator|(const i32x8 &a, const i32x8 &b) noexcept
    {
        return i32x8(a.v | b.v);
    }
    inline i32x8 operator^(const i32x8 &a, const i32x8 &b) noexcept
    {
        return i32x8(a.v ^ b.v);
    }
    inline i32x8 operator~(const i32x8 &a) noexcept
    {
        return i32x8(~a.v);
    }
    inline i32x8 operator<<(const i32x8 &a, int count) noexcept
    {
        return i32x8(detail::to_vi(detail::to_vu(a.v) << count));
    }
    // Arithmetic: copies the sign bit in.
    inline i32x8 operator>>(const i32x8 &a, int count) noexcept
    {
        return i32x8(a.v >> count);
    }

    inline m32x8 operator==(const i32x8 &a, const i32x8 &b) noexcept
    {
        return m32x8{ detail::compare<int32_t>(a.v, b.v, [](auto x, auto y) { return x == y; }) };
    }
    inline m32x8 operator!=(const i32x8 &a, const i32x8 &b) noexcept
    {
        return m32x8{ detail::compare<int32_t>(a.v, b.v, [](auto x, auto y) { return x != y; }) };
    }
    inline m32x8 operator<(const i32x8 &a, const i32x8 &b) noexcept
    {
        return m32x8{ detail::compare<int32_t>(a.v, b.v, [](auto x, auto y) { return x < y; }) };
    }
    inline m32x8 operator<=(const i32x8 &a, const i32x8 &b) noexcept
    {
        return m32x8{ detail::compare<int32_t>(a.v, b.v, [](auto x, auto y) { return x <= y; }) };
    }
    inline m32x8 operator>(const i32x8 &a, const i32x8 &b) noexcept
    {
        return m32x8{ detail::compare<int32_t>(a.v, b.v, [](auto x, auto y) { return x > y; }) };
    }
    inline m32x8 operator>=(const i32x8 &a, const i32x8 &b) noexcept
    {
        return m32x8{ detail::compare<int32_t>(a.v, b.v, [](auto x, auto y) { return x >= y; }) };
    }

    inline i32x8 select(const m32x8 &m, const i32x8 &a, const i32x8 &b) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return i32x8(__builtin_bit_cast(
            vi, _mm256_blendv_epi8(
                    __builtin_bit_cast(__m256i, b.v), __builtin_bit_cast(__m256i, a.v), __builtin_bit_cast(__m256i, m.v)
                )
        ));
#else
        return i32x8((a.v & m.v) | (b.v & ~m.v));
#endif
    }
    // NOLINTBEGIN(portability-simd-intrinsics)
    inline i32x8 min(const i32x8 &a, const i32x8 &b) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return i32x8(
            __builtin_bit_cast(vi, _mm256_min_epi32(__builtin_bit_cast(__m256i, a.v), __builtin_bit_cast(__m256i, b.v)))
        );
#else
        return select(a < b, a, b);
#endif
    }
    inline i32x8 max(const i32x8 &a, const i32x8 &b) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return i32x8(
            __builtin_bit_cast(vi, _mm256_max_epi32(__builtin_bit_cast(__m256i, a.v), __builtin_bit_cast(__m256i, b.v)))
        );
#else
        return select(a > b, a, b);
#endif
    }
    // NOLINTEND(portability-simd-intrinsics)
    // INT32_MIN stays INT32_MIN.
    inline i32x8 abs(const i32x8 &a) noexcept
    {
        return select(a < 0, -a, a);
    }

    // Unsigned integers.

    inline u32x8 operator+(const u32x8 &a, const u32x8 &b) noexcept
    {
        return u32x8(a.v + b.v);
    }
    inline u32x8 operator-(const u32x8 &a, const u32x8 &b) noexcept
    {
        return u32x8(a.v - b.v);
    }
    inline u32x8 operator*(const u32x8 &a, const u32x8 &b) noexcept
    {
        return u32x8(a.v * b.v);
    }
    inline u32x8 operator&(const u32x8 &a, const u32x8 &b) noexcept
    {
        return u32x8(a.v & b.v);
    }
    inline u32x8 operator|(const u32x8 &a, const u32x8 &b) noexcept
    {
        return u32x8(a.v | b.v);
    }
    inline u32x8 operator^(const u32x8 &a, const u32x8 &b) noexcept
    {
        return u32x8(a.v ^ b.v);
    }
    inline u32x8 operator~(const u32x8 &a) noexcept
    {
        return u32x8(~a.v);
    }
    inline u32x8 operator<<(const u32x8 &a, int count) noexcept
    {
        return u32x8(a.v << count);
    }
    // Logical: shifts zeros in.
    inline u32x8 operator>>(const u32x8 &a, int count) noexcept
    {
        return u32x8(a.v >> count);
    }

    inline m32x8 operator==(const u32x8 &a, const u32x8 &b) noexcept
    {
        return m32x8{ detail::compare<uint32_t>(a.v, b.v, [](auto x, auto y) { return x == y; }) };
    }
    inline m32x8 operator!=(const u32x8 &a, const u32x8 &b) noexcept
    {
        return m32x8{ detail::compare<uint32_t>(a.v, b.v, [](auto x, auto y) { return x != y; }) };
    }
    inline m32x8 operator<(const u32x8 &a, const u32x8 &b) noexcept
    {
        return m32x8{ detail::compare<uint32_t>(a.v, b.v, [](auto x, auto y) { return x < y; }) };
    }
    inline m32x8 operator<=(const u32x8 &a, const u32x8 &b) noexcept
    {
        return m32x8{ detail::compare<uint32_t>(a.v, b.v, [](auto x, auto y) { return x <= y; }) };
    }
    inline m32x8 operator>(const u32x8 &a, const u32x8 &b) noexcept
    {
        return m32x8{ detail::compare<uint32_t>(a.v, b.v, [](auto x, auto y) { return x > y; }) };
    }
    inline m32x8 operator>=(const u32x8 &a, const u32x8 &b) noexcept
    {
        return m32x8{ detail::compare<uint32_t>(a.v, b.v, [](auto x, auto y) { return x >= y; }) };
    }

    inline u32x8 select(const m32x8 &m, const u32x8 &a, const u32x8 &b) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return u32x8(__builtin_bit_cast(
            vu, _mm256_blendv_epi8(
                    __builtin_bit_cast(__m256i, b.v), __builtin_bit_cast(__m256i, a.v), __builtin_bit_cast(__m256i, m.v)
                )
        ));
#else
        return u32x8(detail::to_vu((detail::to_vi(a.v) & m.v) | (detail::to_vi(b.v) & ~m.v)));
#endif
    }
    // NOLINTBEGIN(portability-simd-intrinsics)
    inline u32x8 min(const u32x8 &a, const u32x8 &b) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return u32x8(
            __builtin_bit_cast(vu, _mm256_min_epu32(__builtin_bit_cast(__m256i, a.v), __builtin_bit_cast(__m256i, b.v)))
        );
#else
        return select(a < b, a, b);
#endif
    }
    inline u32x8 max(const u32x8 &a, const u32x8 &b) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return u32x8(
            __builtin_bit_cast(vu, _mm256_max_epu32(__builtin_bit_cast(__m256i, a.v), __builtin_bit_cast(__m256i, b.v)))
        );
#else
        return select(a > b, a, b);
#endif
    }
    // NOLINTEND(portability-simd-intrinsics)

    // Memory.

    inline f32x8 load(const float *p) noexcept
    {
        vf v{};
        std::memcpy(&v, __builtin_assume_aligned(p, 32), sizeof v);
        return f32x8(v);
    }
    inline i32x8 load(const int32_t *p) noexcept
    {
        vi v{};
        std::memcpy(&v, __builtin_assume_aligned(p, 32), sizeof v);
        return i32x8(v);
    }
    inline u32x8 load(const uint32_t *p) noexcept
    {
        vu v{};
        std::memcpy(&v, __builtin_assume_aligned(p, 32), sizeof v);
        return u32x8(v);
    }
    inline f32x8 loadu(const float *p) noexcept
    {
        vf v{};
        std::memcpy(&v, p, sizeof v);
        return f32x8(v);
    }
    inline i32x8 loadu(const int32_t *p) noexcept
    {
        vi v{};
        std::memcpy(&v, p, sizeof v);
        return i32x8(v);
    }
    inline u32x8 loadu(const uint32_t *p) noexcept
    {
        vu v{};
        std::memcpy(&v, p, sizeof v);
        return u32x8(v);
    }

    inline void store(float *p, const f32x8 &a) noexcept
    {
        std::memcpy(__builtin_assume_aligned(p, 32), &a.v, sizeof a.v);
    }
    inline void store(int32_t *p, const i32x8 &a) noexcept
    {
        std::memcpy(__builtin_assume_aligned(p, 32), &a.v, sizeof a.v);
    }
    inline void store(uint32_t *p, const u32x8 &a) noexcept
    {
        std::memcpy(__builtin_assume_aligned(p, 32), &a.v, sizeof a.v);
    }
    inline void storeu(float *p, const f32x8 &a) noexcept
    {
        std::memcpy(p, &a.v, sizeof a.v);
    }
    inline void storeu(int32_t *p, const i32x8 &a) noexcept
    {
        std::memcpy(p, &a.v, sizeof a.v);
    }
    inline void storeu(uint32_t *p, const u32x8 &a) noexcept
    {
        std::memcpy(p, &a.v, sizeof a.v);
    }

    template <class V> struct Triple
    {
        V first, second, third;
    };

    // Lane i of `first`, `second` and `third` is p[3 i], p[3 i + 1] and p[3 i + 2]: the 24 floats
    // from p, which needs no alignment.
    inline Triple<f32x8> load_deinterleaved3(const float *p) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        // Each result's elements lie in distinct lanes of the three loads, so two blends gather
        // them into one vector and a permute orders them.
        const __m256 a = _mm256_loadu_ps(p);
        const __m256 b = _mm256_loadu_ps(p + 8);
        const __m256 c = _mm256_loadu_ps(p + 16);
        const __m256 first = _mm256_blend_ps(_mm256_blend_ps(a, b, 0x92), c, 0x24);
        const __m256 second = _mm256_blend_ps(_mm256_blend_ps(a, b, 0x24), c, 0x49);
        const __m256 third = _mm256_blend_ps(_mm256_blend_ps(a, b, 0x49), c, 0x92);
        return {
            f32x8(__builtin_bit_cast(vf, _mm256_permutevar8x32_ps(first, _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5)))),
            f32x8(__builtin_bit_cast(vf, _mm256_permutevar8x32_ps(second, _mm256_setr_epi32(1, 4, 7, 2, 5, 0, 3, 6)))),
            f32x8(__builtin_bit_cast(vf, _mm256_permutevar8x32_ps(third, _mm256_setr_epi32(2, 5, 0, 3, 6, 1, 4, 7))))
        };
#elif defined(RASTERMINAL_SIMD_SSE2)
        // Per half, from x = p[0..3], y = p[4..7] and z = p[8..11].
        const auto half = [](const float *q, __m128 &first, __m128 &second, __m128 &third)
        {
            const __m128 x = _mm_loadu_ps(q);
            const __m128 y = _mm_loadu_ps(q + 4);
            const __m128 z = _mm_loadu_ps(q + 8);
            first = _mm_shuffle_ps(x, _mm_shuffle_ps(y, z, _MM_SHUFFLE(1, 0, 0, 2)), _MM_SHUFFLE(3, 0, 3, 0));
            second = _mm_shuffle_ps(
                _mm_shuffle_ps(x, y, _MM_SHUFFLE(0, 0, 1, 1)), _mm_shuffle_ps(y, z, _MM_SHUFFLE(2, 2, 3, 3)),
                _MM_SHUFFLE(2, 0, 2, 0)
            );
            third = _mm_shuffle_ps(_mm_shuffle_ps(x, y, _MM_SHUFFLE(1, 1, 2, 2)), z, _MM_SHUFFLE(3, 0, 2, 0));
        };
        detail::f128x2 first{};
        detail::f128x2 second{};
        detail::f128x2 third{};
        half(p, first.lo, second.lo, third.lo);
        half(p + 12, first.hi, second.hi, third.hi);
        return { f32x8(__builtin_bit_cast(vf, first)), f32x8(__builtin_bit_cast(vf, second)),
                 f32x8(__builtin_bit_cast(vf, third)) };
#elif defined(RASTERMINAL_SIMD_NEON)
        const float32x4x3_t lo = vld3q_f32(p);
        const float32x4x3_t hi = vld3q_f32(p + 12);
        return { f32x8(__builtin_bit_cast(vf, detail::f128x2{ lo.val[0], hi.val[0] })),
                 f32x8(__builtin_bit_cast(vf, detail::f128x2{ lo.val[1], hi.val[1] })),
                 f32x8(__builtin_bit_cast(vf, detail::f128x2{ lo.val[2], hi.val[2] })) };
#else
        vf first{};
        vf second{};
        vf third{};
        for (int i = 0; i < 8; ++i)
        {
            first[i] = p[3 * i];
            second[i] = p[(3 * i) + 1];
            third[i] = p[(3 * i) + 2];
        }
        return { f32x8(first), f32x8(second), f32x8(third) };
#endif
    }

    // Lane i goes to p[i] where the mask selects it. No alignment needed.
    inline void store_masked(float *p, const m32x8 &m, const f32x8 &a) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        _mm256_maskstore_ps(p, __builtin_bit_cast(__m256i, m.v), __builtin_bit_cast(__m256, a.v));
#else
        for (int i = 0; i < 8; ++i)
        {
            if (m.v[i] < 0)
            {
                p[i] = a.v[i];
            }
        }
#endif
    }
    inline void store_masked(int32_t *p, const m32x8 &m, const i32x8 &a) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        _mm256_maskstore_epi32(p, __builtin_bit_cast(__m256i, m.v), __builtin_bit_cast(__m256i, a.v));
#else
        for (int i = 0; i < 8; ++i)
        {
            if (m.v[i] < 0)
            {
                p[i] = a.v[i];
            }
        }
#endif
    }

    // Lane i is base[index lane i].
    inline f32x8 gather(const float *base, const i32x8 &index) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return f32x8(__builtin_bit_cast(vf, _mm256_i32gather_ps(base, __builtin_bit_cast(__m256i, index.v), 4)));
#else
        const vi &i = index.v;
        return f32x8(vf{ base[i[0]], base[i[1]], base[i[2]], base[i[3]], base[i[4]], base[i[5]], base[i[6]],
                         base[i[7]] });
#endif
    }
    inline i32x8 gather(const int32_t *base, const i32x8 &index) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        return i32x8(__builtin_bit_cast(vi, _mm256_i32gather_epi32(base, __builtin_bit_cast(__m256i, index.v), 4)));
#else
        const vi &i = index.v;
        return i32x8(vi{ base[i[0]], base[i[1]], base[i[2]], base[i[3]], base[i[4]], base[i[5]], base[i[6]],
                         base[i[7]] });
#endif
    }

    template <class V> struct Pair
    {
        V first, second;
    };

    // Lane i of `first` is base[index lane i] and of `second` base[index lane i + 1]. AVX2 reads
    // each lane's two elements as one 64-bit element: two 4-lane gathers instead of two 8-lane ones.
    inline Pair<i32x8> gather_pair(const int32_t *base, const i32x8 &index) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        // Lanes 0, 1, 4 and 5 go to the first gather, so each 128-bit half of the two results
        // holds four consecutive lanes and an in-lane shuffle separates the elements.
        const __m256i order = _mm256_permute4x64_epi64(__builtin_bit_cast(__m256i, index.v), 0xd8);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the gather reads raw 64-bit elements
        const auto *pairs = reinterpret_cast<const long long *>(base);
        const __m256 low = _mm256_castsi256_ps(_mm256_i32gather_epi64(pairs, _mm256_castsi256_si128(order), 4));
        const __m256 high = _mm256_castsi256_ps(_mm256_i32gather_epi64(pairs, _mm256_extracti128_si256(order, 1), 4));
        return { i32x8(__builtin_bit_cast(vi, _mm256_shuffle_ps(low, high, 0x88))),
                 i32x8(__builtin_bit_cast(vi, _mm256_shuffle_ps(low, high, 0xdd))) };
#else
        const vi &i = index.v;
        return { i32x8(vi{ base[i[0]], base[i[1]], base[i[2]], base[i[3]], base[i[4]], base[i[5]], base[i[6]],
                           base[i[7]] }),
                 i32x8(vi{ base[i[0] + 1], base[i[1] + 1], base[i[2] + 1], base[i[3] + 1], base[i[4] + 1],
                           base[i[5] + 1], base[i[6] + 1], base[i[7] + 1] }) };
#endif
    }
    inline Pair<f32x8> gather_pair(const float *base, const i32x8 &index) noexcept
    {
#ifdef RASTERMINAL_SIMD_AVX2
        const __m256i order = _mm256_permute4x64_epi64(__builtin_bit_cast(__m256i, index.v), 0xd8);
        // The gather moves each pair's bits as one 64-bit element and no double arithmetic sees them.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        const auto *pairs = reinterpret_cast<const double *>(base); // cppcheck-suppress invalidPointerCast
        const __m256 low = _mm256_castpd_ps(_mm256_i32gather_pd(pairs, _mm256_castsi256_si128(order), 4));
        const __m256 high = _mm256_castpd_ps(_mm256_i32gather_pd(pairs, _mm256_extracti128_si256(order, 1), 4));
        return { f32x8(__builtin_bit_cast(vf, _mm256_shuffle_ps(low, high, 0x88))),
                 f32x8(__builtin_bit_cast(vf, _mm256_shuffle_ps(low, high, 0xdd))) };
#else
        const vi &i = index.v;
        return { f32x8(vf{ base[i[0]], base[i[1]], base[i[2]], base[i[3]], base[i[4]], base[i[5]], base[i[6]],
                           base[i[7]] }),
                 f32x8(vf{ base[i[0] + 1], base[i[1] + 1], base[i[2] + 1], base[i[3] + 1], base[i[4] + 1],
                           base[i[5] + 1], base[i[6] + 1], base[i[7] + 1] }) };
#endif
    }
} // namespace simd
