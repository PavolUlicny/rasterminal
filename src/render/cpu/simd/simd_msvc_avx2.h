#pragma once

// The SIMD types on MSVC with AVX2 intrinsics (simd.h states the semantics), one intrinsic per
// operation where AVX2 has one.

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
        uint32_t v[8]{};
        u32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> u32x8(T s) noexcept;
    };

    namespace detail
    {
        inline __m256 raw(const f32x8 &a) noexcept
        {
            return _mm256_loadu_ps(a.v);
        }
        inline __m256i raw(const i32x8 &a) noexcept
        {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.v));
        }
        inline __m256i raw(const u32x8 &a) noexcept
        {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.v));
        }
        inline __m256i raw(const m32x8 &a) noexcept
        {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.v));
        }
        inline f32x8 f(__m256 r) noexcept
        {
            f32x8 a;
            _mm256_storeu_ps(a.v, r);
            return a;
        }
        inline i32x8 i(__m256i r) noexcept
        {
            i32x8 a;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(a.v), r);
            return a;
        }
        inline u32x8 u(__m256i r) noexcept
        {
            u32x8 a;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(a.v), r);
            return a;
        }
        inline m32x8 m(__m256i r) noexcept
        {
            m32x8 a;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(a.v), r);
            return a;
        }
    } // namespace detail
#else
    struct m32x8
    {
        __m256i v{};
    };
    struct f32x8
    {
        __m256 v{};
        f32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        f32x8(float s) noexcept;
    };
    struct i32x8
    {
        __m256i v{};
        i32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> i32x8(T s) noexcept;
    };
    struct u32x8
    {
        __m256i v{};
        u32x8() = default;
        // cppcheck-suppress noExplicitConstructor
        template <std::integral T> u32x8(T s) noexcept;
    };

    namespace detail
    {
        inline __m256 raw(const f32x8 &a) noexcept
        {
            return a.v;
        }
        inline __m256i raw(const i32x8 &a) noexcept
        {
            return a.v;
        }
        inline __m256i raw(const u32x8 &a) noexcept
        {
            return a.v;
        }
        inline __m256i raw(const m32x8 &a) noexcept
        {
            return a.v;
        }
        inline f32x8 f(__m256 r) noexcept
        {
            f32x8 a;
            a.v = r;
            return a;
        }
        inline i32x8 i(__m256i r) noexcept
        {
            i32x8 a;
            a.v = r;
            return a;
        }
        inline u32x8 u(__m256i r) noexcept
        {
            u32x8 a;
            a.v = r;
            return a;
        }
        inline m32x8 m(__m256i r) noexcept
        {
            m32x8 a;
            a.v = r;
            return a;
        }
    } // namespace detail
#endif
    // NOLINTEND(google-explicit-constructor, hicpp-explicit-conversions)

    inline f32x8::f32x8(float s) noexcept : f32x8(detail::f(_mm256_set1_ps(s))) {}
    template <std::integral T>
    inline i32x8::i32x8(T s) noexcept : i32x8(detail::i(_mm256_set1_epi32(static_cast<int32_t>(s))))
    {
    }
    template <std::integral T>
    inline u32x8::u32x8(T s) noexcept : u32x8(detail::u(_mm256_set1_epi32(static_cast<int32_t>(s))))
    {
    }

    namespace detail
    {
        inline __m256i ones() noexcept
        {
            return _mm256_set1_epi32(-1);
        }
        // Unsigned comparisons as signed ones on inputs with the top bit flipped.
        inline __m256i flip(__m256i a) noexcept
        {
            return _mm256_xor_si256(a, _mm256_set1_epi32(std::numeric_limits<int32_t>::min()));
        }
        inline __m128i count(int n) noexcept
        {
            return _mm_cvtsi32_si128(n);
        }
    } // namespace detail

    // Masks.

    inline m32x8 operator&(const m32x8 &a, const m32x8 &b) noexcept
    {
        return detail::m(_mm256_and_si256(detail::raw(a), detail::raw(b)));
    }
    inline m32x8 operator|(const m32x8 &a, const m32x8 &b) noexcept
    {
        return detail::m(_mm256_or_si256(detail::raw(a), detail::raw(b)));
    }
    inline m32x8 operator^(const m32x8 &a, const m32x8 &b) noexcept
    {
        return detail::m(_mm256_xor_si256(detail::raw(a), detail::raw(b)));
    }
    inline m32x8 operator~(const m32x8 &a) noexcept
    {
        return detail::m(_mm256_xor_si256(detail::raw(a), detail::ones()));
    }
    inline uint32_t bitmask(const m32x8 &a) noexcept
    {
        return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(detail::raw(a))));
    }
    inline bool any(const m32x8 &a) noexcept
    {
        return bitmask(a) != 0;
    }
    inline bool all(const m32x8 &a) noexcept
    {
        return bitmask(a) == 0xffu;
    }

    // Bit casts and conversions.

    inline f32x8 as_f32(const i32x8 &a) noexcept
    {
        return detail::f(_mm256_castsi256_ps(detail::raw(a)));
    }
    inline f32x8 as_f32(const u32x8 &a) noexcept
    {
        return detail::f(_mm256_castsi256_ps(detail::raw(a)));
    }
    inline i32x8 as_i32(const f32x8 &a) noexcept
    {
        return detail::i(_mm256_castps_si256(detail::raw(a)));
    }
    inline i32x8 as_i32(const u32x8 &a) noexcept
    {
        return detail::i(detail::raw(a));
    }
    inline u32x8 as_u32(const f32x8 &a) noexcept
    {
        return detail::u(_mm256_castps_si256(detail::raw(a)));
    }
    inline u32x8 as_u32(const i32x8 &a) noexcept
    {
        return detail::u(detail::raw(a));
    }
    inline f32x8 to_f32(const i32x8 &a) noexcept
    {
        return detail::f(_mm256_cvtepi32_ps(detail::raw(a)));
    }
    inline i32x8 trunc_to_i32(const f32x8 &a) noexcept
    {
        return detail::i(_mm256_cvttps_epi32(detail::raw(a)));
    }
    inline i32x8 round_to_i32(const f32x8 &a) noexcept
    {
        return detail::i(_mm256_cvtps_epi32(detail::raw(a)));
    }

    // Floats.

    inline f32x8 operator+(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f(_mm256_add_ps(detail::raw(a), detail::raw(b)));
    }
    inline f32x8 operator-(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f(_mm256_sub_ps(detail::raw(a), detail::raw(b)));
    }
    inline f32x8 operator*(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f(_mm256_mul_ps(detail::raw(a), detail::raw(b)));
    }
    inline f32x8 operator/(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f(_mm256_div_ps(detail::raw(a), detail::raw(b)));
    }
    inline f32x8 operator-(const f32x8 &a) noexcept
    {
        return detail::f(_mm256_xor_ps(detail::raw(a), _mm256_set1_ps(-0.0f)));
    }

    inline m32x8 operator==(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::m(_mm256_castps_si256(_mm256_cmp_ps(detail::raw(a), detail::raw(b), _CMP_EQ_OQ)));
    }
    inline m32x8 operator!=(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::m(_mm256_castps_si256(_mm256_cmp_ps(detail::raw(a), detail::raw(b), _CMP_NEQ_UQ)));
    }
    inline m32x8 operator<(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::m(_mm256_castps_si256(_mm256_cmp_ps(detail::raw(a), detail::raw(b), _CMP_LT_OQ)));
    }
    inline m32x8 operator<=(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::m(_mm256_castps_si256(_mm256_cmp_ps(detail::raw(a), detail::raw(b), _CMP_LE_OQ)));
    }
    inline m32x8 operator>(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::m(_mm256_castps_si256(_mm256_cmp_ps(detail::raw(a), detail::raw(b), _CMP_GT_OQ)));
    }
    inline m32x8 operator>=(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::m(_mm256_castps_si256(_mm256_cmp_ps(detail::raw(a), detail::raw(b), _CMP_GE_OQ)));
    }

    inline f32x8 select(const m32x8 &m, const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f(_mm256_blendv_ps(detail::raw(b), detail::raw(a), _mm256_castsi256_ps(detail::raw(m))));
    }
    inline f32x8 min(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f(_mm256_min_ps(detail::raw(a), detail::raw(b)));
    }
    inline f32x8 max(const f32x8 &a, const f32x8 &b) noexcept
    {
        return detail::f(_mm256_max_ps(detail::raw(a), detail::raw(b)));
    }
    inline f32x8 abs(const f32x8 &a) noexcept
    {
        return detail::f(_mm256_and_ps(detail::raw(a), _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff))));
    }
    inline f32x8 floor(const f32x8 &a) noexcept
    {
        return detail::f(_mm256_round_ps(detail::raw(a), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
    }
    inline f32x8 sqrt(const f32x8 &a) noexcept
    {
        return detail::f(_mm256_sqrt_ps(detail::raw(a)));
    }

    // Signed integers.

    inline i32x8 operator+(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i(_mm256_add_epi32(detail::raw(a), detail::raw(b)));
    }
    inline i32x8 operator-(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i(_mm256_sub_epi32(detail::raw(a), detail::raw(b)));
    }
    inline i32x8 operator*(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i(_mm256_mullo_epi32(detail::raw(a), detail::raw(b)));
    }
    inline i32x8 operator-(const i32x8 &a) noexcept
    {
        return detail::i(_mm256_sub_epi32(_mm256_setzero_si256(), detail::raw(a)));
    }
    inline i32x8 operator&(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i(_mm256_and_si256(detail::raw(a), detail::raw(b)));
    }
    inline i32x8 operator|(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i(_mm256_or_si256(detail::raw(a), detail::raw(b)));
    }
    inline i32x8 operator^(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i(_mm256_xor_si256(detail::raw(a), detail::raw(b)));
    }
    inline i32x8 operator~(const i32x8 &a) noexcept
    {
        return detail::i(_mm256_xor_si256(detail::raw(a), detail::ones()));
    }
    inline i32x8 operator<<(const i32x8 &a, int n) noexcept
    {
        return detail::i(_mm256_sll_epi32(detail::raw(a), detail::count(n)));
    }
    inline i32x8 operator>>(const i32x8 &a, int n) noexcept
    {
        return detail::i(_mm256_sra_epi32(detail::raw(a), detail::count(n)));
    }

    inline m32x8 operator==(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::m(_mm256_cmpeq_epi32(detail::raw(a), detail::raw(b)));
    }
    inline m32x8 operator!=(const i32x8 &a, const i32x8 &b) noexcept
    {
        return ~(a == b);
    }
    inline m32x8 operator>(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::m(_mm256_cmpgt_epi32(detail::raw(a), detail::raw(b)));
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
        return detail::i(_mm256_blendv_epi8(detail::raw(b), detail::raw(a), detail::raw(m)));
    }
    inline i32x8 min(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i(_mm256_min_epi32(detail::raw(a), detail::raw(b)));
    }
    inline i32x8 max(const i32x8 &a, const i32x8 &b) noexcept
    {
        return detail::i(_mm256_max_epi32(detail::raw(a), detail::raw(b)));
    }
    inline i32x8 abs(const i32x8 &a) noexcept
    {
        return detail::i(_mm256_abs_epi32(detail::raw(a)));
    }

    // Unsigned integers.

    inline u32x8 operator+(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::u(_mm256_add_epi32(detail::raw(a), detail::raw(b)));
    }
    inline u32x8 operator-(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::u(_mm256_sub_epi32(detail::raw(a), detail::raw(b)));
    }
    inline u32x8 operator*(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::u(_mm256_mullo_epi32(detail::raw(a), detail::raw(b)));
    }
    inline u32x8 operator&(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::u(_mm256_and_si256(detail::raw(a), detail::raw(b)));
    }
    inline u32x8 operator|(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::u(_mm256_or_si256(detail::raw(a), detail::raw(b)));
    }
    inline u32x8 operator^(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::u(_mm256_xor_si256(detail::raw(a), detail::raw(b)));
    }
    inline u32x8 operator~(const u32x8 &a) noexcept
    {
        return detail::u(_mm256_xor_si256(detail::raw(a), detail::ones()));
    }
    inline u32x8 operator<<(const u32x8 &a, int n) noexcept
    {
        return detail::u(_mm256_sll_epi32(detail::raw(a), detail::count(n)));
    }
    inline u32x8 operator>>(const u32x8 &a, int n) noexcept
    {
        return detail::u(_mm256_srl_epi32(detail::raw(a), detail::count(n)));
    }

    inline m32x8 operator==(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::m(_mm256_cmpeq_epi32(detail::raw(a), detail::raw(b)));
    }
    inline m32x8 operator!=(const u32x8 &a, const u32x8 &b) noexcept
    {
        return ~(a == b);
    }
    inline m32x8 operator>(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::m(_mm256_cmpgt_epi32(detail::flip(detail::raw(a)), detail::flip(detail::raw(b))));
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
        return detail::u(_mm256_blendv_epi8(detail::raw(b), detail::raw(a), detail::raw(m)));
    }
    inline u32x8 min(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::u(_mm256_min_epu32(detail::raw(a), detail::raw(b)));
    }
    inline u32x8 max(const u32x8 &a, const u32x8 &b) noexcept
    {
        return detail::u(_mm256_max_epu32(detail::raw(a), detail::raw(b)));
    }

    // Memory.

    inline f32x8 load(const float *p) noexcept
    {
        return detail::f(_mm256_load_ps(p));
    }
    inline i32x8 load(const int32_t *p) noexcept
    {
        return detail::i(_mm256_load_si256(reinterpret_cast<const __m256i *>(p)));
    }
    inline u32x8 load(const uint32_t *p) noexcept
    {
        return detail::u(_mm256_load_si256(reinterpret_cast<const __m256i *>(p)));
    }
    inline f32x8 loadu(const float *p) noexcept
    {
        return detail::f(_mm256_loadu_ps(p));
    }
    inline i32x8 loadu(const int32_t *p) noexcept
    {
        return detail::i(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
    }
    inline u32x8 loadu(const uint32_t *p) noexcept
    {
        return detail::u(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
    }
    inline void store(float *p, const f32x8 &a) noexcept
    {
        _mm256_store_ps(p, detail::raw(a));
    }
    inline void store(int32_t *p, const i32x8 &a) noexcept
    {
        _mm256_store_si256(reinterpret_cast<__m256i *>(p), detail::raw(a));
    }
    inline void store(uint32_t *p, const u32x8 &a) noexcept
    {
        _mm256_store_si256(reinterpret_cast<__m256i *>(p), detail::raw(a));
    }
    inline void storeu(float *p, const f32x8 &a) noexcept
    {
        _mm256_storeu_ps(p, detail::raw(a));
    }
    inline void storeu(int32_t *p, const i32x8 &a) noexcept
    {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), detail::raw(a));
    }
    inline void storeu(uint32_t *p, const u32x8 &a) noexcept
    {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), detail::raw(a));
    }
    inline void store_masked(float *p, const m32x8 &m, const f32x8 &a) noexcept
    {
        _mm256_maskstore_ps(p, detail::raw(m), detail::raw(a));
    }
    inline void store_masked(int32_t *p, const m32x8 &m, const i32x8 &a) noexcept
    {
        _mm256_maskstore_epi32(p, detail::raw(m), detail::raw(a));
    }
    inline f32x8 gather(const float *base, const i32x8 &index) noexcept
    {
        return detail::f(_mm256_i32gather_ps(base, detail::raw(index), 4));
    }
    inline i32x8 gather(const int32_t *base, const i32x8 &index) noexcept
    {
        return detail::i(_mm256_i32gather_epi32(base, detail::raw(index), 4));
    }

    template <class V> struct Triple
    {
        V first, second, third;
    };

    // Each result's elements lie in distinct lanes of the three loads, so two blends gather them
    // into one vector and a permute orders them.
    inline Triple<f32x8> load_deinterleaved3(const float *p) noexcept
    {
        const __m256 a = _mm256_loadu_ps(p);
        const __m256 b = _mm256_loadu_ps(p + 8);
        const __m256 c = _mm256_loadu_ps(p + 16);
        const __m256 first = _mm256_blend_ps(_mm256_blend_ps(a, b, 0x92), c, 0x24);
        const __m256 second = _mm256_blend_ps(_mm256_blend_ps(a, b, 0x24), c, 0x49);
        const __m256 third = _mm256_blend_ps(_mm256_blend_ps(a, b, 0x49), c, 0x92);
        return { detail::f(_mm256_permutevar8x32_ps(first, _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5))),
                 detail::f(_mm256_permutevar8x32_ps(second, _mm256_setr_epi32(1, 4, 7, 2, 5, 0, 3, 6))),
                 detail::f(_mm256_permutevar8x32_ps(third, _mm256_setr_epi32(2, 5, 0, 3, 6, 1, 4, 7))) };
    }

    template <class V> struct Pair
    {
        V first, second;
    };

    // Lanes 0, 1, 4 and 5 go to the first 64-bit gather, so each 128-bit half of the two results
    // holds four consecutive lanes and an in-lane shuffle separates the elements.
    inline Pair<i32x8> gather_pair(const int32_t *base, const i32x8 &index) noexcept
    {
        const __m256i order = _mm256_permute4x64_epi64(detail::raw(index), 0xd8);
        const auto *pairs = reinterpret_cast<const long long *>(base);
        const __m256 low = _mm256_castsi256_ps(_mm256_i32gather_epi64(pairs, _mm256_castsi256_si128(order), 4));
        const __m256 high = _mm256_castsi256_ps(_mm256_i32gather_epi64(pairs, _mm256_extracti128_si256(order, 1), 4));
        return { detail::i(_mm256_castps_si256(_mm256_shuffle_ps(low, high, 0x88))),
                 detail::i(_mm256_castps_si256(_mm256_shuffle_ps(low, high, 0xdd))) };
    }
    inline Pair<f32x8> gather_pair(const float *base, const i32x8 &index) noexcept
    {
        const __m256i order = _mm256_permute4x64_epi64(detail::raw(index), 0xd8);
        const auto *pairs = reinterpret_cast<const double *>(base);
        const __m256 low = _mm256_castpd_ps(_mm256_i32gather_pd(pairs, _mm256_castsi256_si128(order), 4));
        const __m256 high = _mm256_castpd_ps(_mm256_i32gather_pd(pairs, _mm256_extracti128_si256(order, 1), 4));
        return { detail::f(_mm256_shuffle_ps(low, high, 0x88)), detail::f(_mm256_shuffle_ps(low, high, 0xdd)) };
    }
} // namespace simd
