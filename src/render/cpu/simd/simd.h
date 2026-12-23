#if defined(RT_SIMD_SIMD_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SIMD_SIMD_H
#undef RT_SIMD_SIMD_H
#else
#define RT_SIMD_SIMD_H
#endif

// SIMD types of LANES lanes for the CPU backend: f32v, i32v, u32v and the mask m32v, in namespace
// simd inside the including level's namespace. Include it inside the per-ISA region (begin.h), which
// includes the headers it needs.
//
// Every implementation gives the same bits for the same inputs. What they share:
// - A default-constructed vector or mask is unset.
// - Bit i of bitmask(m) is lane i of the mask, and lane i of lane_indices() is i.
// - min(a, b) is `a < b ? a : b` and max(a, b) is `a > b ? a : b` per lane, so a NaN in `a` gives
//   `b`, as SSE's minps and maxps do. The bits of a NaN result are unspecified.
// - Integer arithmetic wraps. Shift counts are in [0, 31].
// - Float to int conversion takes values inside the int32 range only. CPUs disagree on the rest.
// - Loads and stores without a `u` need LANE_ALIGN. A masked store writes only the lanes the mask
//   selects and touches no other memory. Gathers read only the indexed elements, and paired
//   gathers those and the elements after them. No index is negative.
// - dot16(a, b) is per lane the sum of the products of the two signed 16-bit halves of a and b.
// - f64v holds LANES doubles, for sums that must not round to f32's precision. Its max is f32v's.
// - A function argument `at` or `to` gives the address of each lane's row:
//   load_rows4(at, out) puts at(i)[c] in lane i of out[c], for floats.
//   load_rows3(at, out) does so for three floats and reads no fourth.
//   sum_triples(at, weights, count, out) filters rows of two float triples: component c of lane i is
//   the sum of at(n, i)[c] * weights[n].left[i] over the `count` rows n, plus the sum of
//   at(n, i)[c + 3] * weights[n].right[i]. It reads up to at(n, i)[7].
//   load_pairs(at) puts at(i)[0] in `first` and at(i)[1] in `second`, for floats or int32_t.
//   store_rows8(to, column) writes lane i of the 8 columns to the 32 bytes from to(i) on, a void *.
//   Where two rows overlap, the order of their writes is unspecified.
// - store_interleaved2(p, a, b) writes a's lane i to p[2 i] and b's to p[2 i + 1], and
//   load_interleaved2(p) reads them back as `first` and `second`. p needs no alignment.
// - store_compressed(p, a, m) writes the lanes m selects from p on, in order. It may write up to
//   LANES elements whatever m is.
// - load_expanded(p, m) reads the elements from p on into the lanes m selects, in order, and gives 0
//   in the others. It may read up to LANES elements whatever m is.
// - lanes_of(bits) is the mask whose bitmask is `bits`, below 2^LANES.
// - Lane i of gather_pair(base, index) is base[index[i]] in `first` and base[index[i] + 1] in `second`.
//   Lane i of load_deinterleaved3(p) is p[3 i], p[3 i + 1] and p[3 i + 2]; p needs no alignment.

#define SIMD_INLINE inline __attribute__((always_inline))
// Follows the parameters of every lambda that touches vectors. A lambda does not inherit the level
// everywhere (Highway asks for its attribute), and a call would move its vectors through memory.
#ifndef __cppcheck__
#define SIMD_LAMBDA HWY_ATTR __attribute__((always_inline))
#else
#define SIMD_LAMBDA
#endif

namespace simd
{
    // An int, so that arithmetic with it keeps the other operand's signedness, as a literal does.
    inline constexpr int LANES = 8;
    // The alignment of LANES values in memory that `load` and `store` need, in bytes.
    inline constexpr size_t LANE_ALIGN = sizeof(float) * LANES;

    template <class V> struct Pair
    {
        V first, second;
    };
    template <class V> struct Triple
    {
        V first, second, third;
    };
    // sum_triples' weights of one row per lane.
    struct TripleWeights
    {
        alignas(LANE_ALIGN) float left[LANES];
        alignas(LANE_ALIGN) float right[LANES];
    };
} // namespace simd

// Plain arrays replace Highway's targets without vectors, and those whose vectors do not fit these
// types: vectors without a size cannot be members, and the front end computes in double. The rule asks
// for the property, not the CPU, so it holds for targets Highway adds later. cppcheck reads the arrays.
#if defined(__cppcheck__) || HWY_TARGET == HWY_SCALAR || HWY_TARGET == HWY_EMU128 || HWY_HAVE_SCALABLE ||              \
    !HWY_HAVE_FLOAT64
#undef SIMD_PLAIN
#define SIMD_PLAIN true
#include "src/render/cpu/simd/plain.h" // IWYU pragma: export
#else
#undef SIMD_PLAIN
#define SIMD_PLAIN false
#include "src/render/cpu/simd/hwy.h"   // IWYU pragma: export
#include "src/render/cpu/simd/shape.h" // IWYU pragma: export
#endif

namespace simd
{
    SIMD_INLINE m32v lanes_of(uint32_t bits) noexcept
    {
        alignas(LANE_ALIGN) constexpr int32_t lane_bit[] = { 1, 2, 4, 8, 16, 32, 64, 128 };
        static_assert(std::size(lane_bit) == LANES);
        return (i32v(static_cast<int32_t>(bits)) & load(lane_bit)) != 0;
    }

    // A lane as the 16-bit pair {first, second} in memory order. Both lie in [0, 65535].
    SIMD_INLINE i32v pack16(const i32v &first, const i32v &second) noexcept
    {
        if constexpr (std::endian::native == std::endian::little)
        {
            return first | (second << 16);
        }
        else
        {
            return second | (first << 16);
        }
    }
    // pack16's values back, for any lane.
    SIMD_INLINE Pair<i32v> unpack16(const i32v &pair) noexcept
    {
        const i32v low = pair & 0xffff;
        const i32v high = as_i32(as_u32(pair) >> 16);
        if constexpr (std::endian::native == std::endian::little)
        {
            return { low, high };
        }
        else
        {
            return { high, low };
        }
    }
} // namespace simd

#endif
