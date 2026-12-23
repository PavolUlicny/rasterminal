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
} // namespace simd

// Plain arrays replace Highway's targets without vectors, and those whose vectors do not fit these
// types: vectors without a size cannot be members, and the front end computes in double. The rule asks
// for the property, not the CPU, so it holds for targets Highway adds later. cppcheck reads the arrays.
#if defined(__cppcheck__) || HWY_TARGET == HWY_SCALAR || HWY_TARGET == HWY_EMU128 || HWY_HAVE_SCALABLE ||              \
    !HWY_HAVE_FLOAT64
namespace simd
{
    inline constexpr bool PLAIN = true;
}
#include "src/render/cpu/simd/plain.h" // IWYU pragma: export
#else
namespace simd
{
    inline constexpr bool PLAIN = false;
}
#include "src/render/cpu/simd/hwy.h" // IWYU pragma: export
#endif

#endif
