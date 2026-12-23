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
// - Masks hold all ones or all zeros per lane.
// - min(a, b) is `a < b ? a : b` and max(a, b) is `a > b ? a : b` per lane, so a NaN in `a` gives
//   `b`, as SSE's minps and maxps do. The bits of a NaN result are unspecified.
// - Integer arithmetic wraps. Shift counts are in [0, 31].
// - Float to int conversion takes values inside the int32 range only. CPUs disagree on the rest.
// - Loads and stores without a `u` need LANE_ALIGN. A masked store writes only the lanes the mask
//   selects and touches no other memory. Gathers read only the indexed elements, and paired
//   gathers those and the elements after them. No index is negative.

#define SIMD_INLINE inline __attribute__((always_inline))

namespace simd
{
    // An int, so that arithmetic with it keeps the other operand's signedness, as a literal does.
    inline constexpr int LANES = 8;
    // The alignment of LANES values in memory that `load` and `store` need, in bytes.
    inline constexpr size_t LANE_ALIGN = sizeof(float) * LANES;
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
#include "src/render/cpu/simd/simd_vec.h" // IWYU pragma: export
#endif

#endif
