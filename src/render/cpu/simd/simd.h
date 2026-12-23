#pragma once

// SIMD types of LANES lanes for the CPU backend: f32v, i32v, u32v and the mask m32v, in namespace
// simd inside the including level's namespace. Include it inside the per-ISA region (begin.h), which
// includes the headers it needs.
//
// Every implementation gives the same results for the same inputs, except where an operation
// says otherwise. Semantics shared by all:
// - Masks hold all ones or all zeros per lane; reductions read the sign bit.
// - min(a, b) is `a < b ? a : b` and max(a, b) is `a > b ? a : b` per lane, so a NaN in `a` gives
//   `b`, as SSE's minps and maxps do.
// - Integer arithmetic wraps. Shift counts are in [0, 31].
// - Float to int conversion of NaN or a value outside the int32 range gives INT32_MIN on x86;
//   NEON saturates and gives 0 for NaN.
// - Loads and stores without a `u` need LANE_ALIGN. A masked store writes only the lanes
//   the mask selects and touches no other memory. Gathers read only the indexed elements, and
//   paired gathers those and the elements after them.
//
// It uses vector extensions, with intrinsics only for what the extensions cannot express.

namespace simd
{
    // An int, so that arithmetic with it keeps the other operand's signedness, as a literal does.
    inline constexpr int LANES = 8;
    // The alignment of LANES values in memory that `load` and `store` need, in bytes.
    inline constexpr size_t LANE_ALIGN = sizeof(float) * LANES;
} // namespace simd

#include "src/render/cpu/simd/simd_vec.h" // IWYU pragma: export
