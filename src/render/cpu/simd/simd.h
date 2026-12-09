#pragma once

// 8-wide SIMD types for the CPU backend (PLAN 5.10): f32x8, i32x8, u32x8 and the mask m32x8, in
// namespace simd inside the including level's namespace. Include it inside the per-ISA region
// (src/render/cpu/isa_begin.h), which includes the headers it needs.
//
// Every implementation gives the same results for the same inputs, except where an operation
// says otherwise. Semantics shared by all:
// - Masks hold all ones or all zeros per lane; reductions read the sign bit.
// - min(a, b) is `a < b ? a : b` and max(a, b) is `a > b ? a : b` per lane, so a NaN in `a` gives
//   `b`, as SSE's minps and maxps do.
// - Integer arithmetic wraps. Shift counts are in [0, 31].
// - Float to int conversion of NaN or a value outside the int32 range gives INT32_MIN on x86;
//   NEON saturates and gives 0 for NaN.
// - Loads and stores without a `u` need 32-byte alignment. A masked store writes only the lanes
//   the mask selects and touches no other memory. Gathers read only the indexed elements, and
//   paired gathers those and the elements after them.
//
// GCC and Clang use vector extensions, with intrinsics only for what the extensions cannot
// express. MSVC has no vector extensions and uses intrinsics throughout.

#if defined(_MSC_VER) && !defined(__clang__)
#ifdef RASTERMINAL_SIMD_AVX2
#include "src/render/cpu/simd/simd_msvc_avx2.h" // IWYU pragma: export
#elif defined(RASTERMINAL_SIMD_SSE2)
#include "src/render/cpu/simd/simd_msvc_sse2.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd_msvc_pair.h" // IWYU pragma: export
#elif defined(RASTERMINAL_SIMD_NEON)
#include "src/render/cpu/simd/simd_msvc_neon.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd_msvc_pair.h" // IWYU pragma: export
#else
#error "MSVC builds need SSE2, AVX2 or NEON"
#endif
#else
#include "src/render/cpu/simd/simd_vec.h" // IWYU pragma: export
#endif
