// Opens a per-ISA region. Highway (vendor/highway) compiles a per-ISA source once per level: its
// foreach_target.h includes the source again for every level but the one the compiler's flags
// allow everywhere, whose copy is the source itself. Each source is laid out as
//
//   the standard and project headers it needs
//   #undef HWY_TARGET_INCLUDE
//   #define HWY_TARGET_INCLUDE "<path of the source itself>"
//   #include "hwy/foreach_target.h"
//   #include "src/render/cpu/simd/begin.h"
//   namespace render::cpu::HWY_NAMESPACE { region headers, code }
//   #include "src/render/cpu/simd/end.h"
//
// Everything defined between this file and end.h is compiled for the level's ISA, header
// functions and template instantiations included. A header included in the region would put
// raised copies of its inline functions into the object, and the linker may keep such a copy for
// baseline callers too. tools/check_isa_objects.py checks every Release build for that, and for
// static initializers, which would run raised code before dispatch: per-ISA code has no
// namespace-scope objects of SIMD type.
//
// Region headers (each folder of src/render/cpu/ but data/, scene/, front/ and frame/) are included
// inside the level's namespace and include each other there. They must not include any other header,
// which would land inside that namespace: a `Needs:` line in their opening comment names those they
// use, and the per-ISA source includes them above foreach_target.h. Their guards test
// HWY_TARGET_TOGGLE, which changes with every level, because #pragma once would leave the second
// level without them. tools/check_layers.py checks all of it.
//
// No include guard: a per-ISA source includes it once per level.

// What src/render/cpu/simd/ and src/render/cpu/math/ use, included at baseline.
// IWYU pragma: begin_exports
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>

// cppcheck cannot read Highway's headers in reasonable time. Without them it sees one level, whose
// namespace is named HWY_NAMESPACE.
#ifdef __cppcheck__
#define HWY_BEFORE_NAMESPACE() static_assert(true)
#define HWY_AFTER_NAMESPACE() static_assert(true)
#else
#include "hwy/highway.h"
#if HWY_MAJOR != 1 || HWY_MINOR != 4 || HWY_PATCH != 0
#error "This is not the Highway of vendor/highway: a system copy comes first on the include path"
#endif
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
// IWYU pragma: end_exports

// The implementation simd_vec.h compiles.
#undef RASTERMINAL_SIMD_AVX2
#undef RASTERMINAL_SIMD_SSE2
#undef RASTERMINAL_SIMD_NEON
#if HWY_TARGET == HWY_AVX2
#define RASTERMINAL_SIMD_AVX2
#elif HWY_ARCH_X86
#define RASTERMINAL_SIMD_SSE2
#elif HWY_ARCH_ARM_A64
#define RASTERMINAL_SIMD_NEON
#endif

HWY_BEFORE_NAMESPACE();
