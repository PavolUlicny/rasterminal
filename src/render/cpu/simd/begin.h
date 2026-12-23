// Opens a per-ISA region. A per-ISA source, compiled once per level by rasterminal_cpu_isa() in
// CMakeLists.txt, includes every standard and project header it needs, then this file, then opens
// `namespace render::cpu::RASTERMINAL_ISA` and includes the region headers inside it, and ends with
// end.h.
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
// use, and the per-ISA source includes them above this file. tools/check_layers.py checks both.
//
// No include guard: a per-ISA source includes it once.

// The guard tests the level macros, not RASTERMINAL_ISA: cppcheck would also analyze a
// configuration with RASTERMINAL_ISA defined empty, which leaves the level namespace unnamed.
// cppcheck defines neither and reads the namespace as one named RASTERMINAL_ISA.
#if !defined(__CPPCHECK__) && !defined(RASTERMINAL_ISA_BASELINE) && !defined(RASTERMINAL_ISA_AVX2) &&                  \
    !defined(RASTERMINAL_ISA_NEON) && !defined(RASTERMINAL_ISA_NATIVE)
#error "per-ISA sources are compiled through rasterminal_cpu_isa() in CMakeLists.txt"
#endif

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

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
// IWYU pragma: end_exports

// The implementation simd.h selects. AVX2 here means AVX2 and FMA, which the SIMD code uses; the
// avx2 level also enables F16C. A native build on an AVX2 machine takes them from the compiler's
// target; the avx2 level raises them below.
#if defined(RASTERMINAL_ISA_AVX2) || (defined(__AVX2__) && defined(__FMA__))
#define RASTERMINAL_SIMD_AVX2
#elif defined(__SSE2__)
#define RASTERMINAL_SIMD_SSE2
#elif defined(__aarch64__)
#define RASTERMINAL_SIMD_NEON
#endif

#ifdef RASTERMINAL_ISA_AVX2
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif
#endif
