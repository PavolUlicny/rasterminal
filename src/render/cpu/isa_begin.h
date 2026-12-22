// Opens a per-ISA region. A per-ISA source, compiled once per level by rasterminal_cpu_isa() in
// CMakeLists.txt, includes every standard and project header it needs, then this file, then opens
// `namespace render::cpu::RASTERMINAL_ISA` and includes the SIMD types and the shared math inside
// it, and ends with isa_end.h.
//
// Everything defined between this file and isa_end.h is compiled for the level's ISA, header
// functions and template instantiations included. A header included in the region would put
// raised copies of its inline functions into the object, and the linker may keep such a copy for
// baseline callers too. tools/check_isa_objects.py checks every Release build for that, and for
// static initializers, which would run raised code before dispatch: per-ISA code has no
// namespace-scope objects of SIMD type.
//
// No include guard: a per-ISA source includes it once.

// The guard tests the level macros, not RASTERMINAL_ISA: cppcheck would also analyze a
// configuration with RASTERMINAL_ISA defined empty, which leaves the level namespace unnamed.
// cppcheck defines neither and reads the namespace as one named RASTERMINAL_ISA.
#if !defined(__CPPCHECK__) && !defined(RASTERMINAL_ISA_BASELINE) && !defined(RASTERMINAL_ISA_AVX2) &&                  \
    !defined(RASTERMINAL_ISA_NEON) && !defined(RASTERMINAL_ISA_NATIVE)
#error "per-ISA sources are compiled through rasterminal_cpu_isa() in CMakeLists.txt"
#endif

// What src/render/cpu/simd/ and src/render/cpu/shared_math.h use, included at baseline.
// IWYU pragma: begin_exports
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
// IWYU pragma: end_exports

// The implementation simd.h selects. AVX2 here means AVX2 and FMA, which the SIMD code uses; the
// avx2 level also enables F16C. A native build on an AVX2 machine takes them from the compiler's
// target; the avx2 level raises them below. MSVC defines no macro for FMA: its /arch:AVX2 includes it.
#if defined(RASTERMINAL_ISA_AVX2) ||                                                                                   \
    (defined(__AVX2__) && (defined(__FMA__) || (defined(_MSC_VER) && !defined(__clang__))))
#define RASTERMINAL_SIMD_AVX2
#elif defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define RASTERMINAL_SIMD_SSE2
#elif defined(__aarch64__) || defined(_M_ARM64)
#define RASTERMINAL_SIMD_NEON
#endif

// MSVC has no target pragma and compiles AVX intrinsics at any /arch, so its avx2 level uses them
// without raising anything.
#ifdef RASTERMINAL_ISA_AVX2
#ifdef __clang__
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif
#endif
