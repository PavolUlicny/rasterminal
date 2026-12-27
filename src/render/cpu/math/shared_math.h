#if defined(RT_MATH_SHARED_MATH_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_MATH_SHARED_MATH_H
#undef RT_MATH_SHARED_MATH_H
#else
#define RT_MATH_SHARED_MATH_H
#endif

// The shared shading math on the CPU: the aliases the shared files are written in, the standard
// functions of the subset, and the shared files themselves, compiled twice: over float in `scalar`
// and over the SIMD types in `wide`.
//
// Both namespaces compile the same text (shared_math_body.h and the shared files) on lane
// primitives with the same semantics, and per-ISA objects compile without fast math or
// contraction (cmake/cpu_levels.cmake), so a lane of a wide evaluation and the scalar evaluation of the
// same input have identical bits, at every level.

#include "src/render/cpu/simd/simd.h" // IWYU pragma: export

namespace scalar
{
    using real = float;
    using mask = bool;
    using ivec = int32_t;
    using uvec = uint32_t;
    using sint = int;
    using sreal = float;

    // The lane primitives, as simd.h defines them for the SIMD types.
    inline real select(mask m, real a, real b) noexcept
    {
        return m ? a : b;
    }
    inline ivec select(mask m, ivec a, ivec b) noexcept
    {
        return m ? a : b;
    }
    inline uvec select(mask m, uvec a, uvec b) noexcept
    {
        return m ? a : b;
    }
    inline real min(real a, real b) noexcept
    {
        return a < b ? a : b;
    }
    inline real max(real a, real b) noexcept
    {
        return a > b ? a : b;
    }
    inline real abs(real a) noexcept
    {
        return std::bit_cast<real>(std::bit_cast<uint32_t>(a) & 0x7fffffffu);
    }
    inline real sqrt(real a) noexcept
    {
        return std::sqrt(a);
    }
    inline ivec as_ivec(real a) noexcept
    {
        return std::bit_cast<ivec>(a);
    }
    inline real as_real(ivec a) noexcept
    {
        return std::bit_cast<real>(a);
    }
    // The bit casts of the subset, named as Slang names them.
    inline uvec asuint(real a) noexcept
    {
        return std::bit_cast<uvec>(a);
    }
    inline real asfloat(uvec a) noexcept
    {
        return std::bit_cast<real>(a);
    }
    inline real to_real(ivec a) noexcept
    {
        return static_cast<real>(a);
    }
    // For values within the int32 range only.
    inline ivec trunc_to_ivec(real a) noexcept
    {
        return static_cast<ivec>(a);
    }
    // Only magnitudes below 2^23 need rounding, and ORing in the input's sign keeps -0, as every
    // simd::floor does.
    inline real floor(real a) noexcept
    {
        if (!(abs(a) < 8388608.0f))
        {
            return a;
        }
        const real t = static_cast<real>(static_cast<ivec>(a));
        const real r = t > a ? t - 1.0f : t;
        return std::bit_cast<real>(std::bit_cast<uint32_t>(r) | (std::bit_cast<uint32_t>(a) & 0x80000000u));
    }

#include "src/render/cpu/math/shared_math_body.h" // IWYU pragma: export

#include "src/render/shaders/shared/srgb.slang"         // IWYU pragma: export
#include "src/render/shaders/shared/tonemap.slang"      // IWYU pragma: export
#include "src/render/shaders/shared/background.slang"   // IWYU pragma: export
#include "src/render/shaders/shared/brdf.slang"         // IWYU pragma: export
#include "src/render/shaders/shared/ibl.slang"          // IWYU pragma: export
#include "src/render/shaders/shared/sh.slang"           // IWYU pragma: export
#include "src/render/shaders/shared/diffuse.slang"      // IWYU pragma: export
#include "src/render/shaders/shared/lights.slang"       // IWYU pragma: export
#include "src/render/shaders/shared/material.slang"     // IWYU pragma: export
#include "src/render/shaders/shared/lightmap.slang"     // IWYU pragma: export
#include "src/render/shaders/shared/shadow.slang"       // IWYU pragma: export
#include "src/render/shaders/shared/ao.slang"           // IWYU pragma: export
#include "src/render/shaders/shared/fxaa.slang"         // IWYU pragma: export
#include "src/render/shaders/shared/styles.slang"       // IWYU pragma: export
#include "src/render/shaders/shared/transmission.slang" // IWYU pragma: export
#include "src/render/shaders/shared/clearcoat.slang"    // IWYU pragma: export
#include "src/render/shaders/shared/sheen.slang"        // IWYU pragma: export
#include "src/render/shaders/shared/angles.slang"       // IWYU pragma: export
#include "src/render/shaders/shared/iridescence.slang"  // IWYU pragma: export
#include "src/render/shaders/shared/anisotropy.slang"   // IWYU pragma: export
#include "src/render/shaders/shared/backdrop.slang"     // IWYU pragma: export
#include "src/render/shaders/shared/equirect.slang"     // IWYU pragma: export
} // namespace scalar

namespace wide
{
    using real = simd::f32v;
    using mask = simd::m32v;
    using ivec = simd::i32v;
    using uvec = simd::u32v;
    using sint = int;
    using sreal = float;

    using simd::abs;
    using simd::floor;
    using simd::max;
    using simd::min;
    using simd::select;
    using simd::sqrt;
    inline ivec as_ivec(const real &a) noexcept
    {
        return simd::as_i32(a);
    }
    inline real as_real(const ivec &a) noexcept
    {
        return simd::as_f32(a);
    }
    inline uvec asuint(const real &a) noexcept
    {
        return simd::as_u32(a);
    }
    inline real asfloat(const uvec &a) noexcept
    {
        return simd::as_f32(a);
    }
    inline real to_real(const ivec &a) noexcept
    {
        return simd::to_f32(a);
    }
    inline ivec trunc_to_ivec(const real &a) noexcept
    {
        return simd::trunc_to_i32(a);
    }

    // The same text again, over the SIMD types.
    // NOLINTBEGIN(readability-duplicate-include)
#include "src/render/cpu/math/shared_math_body.h" // IWYU pragma: export

#include "src/render/shaders/shared/srgb.slang"         // IWYU pragma: export
#include "src/render/shaders/shared/tonemap.slang"      // IWYU pragma: export
#include "src/render/shaders/shared/background.slang"   // IWYU pragma: export
#include "src/render/shaders/shared/brdf.slang"         // IWYU pragma: export
#include "src/render/shaders/shared/ibl.slang"          // IWYU pragma: export
#include "src/render/shaders/shared/sh.slang"           // IWYU pragma: export
#include "src/render/shaders/shared/diffuse.slang"      // IWYU pragma: export
#include "src/render/shaders/shared/lights.slang"       // IWYU pragma: export
#include "src/render/shaders/shared/material.slang"     // IWYU pragma: export
#include "src/render/shaders/shared/lightmap.slang"     // IWYU pragma: export
#include "src/render/shaders/shared/shadow.slang"       // IWYU pragma: export
#include "src/render/shaders/shared/ao.slang"           // IWYU pragma: export
#include "src/render/shaders/shared/fxaa.slang"         // IWYU pragma: export
#include "src/render/shaders/shared/styles.slang"       // IWYU pragma: export
#include "src/render/shaders/shared/transmission.slang" // IWYU pragma: export
#include "src/render/shaders/shared/clearcoat.slang"    // IWYU pragma: export
#include "src/render/shaders/shared/sheen.slang"        // IWYU pragma: export
#include "src/render/shaders/shared/angles.slang"       // IWYU pragma: export
#include "src/render/shaders/shared/iridescence.slang"  // IWYU pragma: export
#include "src/render/shaders/shared/anisotropy.slang"   // IWYU pragma: export
#include "src/render/shaders/shared/backdrop.slang"     // IWYU pragma: export
#include "src/render/shaders/shared/equirect.slang"     // IWYU pragma: export
    // NOLINTEND(readability-duplicate-include)

    // The vector `v` in every lane.
    inline real3 broadcast(const float v[3]) noexcept
    {
        return { real(v[0]), real(v[1]), real(v[2]) };
    }
} // namespace wide

#endif
