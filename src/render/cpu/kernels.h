#pragma once

// The table of kernels each CPU ISA level exports (PLAN 5.10). Every entry is compiled for its
// level, so code reaches it only through the table select_kernels (isa.h) chose.

#include "src/render/cpu/isa.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shading.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // The shared shading functions, and the polynomial standard functions under them, that the
    // table evaluates for the shared-math test, numbered as
    // src/render/shaders/shared_math_check.slang numbers them.
    enum class SharedFn : uint8_t
    {
        SrgbEncode,
        SrgbDecode,
        TonemapKhronosNeutral,
        TonemapAgx,
        TonemapAces,
        TonemapNone,
        Exp2,
        Log2,
        Pow,
        F0FromIor,
        GgxDistribution,
        SmithVisibility,
        FresnelSchlick,
        AlphaOf,
        BrdfDirect,
        IblRadiance,
        ShIrradiance,
        RangeWindow,
        DecayFalloff,
        AttenuationFalloff,
        SpotCone,
    };

    // Input channels for the widest function, sh_irradiance: nine coefficients and a normal.
    inline constexpr size_t SHARED_INPUTS = 30;

    // Structure of arrays, `count` elements per channel. A function reads its parameters in
    // order from channel 0 on, a vector as one channel per component and an Sh9 as its nine
    // vectors, and writes its result to channel 0, or channels 0 to 2 for a vector. An unsigned
    // parameter arrives as a float holding the integer.
    struct SharedArrays
    {
        std::array<const float *, SHARED_INPUTS> in{};
        std::array<float *, 3> out{};
        size_t count = 0;
    };

    struct Kernels
    {
        Level level = Level::Baseline;
        // Evaluate a shared function on every element: one at a time through the scalar
        // compilation of the shared math, or eight at a time through the 8-wide one.
        void(RASTERMINAL_KERNEL_CALL *shared_scalar)(SharedFn fn, const SharedArrays &arrays) noexcept = nullptr;
        void(RASTERMINAL_KERNEL_CALL *shared_wide)(SharedFn fn, const SharedArrays &arrays) noexcept = nullptr;
        // Clears the job's tile targets, then draws its binned triangles into them in submission
        // order.
        void(RASTERMINAL_KERNEL_CALL *raster_tile)(const TileJob &job) noexcept = nullptr;
        // Shades the tile's covered pixels from the visibility targets raster_tile left in `job`
        // and writes the HDR radiance L, clamped to [0, 65504], and the transmittance T (0
        // covered, 1 empty) of every pixel of the tile to `radiance`. Each pixel depends only on
        // its own id, so the image does not depend on how tiles are split between threads.
        // 32-bit MSVC compiles these objects with __vectorcall as the default, so the kernels
        // call no function defined elsewhere: `frame` holds everything they read, prepared
        // outside them (shade_inputs.h).
        void(RASTERMINAL_KERNEL_CALL *shade_tile)(
            const ShadeFrame &frame, const TileJob &job, const TileRadiance &radiance
        ) noexcept = nullptr;
        // Writes the tile's image pixels from `radiance`: the exposure, the tone mapper and the
        // background (the environment's radiance through empty pixels), then the display
        // encoding.
        void(RASTERMINAL_KERNEL_CALL *composite_tile)(
            const ShadeFrame &frame, const TileJob &job, const TileRadiance &radiance
        ) noexcept = nullptr;
        // Evaluates the environment lookups the kernels use on `arrays` (EnvironmentProbe), for
        // the tests.
        void(RASTERMINAL_KERNEL_CALL *environment_probe)(
            const ShadeEnvironment &environment, EnvironmentProbe probe, const SharedArrays &arrays
        ) noexcept = nullptr;
    };

    // One table per level, defined by that level's kernels_isa.cpp; only the compiled levels exist.
    namespace baseline
    {
        extern const Kernels kernels;
    }
    namespace avx2
    {
        extern const Kernels kernels;
    }
    namespace neon
    {
        extern const Kernels kernels;
    }
    namespace native
    {
        extern const Kernels kernels;
    }
} // namespace render::cpu
