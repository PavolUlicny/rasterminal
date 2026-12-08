#pragma once

// The table of kernels each CPU ISA level exports (PLAN 5.10). Every entry is compiled for its
// level, so code reaches it only through the table select_kernels (isa.h) chose.

#include "src/math/linalg.h"
#include "src/render/background.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/raster.h"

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

    // One frame's background (PLAN 5.9) at the render size, and where it shows.
    struct BackgroundJob
    {
        Background background;
        uint32_t width = 0;
        uint32_t height = 0;
        uint8_t *pixels = nullptr; // RGBA8 rows, sRGB-encoded, straight alpha
        size_t stride = 0;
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
        // Writes the image pixels of the tile at render pixel (x, y): the background where
        // `instance` (the tile's id x target) is NO_GEOMETRY, the stand-in color elsewhere. Each
        // pixel depends only on its position and id, so the image does not depend on how tiles
        // are split between threads. `radiance` holds the exposed environment radiance of the
        // tile's uncovered pixels with a stride of TILE_SIZE, and is read only for the environment
        // background. The caller samples it: 32-bit MSVC compiles these objects with
        // __vectorcall as the default, so they call no function defined elsewhere.
        void(RASTERMINAL_KERNEL_CALL *composite_tile)(
            const BackgroundJob &job, uint32_t x, uint32_t y, const uint32_t *instance, const vec3 *radiance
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
