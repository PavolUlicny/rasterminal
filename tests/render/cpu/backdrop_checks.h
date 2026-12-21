#pragma once

// The CPU backdrop accesses of each compiled level (src/render/cpu/backdrop_isa.h) for the backdrop
// tests. backdrop_checks_isa.cpp defines one table per level.

#include "src/render/backdrop.h"
#include "src/render/cpu/isa.h"

#include <cstdint>

namespace render::cpu::checks
{
    struct BackdropOps
    {
        // The two words of a texel of radiance `rgb` and transmittance `t`.
        void(RASTERMINAL_KERNEL_CALL *pack)(const float *rgb, const float *t, uint32_t *words) noexcept = nullptr;
        // Every texel of levels[level] from levels[level - 1] through tent_downsample_row.
        void(RASTERMINAL_KERNEL_CALL *downsample)(
            uint32_t *texels, const BackdropLevel *levels, uint32_t level
        ) noexcept = nullptr;
        // backdrop_sample at level-0 position (x, y) and `lod`: radiance in out[0] to out[2] and
        // transmittance in out[3] to out[5].
        void(RASTERMINAL_KERNEL_CALL *sample)(
            const uint32_t *texels, const BackdropLevel *levels, uint32_t top, float x, float y, float lod, float *out
        ) noexcept = nullptr;
    };
} // namespace render::cpu::checks

namespace render::cpu::baseline
{
    extern const checks::BackdropOps backdrop_ops;
}
namespace render::cpu::avx2
{
    extern const checks::BackdropOps backdrop_ops;
}
namespace render::cpu::neon
{
    extern const checks::BackdropOps backdrop_ops;
}
namespace render::cpu::native
{
    extern const checks::BackdropOps backdrop_ops;
}
