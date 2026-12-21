// The backdrop accesses of one CPU level for the backdrop tests, compiled once per level like
// src/render/cpu/kernels_isa.cpp.

#include "tests/render/cpu/backdrop_checks.h"

#include "src/render/backdrop.h"

#include <algorithm>
#include <array>

#include "src/render/cpu/isa_begin.h"

namespace render::cpu::RASTERMINAL_ISA
{
#include "src/render/cpu/simd/simd.h"

#include "src/render/cpu/shared_math.h"

#include "src/render/cpu/backdrop_isa.h"

    namespace
    {
        void RASTERMINAL_KERNEL_CALL pack(const float *rgb, const float *t, uint32_t *words) noexcept
        {
            words[0] = scalar::rgb9e5_pack(scalar::real3(rgb[0], rgb[1], rgb[2]));
            words[1] = scalar::unorm10x3_pack(scalar::real3(t[0], t[1], t[2]));
        }

        void RASTERMINAL_KERNEL_CALL downsample(uint32_t *texels, const BackdropLevel *levels, uint32_t level) noexcept
        {
            const BackdropLevel &target = levels[level];
            for (uint32_t y = 0; y < target.height; ++y)
            {
                for (uint32_t x = 0; x < target.width; ++x)
                {
                    tent_downsample(
                        texels, levels[level - 1], x, y,
                        texels + (2 * (size_t{ target.offset } + (size_t{ y } * target.stride) + x))
                    );
                }
            }
        }

        void RASTERMINAL_KERNEL_CALL sample(
            const uint32_t *texels, const BackdropLevel *levels, uint32_t top, float x, float y, float lod, float *out
        ) noexcept
        {
            const BackdropTexel t = backdrop_sample(texels, levels, top, x, y, lod);
            out[0] = t.radiance.x;
            out[1] = t.radiance.y;
            out[2] = t.radiance.z;
            out[3] = t.transmittance.x;
            out[4] = t.transmittance.y;
            out[5] = t.transmittance.z;
        }
    } // namespace

    constinit const checks::BackdropOps backdrop_ops{ &pack, &downsample, &sample };
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"
