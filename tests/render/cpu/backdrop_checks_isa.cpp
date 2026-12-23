// The backdrop accesses of one CPU level for the backdrop tests, compiled once per level like
// src/render/cpu/kernels_isa.cpp.

#include "tests/render/cpu/backdrop_checks.h"

#include "src/render/cpu/kernels.h"
#include "src/render/backdrop.h"

#include <algorithm>
#include <array>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "tests/render/cpu/backdrop_checks_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/simd/simd.h"

#include "src/render/cpu/math/shared_math.h"

#include "src/render/cpu/transparency/backdrop.h"

    namespace
    {
        void pack(const float *rgb, const float *t, uint32_t *words) noexcept
        {
            words[0] = scalar::rgb9e5_pack(scalar::real3(rgb[0], rgb[1], rgb[2]));
            words[1] = scalar::unorm10x3_pack(scalar::real3(t[0], t[1], t[2]));
        }

        void downsample(uint32_t *texels, const BackdropLevel *levels, uint32_t level) noexcept
        {
            alignas(32) constexpr int32_t lane_index[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
            for (uint32_t y = 0; y < levels[level].height; ++y)
            {
                tent_downsample_row(texels, levels[level - 1], levels[level], y, simd::load(lane_index));
            }
        }

        void sample(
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

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    const checks::BackdropOps *backdrop_ops()
    {
        static constexpr checks::BackdropOps ops{ &pack, &downsample, &sample };
        return &ops;
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"

#if HWY_ONCE
namespace render::cpu
{
    HWY_EXPORT(backdrop_ops);

    const checks::BackdropOps &checks::backdrop_ops_at(const Kernels &kernels)
    {
        hwy::SetSupportedTargetsForTest(kernels.target);
        const BackdropOps *ops = HWY_DYNAMIC_DISPATCH(backdrop_ops)();
        hwy::SetSupportedTargetsForTest(0);
        return *ops;
    }
} // namespace render::cpu
#endif
