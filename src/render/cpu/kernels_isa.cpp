// One level's kernel table, compiled once per CPU level (rasterminal_cpu_isa in src/CMakeLists.txt).

#include "src/math/linalg.h"
#include "src/render/cpu/kernels.h"
#include "src/render/styles.h"

#include <cstddef>
#include <cstdint>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/kernels_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/ao/ao_isa.h"
#include "src/render/cpu/math/shared_math.h"
#include "src/render/cpu/post/composite_isa.h"
#include "src/render/cpu/post/post_isa.h"
#include "src/render/cpu/raster/raster_isa.h"
#include "src/render/cpu/setup/setup_isa.h"
#include "src/render/cpu/shade/shade_isa.h"
#include "src/render/cpu/simd/simd.h"
#include "src/render/cpu/transparency/refraction_isa.h"
#include "src/render/cpu/transparency/resolve_isa.h"

    namespace
    {
        using simd::LANE_ALIGN;
        using simd::LANES;

        void fill_matcap(float *texels) noexcept
        {
            using wide::real3;
            const auto rig = [](const vec3 &d) { return real3(d.x, d.y, d.z); };
            const real3 key = rig(STUDIO_KEY);
            const real3 fill = rig(STUDIO_FILL);
            const real3 rim = rig(STUDIO_RIM);
            const real3 toward_eye(0.0f, 0.0f, 1.0f);
            const real3 up(0.0f, 1.0f, 0.0f);
            constexpr float texel = 1.0f / static_cast<float>(MATCAP_SIZE);
            static_assert(MATCAP_SIZE % LANES == 0);
            for (uint32_t j = 0; j < MATCAP_SIZE; ++j)
            {
                const simd::f32v v((static_cast<float>(j) + 0.5f) * texel);
                for (uint32_t i = 0; i < MATCAP_SIZE; i += LANES)
                {
                    const simd::f32v u = (simd::to_f32(simd::lane_indices() + static_cast<int32_t>(i)) + 0.5f) * texel;
                    const wide::real2 t =
                        wide::studio_terms(wide::matcap_normal(u, v), toward_eye, key, fill, rim, up, simd::f32v(1.0f));
                    alignas(LANE_ALIGN) float x[LANES];
                    alignas(LANE_ALIGN) float y[LANES];
                    simd::store(x, t.x);
                    simd::store(y, t.y);
                    float *row = texels + (((size_t{ j } * MATCAP_SIZE) + i) * 2);
                    for (size_t l = 0; l < LANES; ++l)
                    {
                        row[2 * l] = x[l];
                        row[(2 * l) + 1] = y[l];
                    }
                }
            }
        }
    } // namespace

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    const Kernels *level_kernels()
    {
        static constexpr Kernels kernels{
            HWY_TARGET,         SIMD_PLAIN,         &transform_triangles, &setup_triangles, &bin_elements,
            &raster_tile,       &raster_depth_tile, &raster_blend_tile,   &shade_tile,      &shade_fragments,
            &resolve_fragments, &store_backdrop,    &backdrop_mip_rows,   &composite_tile,  &average_tile,
            &average_seam,      &fxaa_tile,         &ao_prepass_tile,     &ao_tile,         &ao_denoise_tile,
            &fill_encode_table, &fill_word_tables,  &fill_matcap
        };
        return &kernels;
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"

#if HWY_ONCE
namespace render::cpu
{
    HWY_EXPORT(level_kernels);

    const Kernels *dispatched_kernels()
    {
        return HWY_DYNAMIC_DISPATCH(level_kernels)();
    }

    int64_t compiled_targets() noexcept
    {
        return HWY_TARGETS;
    }
} // namespace render::cpu
#endif
