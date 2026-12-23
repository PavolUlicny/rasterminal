// The refraction backdrop on the CPU: each tile's level-0 texels and depths after its first run,
// then the mip levels above them. Compiled once per CPU level like shade_isa.cpp, and apart from
// it so these kernels do not shift GCC's inlining in shade_tile; kernels_isa.cpp's table exports
// them. src/render/shaders/refraction.slang holds the GPU's passes, which take the same steps.

#include "src/prep/prepared_scene.h" // IWYU pragma: keep
#include "src/render/backdrop.h"
#include "src/render/background.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h" // IWYU pragma: keep
#include "src/render/cpu/data/scene.h"     // IWYU pragma: keep
#include "src/render/cpu/data/tile.h"

#include <algorithm> // IWYU pragma: keep
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/transparency/refraction_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

// Arrays here index with [] rather than at(): where the compiler cannot prove an index in range,
// libc++ keeps at()'s throw helper as a weak symbol outside the level's namespace, which
// tools/check_isa_objects.py rejects.

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/math/shared_math.h"
#include "src/render/cpu/simd/simd.h"
#include "src/render/cpu/texture/environment.h"
#include "src/render/cpu/transparency/backdrop.h"
#include "src/render/cpu/transparency/refraction_isa.h"

    namespace
    {
        using simd::f32v;
        using simd::LANE_ALIGN;
        using simd::LANES;
        using simd::m32v;
        using wide::real3;

    } // namespace

    void store_backdrop(const FrameInputs &f, const TileJob &tile, const TilePlanes &planes) noexcept
    {
        const Backdrop &b = *f.backdrop;
        const BackdropLevel &base = b.levels[0];
        const Background &bg = f.display.background;
        const bool environment = bg.mode == BackgroundMode::Environment;
        // As composite_tile samples the environment background.
        const bool sampled = environment && bg.source != EnvironmentSource::None && f.lights.environment != nullptr;
        const bool tinted = planes[Plane::TransmittanceG] != nullptr;
        const uint32_t end_x = tile.x + TILE_SIZE < f.view.width ? tile.x + TILE_SIZE : f.view.width;
        const uint32_t end_y = tile.y + TILE_SIZE < f.view.height ? tile.y + TILE_SIZE : f.view.height;
        for (uint32_t y = tile.y; y < end_y; ++y)
        {
            for (uint32_t x0 = tile.x; x0 < end_x; x0 += LANES)
            {
                const size_t offset = (size_t{ y - tile.y } * TILE_SIZE) + (x0 - tile.x);
                real3 l(
                    simd::loadu(planes[Plane::Red] + offset), simd::loadu(planes[Plane::Green] + offset),
                    simd::loadu(planes[Plane::Blue] + offset)
                );
                real3 t;
                f32v depth;
                f32v refracting(0.0f);
                if (tinted)
                {
                    t = real3(
                        simd::loadu(planes[Plane::TransmittanceR] + offset),
                        simd::loadu(planes[Plane::TransmittanceG] + offset),
                        simd::loadu(planes[Plane::TransmittanceB] + offset)
                    );
                    depth = simd::loadu(planes[Plane::BackdropDepth] + offset);
                    refracting = simd::loadu(planes[Plane::RefractingDepth] + offset);
                }
                else
                {
                    // shade_tile writes no radiance to a pixel without geometry.
                    const m32v hit = simd::loadu(tile.instance + offset) != simd::u32v(NO_GEOMETRY);
                    l = wide::select(hit, l, real3(0.0f));
                    t = real3(simd::select(hit, simd::loadu(planes[Plane::TransmittanceR] + offset), f32v(1.0f)));
                    depth = simd::loadu(tile.depth + offset);
                }
                if (environment)
                {
                    // The environment joins the radiance through T, as the composite adds it.
                    const m32v through = (t.x > 0.0f) | (t.y > 0.0f) | (t.z > 0.0f);
                    if (sampled && simd::any(through))
                    {
                        const f32v column = simd::to_f32(simd::lane_indices() + static_cast<int32_t>(x0)) + 0.5f;
                        const f32v row_center(static_cast<float>(y) + 0.5f);
                        const real3 d(
                            (column * bg.ray_x.x) + (row_center * bg.ray_y.x) + bg.ray_origin.x,
                            (column * bg.ray_x.y) + (row_center * bg.ray_y.y) + bg.ray_origin.y,
                            (column * bg.ray_x.z) + (row_center * bg.ray_y.z) + bg.ray_origin.z
                        );
                        real3 sky;
                        if (bg.source == EnvironmentSource::Equirect)
                        {
                            f32v u;
                            f32v v;
                            environment::equirect_uv(d, u, v);
                            sky = environment::sample_equirect(*f.lights.environment, u, v);
                        }
                        else
                        {
                            sky = environment::sample_cube(*f.lights.environment, d, f32v(0.0f));
                        }
                        l = wide::select(through, l + (sky * b.environment_scale * t), l);
                    }
                    t = real3(0.0f);
                }
                alignas(LANE_ALIGN) std::array<uint32_t, LANES> radiance_words{};
                alignas(LANE_ALIGN) std::array<uint32_t, LANES> transmittance_words{};
                simd::store(radiance_words.data(), wide::rgb9e5_pack(l));
                simd::store(transmittance_words.data(), wide::unorm10x3_pack(t));
                const uint32_t lanes = end_x - x0 < LANES ? end_x - x0 : LANES;
                uint32_t *texels = b.texels + (2 * (size_t{ base.offset } + (size_t{ y } * base.stride) + x0));
                for (size_t i = 0; i < lanes; ++i)
                {
                    texels[2 * i] = radiance_words[i];
                    texels[(2 * i) + 1] = transmittance_words[i];
                }
                alignas(LANE_ALIGN) std::array<float, LANES> depths{};
                const size_t row = (size_t{ y } * b.depth_stride) + x0;
                simd::store(depths.data(), depth);
                std::memcpy(b.depth + row, depths.data(), lanes * sizeof(float));
                simd::store(depths.data(), refracting);
                std::memcpy(b.refracting_depth + row, depths.data(), lanes * sizeof(float));
            }
        }
    }

    void backdrop_mip_rows(const Backdrop &b, uint32_t level, uint32_t first, uint32_t end) noexcept
    {
        const simd::i32v lanes = simd::lane_indices();
        for (uint32_t y = first; y < end; ++y)
        {
            tent_downsample_row(b.texels, b.levels[level - 1], b.levels[level], y, lanes);
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
