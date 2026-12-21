// The refraction backdrop on the CPU: each tile's level-0 texels and depths after its first run,
// then the mip levels above them. Compiled once per CPU level like shade_isa.cpp, and apart from
// it so these kernels do not shift GCC's inlining in shade_tile; kernels_isa.cpp's table exports
// them. src/render/shaders/refraction.slang holds the GPU's passes, which take the same steps.

#include "src/render/backdrop.h"
#include "src/render/background.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shading.h"

#include <array>
#include <cmath> // IWYU pragma: keep (environment_sample.h uses it inside the level namespace)
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numbers> // IWYU pragma: keep (environment_sample.h uses it inside the level namespace)

#include "src/render/cpu/isa_begin.h"

// Arrays here index with [] rather than at(): where the compiler cannot prove an index in range,
// libc++ keeps at()'s throw helper as a weak symbol outside the level's namespace, which
// tools/check_isa_objects.py rejects.

namespace render::cpu::RASTERMINAL_ISA
{
#include "src/render/cpu/simd/simd.h"

#include "src/render/cpu/shared_math.h"

// environment_sample.h's half-float reads use it.
#include "src/render/cpu/texture_sample.h" // IWYU pragma: keep

#include "src/render/cpu/environment_sample.h"

#include "src/render/cpu/backdrop_isa.h"
#include "src/render/cpu/refraction_isa.h"

    namespace
    {
        using simd::f32x8;
        using simd::m32x8;
        using wide::real3;

        alignas(32) constexpr int32_t lane_index[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    } // namespace

    void RASTERMINAL_KERNEL_CALL
    store_backdrop(const ShadeFrame &f, const TileJob &tile, const TileRadiance &radiance) noexcept
    {
        const Backdrop &b = *f.backdrop;
        const BackdropLevel &base = b.levels[0];
        const Background &bg = f.background;
        const bool environment = bg.mode == BackgroundMode::Environment;
        // As composite_tile samples the environment background.
        const bool sampled = environment && bg.source != EnvironmentSource::None && f.environment != nullptr;
        const bool tinted = radiance.tg != nullptr;
        const uint32_t end_x = tile.x + TILE_SIZE < f.width ? tile.x + TILE_SIZE : f.width;
        const uint32_t end_y = tile.y + TILE_SIZE < f.height ? tile.y + TILE_SIZE : f.height;
        for (uint32_t y = tile.y; y < end_y; ++y)
        {
            for (uint32_t x0 = tile.x; x0 < end_x; x0 += 8)
            {
                const size_t offset = (size_t{ y - tile.y } * TILE_SIZE) + (x0 - tile.x);
                real3 l(
                    simd::loadu(radiance.r + offset), simd::loadu(radiance.g + offset), simd::loadu(radiance.b + offset)
                );
                real3 t;
                f32x8 depth;
                f32x8 refracting(0.0f);
                if (tinted)
                {
                    t = real3(
                        simd::loadu(radiance.tr + offset), simd::loadu(radiance.tg + offset),
                        simd::loadu(radiance.tb + offset)
                    );
                    depth = simd::loadu(radiance.backdrop_depth + offset);
                    refracting = simd::loadu(radiance.refracting_depth + offset);
                }
                else
                {
                    // shade_tile writes no radiance to a pixel without geometry.
                    const m32x8 hit = simd::loadu(tile.instance + offset) != simd::u32x8(NO_GEOMETRY);
                    l = wide::select(hit, l, real3(0.0f));
                    t = real3(simd::select(hit, simd::loadu(radiance.tr + offset), f32x8(1.0f)));
                    depth = simd::loadu(tile.depth + offset);
                }
                if (environment)
                {
                    // The environment joins the radiance through T, as the composite adds it.
                    const m32x8 through = (t.x > 0.0f) | (t.y > 0.0f) | (t.z > 0.0f);
                    if (sampled && simd::any(through))
                    {
                        const f32x8 column = simd::to_f32(simd::load(lane_index) + static_cast<int32_t>(x0)) + 0.5f;
                        const f32x8 row_center(static_cast<float>(y) + 0.5f);
                        const real3 d(
                            (column * bg.ray_x.x) + (row_center * bg.ray_y.x) + bg.ray_origin.x,
                            (column * bg.ray_x.y) + (row_center * bg.ray_y.y) + bg.ray_origin.y,
                            (column * bg.ray_x.z) + (row_center * bg.ray_y.z) + bg.ray_origin.z
                        );
                        real3 sky;
                        if (bg.source == EnvironmentSource::Equirect)
                        {
                            f32x8 u;
                            f32x8 v;
                            environment::equirect_uv(d, u, v);
                            sky = environment::sample_equirect(*f.environment, u, v);
                        }
                        else
                        {
                            sky = environment::sample_cube(*f.environment, d, f32x8(0.0f));
                        }
                        l = wide::select(through, l + (sky * b.environment_scale * t), l);
                    }
                    t = real3(0.0f);
                }
                alignas(32) std::array<uint32_t, 8> radiance_words{};
                alignas(32) std::array<uint32_t, 8> transmittance_words{};
                simd::store(radiance_words.data(), wide::rgb9e5_pack(l));
                simd::store(transmittance_words.data(), wide::unorm10x3_pack(t));
                const uint32_t lanes = end_x - x0 < 8 ? end_x - x0 : 8;
                uint32_t *texels = b.texels + (2 * (size_t{ base.offset } + (size_t{ y } * base.stride) + x0));
                for (size_t i = 0; i < lanes; ++i)
                {
                    texels[2 * i] = radiance_words[i];
                    texels[(2 * i) + 1] = transmittance_words[i];
                }
                alignas(32) std::array<float, 8> depths{};
                const size_t row = (size_t{ y } * b.depth_stride) + x0;
                simd::store(depths.data(), depth);
                std::memcpy(b.depth + row, depths.data(), lanes * sizeof(float));
                simd::store(depths.data(), refracting);
                std::memcpy(b.refracting_depth + row, depths.data(), lanes * sizeof(float));
            }
        }
    }

    void RASTERMINAL_KERNEL_CALL
    backdrop_mip_rows(const Backdrop &b, uint32_t level, uint32_t first, uint32_t end) noexcept
    {
        const simd::i32x8 lanes = simd::load(lane_index);
        for (uint32_t y = first; y < end; ++y)
        {
            tent_downsample_row(b.texels, b.levels[level - 1], b.levels[level], y, lanes);
        }
    }
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"
