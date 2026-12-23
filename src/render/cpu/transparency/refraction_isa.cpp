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
#include "src/render/cpu/data/scratch.h"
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

        // Tap `i` of 4 of the tent around texel `c` of the level above: 2c - 1 + i, clamped to `size`.
        uint32_t backdrop_tap(uint32_t c, uint32_t i, uint32_t size) noexcept
        {
            return std::min(std::max((2 * c) + i, 1U) - 1, size - 1);
        }

        // Three planes of `stride` floats from `p` on, LANES texels at a time.
        wide::real3 load_planes3(const float *p, size_t stride) noexcept
        {
            return { simd::loadu(p), simd::loadu(p + stride), simd::loadu(p + (2 * stride)) };
        }
        void store_planes3(float *p, size_t stride, const wide::real3 &v) noexcept
        {
            simd::storeu(p, v.x);
            simd::storeu(p + stride, v.y);
            simd::storeu(p + (2 * stride), v.z);
        }

        // Row y of `source` filtered along x with tent_combine for MipScratch::padded(width) texels of the
        // level above, into `out`. Both `unpacked` and `out` are parts of a MipScratch.
        void tent_filter_row(
            const uint32_t *texels, const BackdropLevel &source, uint32_t y, uint32_t width, float *unpacked, float *out
        ) noexcept
        {
            const size_t padded = MipScratch::padded(width);
            const size_t stride = MipScratch::unpacked_stride(width);
            // Tap -1 is the last float of the vector before tap 0.
            float *const taps = unpacked + MAX_LANES;
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the SIMD layer loads words as int32
            const auto *words = reinterpret_cast<const int32_t *>(texels) +
                                (2 * (size_t{ source.offset } + (size_t{ y } * source.stride)));
            for (size_t tap = 0; tap <= 2 * padded; tap += simd::LANES)
            {
                alignas(simd::LANE_ALIGN) std::array<int32_t, 2 * size_t{ simd::LANES }> clamped{};
                const bool whole = tap + simd::LANES <= source.width;
                for (size_t i = 0; !whole && i < simd::LANES; ++i)
                {
                    const size_t column = std::min<size_t>(tap + i, source.width - 1);
                    clamped[2 * i] = words[2 * column];
                    clamped[(2 * i) + 1] = words[(2 * column) + 1];
                }
                const simd::Pair<simd::i32v> texel =
                    simd::load_interleaved2(whole ? words + (2 * tap) : clamped.data());
                store_planes3(taps + tap, stride, wide::rgb9e5_unpack(simd::as_u32(texel.first)));
                store_planes3(taps + (3 * stride) + tap, stride, wide::unorm10x3_unpack(simd::as_u32(texel.second)));
            }
            for (size_t c = 0; c < MipScratch::CHANNELS; ++c)
            {
                float *const first = taps + (c * stride);
                *(first - 1) = *first;
            }
            for (size_t x = 0; x < padded; x += simd::LANES)
            {
                for (size_t c = 0; c < MipScratch::CHANNELS; c += 3)
                {
                    // Taps 2x - 1 and 2x of each lane's texel, or 2x + 1 and 2x + 2, in three channels.
                    const auto pair_at = [p = taps + (c * stride) + (2 * x), stride](ptrdiff_t tap) SIMD_LAMBDA
                    {
                        const simd::Pair<simd::f32v> r = simd::load_interleaved2(p + tap);
                        const simd::Pair<simd::f32v> g = simd::load_interleaved2(p + stride + tap);
                        const simd::Pair<simd::f32v> b = simd::load_interleaved2(p + (2 * stride) + tap);
                        return simd::Pair<wide::real3>{ { r.first, g.first, b.first },
                                                        { r.second, g.second, b.second } };
                    };
                    const simd::Pair<wide::real3> before = pair_at(-1);
                    const simd::Pair<wide::real3> after = pair_at(1);
                    store_planes3(
                        out + (c * padded) + x, padded,
                        wide::tent_combine(before.first, before.second, after.first, after.second)
                    );
                }
            }
        }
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

    // LANES texels at a time: tent_combine along each source row, then down four of the results. A
    // target row shares two source rows with the next, so each result stays in `scratch` until a
    // later row takes its place.
    void backdrop_mip_rows(
        const Backdrop &b, uint32_t level, uint32_t first, uint32_t end, const MipScratch &scratch
    ) noexcept
    {
        const BackdropLevel &source = b.levels[level - 1];
        const BackdropLevel &target = b.levels[level];
        const size_t padded = MipScratch::padded(target.width);
        float *const kept = scratch.floats + (MipScratch::CHANNELS * MipScratch::unpacked_stride(target.width));
        std::array<uint32_t, MipScratch::ROWS> kept_row{};
        kept_row.fill(source.height);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the SIMD layer stores words as int32
        auto *const words = reinterpret_cast<int32_t *>(b.texels);
        for (uint32_t y = first; y < end; ++y)
        {
            std::array<const float *, MipScratch::ROWS> rows{};
            for (uint32_t i = 0; i < MipScratch::ROWS; ++i)
            {
                const uint32_t row = backdrop_tap(y, i, source.height);
                const uint32_t place = row % MipScratch::ROWS;
                float *const filtered = kept + (place * MipScratch::CHANNELS * padded);
                if (kept_row[place] != row)
                {
                    tent_filter_row(b.texels, source, row, target.width, scratch.floats, filtered);
                    kept_row[place] = row;
                }
                rows[i] = filtered;
            }
            int32_t *const out = words + (2 * (size_t{ target.offset } + (size_t{ y } * target.stride)));
            for (size_t x = 0; x < target.width; x += simd::LANES)
            {
                const auto down = [&rows, padded](size_t at) SIMD_LAMBDA
                {
                    return wide::tent_combine(
                        load_planes3(rows[0] + at, padded), load_planes3(rows[1] + at, padded),
                        load_planes3(rows[2] + at, padded), load_planes3(rows[3] + at, padded)
                    );
                };
                const simd::i32v radiance = simd::as_i32(wide::rgb9e5_pack(down(x)));
                const simd::i32v transmittance = simd::as_i32(wide::unorm10x3_pack(down((3 * padded) + x)));
                if (x + simd::LANES <= target.width)
                {
                    simd::store_interleaved2(out + (2 * x), radiance, transmittance);
                    continue;
                }
                std::array<int32_t, 2 * size_t{ simd::LANES }> last{};
                simd::store_interleaved2(last.data(), radiance, transmittance);
                std::copy_n(last.data(), 2 * (target.width - x), out + (2 * x));
            }
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
