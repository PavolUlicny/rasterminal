// The composite of one tile's radiance over the background, with the tone mapping, the overlay and
// at the output size the encode. Compiled once per CPU level like shade_isa.cpp; kernels_isa.cpp's
// table exports it. It works on runs of LANES pixels.

#include "src/frame/look.h"
#include "src/platform/compiler.h"
#include "src/prep/prepared_scene.h" // IWYU pragma: keep
#include "src/render/background.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h" // IWYU pragma: keep
#include "src/render/cpu/data/output.h"
#include "src/render/cpu/data/scene.h" // IWYU pragma: keep
#include "src/render/cpu/data/tile.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/post/composite_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/simd/simd.h"
#include "src/render/cpu/math/shared_math.h"
#include "src/render/cpu/texture/environment.h"
#include "src/render/cpu/post/composite_isa.h"
#include "src/render/cpu/post/encode.h"

    namespace
    {
        using simd::f32v;
        using simd::i32v;
        using simd::LANE_ALIGN;
        using simd::LANES;
        using simd::m32v;
        using wide::real3;

        // A display color and alpha codes to RGBA8 pixels, for a render at the output size, or to
        // FXAA's encoded words with Output::encoded, which only opaque frames composite directly.
        // With Output::noise, the color channels of the run at x0 in row y take the texels under
        // them; x0 is a multiple of LANES, so the run's texels are adjacent.
        RASTERMINAL_ALWAYS_INLINE i32v
        encode(const Output &o, uint32_t x0, uint32_t y, const real3 &display, const i32v &alpha) noexcept
        {
            if (o.encoded != nullptr)
            {
                return post::encoded_word(o, display);
            }
            if (o.noise == nullptr)
            {
                return post::pack(
                    post::encode_unorm8(o.encode_table, display.x), post::encode_unorm8(o.encode_table, display.y),
                    post::encode_unorm8(o.encode_table, display.z), alpha
                );
            }
            const i32v texels = simd::loadu(o.noise + (size_t{ y % NOISE_SIZE } * NOISE_SIZE) + (x0 % NOISE_SIZE));
            const auto channel = [&](const f32v &value, int shift) SIMD_LAMBDA
            { return simd::trunc_to_i32(wide::encode_unorm8_dithered(value, post::noise_channel(texels, shift))); };
            return post::pack(channel(display.x, 0), channel(display.y, 8), channel(display.z, 16), alpha);
        }

        real3 tone_map(frame::ToneMapper mapper, const real3 &c) noexcept
        {
            switch (mapper)
            {
            case frame::ToneMapper::KhronosNeutral:
            {
                // The first steps of wide::tonemap_khronos_neutral, operation for operation: lanes
                // whose peak stays below the compression start take the offset color, so a run
                // where every lane does skips the compressed branch and its divisions.
                const f32v x = simd::min(c.x, simd::min(c.y, c.z));
                const f32v offset = simd::select(x < 0.08f, x - (6.25f * x * x), f32v(0.04f));
                const real3 shifted = c - offset;
                const f32v peak = simd::max(shifted.x, simd::max(shifted.y, shifted.z));
                if (simd::all(peak < wide::NEUTRAL_START_COMPRESSION))
                {
                    return shifted;
                }
                return wide::tonemap_khronos_neutral(c);
            }
            case frame::ToneMapper::Agx:
                return wide::tonemap_agx(c);
            case frame::ToneMapper::Aces:
                return wide::tonemap_aces(c);
            case frame::ToneMapper::None:
                break;
            }
            return wide::tonemap_none(c);
        }

        // One run's composited samples: display color D, or with a transparent background the
        // premultiplied color P and the coverage alpha.
        struct Composited
        {
            real3 color;
            f32v alpha;
        };

        // Tone mapping, the background blend and the overlay in the planes `overlay` (null for none)
        // of one run of LANES samples at `offset`. A run that is not tinted has gray transmittance,
        // all of it in t.x. This function and those that call it are inlined by force: out of line,
        // a run's vectors pass through memory, which costs the composite 8 to 10%.
        RASTERMINAL_ALWAYS_INLINE Composited composite_values(
            const FrameInputs &f,
            const real3 &exposed,
            const real3 &t,
            bool tinted,
            const real3 &back,
            const TilePlanes *overlay,
            size_t offset
        ) noexcept
        {
            const Background &bg = f.display.background;
            const real3 mapped = tone_map(bg.tone_mapper, exposed);
            Composited out;
            if (bg.mode == BackgroundMode::Transparent)
            {
                // alpha = max(1 - mean(T), max(P)).
                const f32v mean_t = tinted ? (t.x + t.y + t.z) * (1.0f / 3.0f) : t.x;
                out = { mapped, simd::max(1.0f - mean_t, simd::max(mapped.x, simd::max(mapped.y, mapped.z))) };
            }
            else
            {
                out = { wide::display_color(mapped, t, back), f32v(1.0f) };
            }
            if (overlay != nullptr)
            {
                // Premultiplied over: D' = D (1 - a) + c, and alpha' = alpha (1 - a) + a.
                const real3 c(
                    simd::loadu((*overlay)[Plane::OverlayR] + offset),
                    simd::loadu((*overlay)[Plane::OverlayG] + offset), simd::loadu((*overlay)[Plane::OverlayB] + offset)
                );
                const f32v a = simd::loadu((*overlay)[Plane::OverlayCoverage] + offset);
                out.color = (out.color * (1.0f - a)) + c;
                if (bg.mode == BackgroundMode::Transparent)
                {
                    out.alpha = (out.alpha * (1.0f - a)) + a;
                }
            }
            return out;
        }

        // The RGBA8 pixels of composited samples at the output size, stored straight.
        RASTERMINAL_ALWAYS_INLINE i32v
        encode_composited(const FrameInputs &f, uint32_t x0, uint32_t y, const Composited &c) noexcept
        {
            if (f.display.background.mode == BackgroundMode::Transparent)
            {
                const m32v visible = c.alpha >= (1.0f / 255.0f);
                const f32v divisor = simd::select(visible, c.alpha, f32v(1.0f));
                const i32v alpha_codes = simd::trunc_to_i32(
                    simd::select(visible, wide::floor((wide::saturate(c.alpha) * 255.0f) + 0.5f), f32v(0.0f))
                );
                return encode(f.output, x0, y, wide::select(visible, c.color / divisor, real3(0.0f)), alpha_codes);
            }
            return encode(f.output, x0, y, c.color, i32v(255));
        }

        // One run that holds geometry or shows the environment. `covered` holds the lanes of
        // scene geometry, and `hit` those and the ground catcher's, whose radiance is in `planes`; a
        // tinted run has every lane's radiance and its T per channel. A run that is not empty
        // composites the tile's overlay, if it has one, and so does every run of a Wireframe frame,
        // whose lines cross empty pixels.
        RASTERMINAL_ALWAYS_INLINE Composited composite_run(
            const FrameInputs &f,
            const TilePlanes &planes,
            size_t offset,
            uint32_t x0,
            uint32_t y,
            const m32v &covered,
            const m32v &hit,
            bool empty,
            bool sampled,
            bool tinted,
            const real3 &empty_radiance,
            const real3 &back
        ) noexcept
        {
            const Background &bg = f.display.background;
            real3 exposed = empty_radiance;
            real3 t(1.0f);
            if (!empty)
            {
                exposed = real3(
                              simd::loadu(planes[Plane::Red] + offset), simd::loadu(planes[Plane::Green] + offset),
                              simd::loadu(planes[Plane::Blue] + offset)
                          ) *
                          f.display.exposure;
                t = tinted ? real3(
                                 simd::loadu(planes[Plane::TransmittanceR] + offset),
                                 simd::loadu(planes[Plane::TransmittanceG] + offset),
                                 simd::loadu(planes[Plane::TransmittanceB] + offset)
                             )
                           : real3(simd::loadu(planes[Plane::TransmittanceR] + offset));
            }
            if (sampled && !simd::all(covered))
            {
                // The environment shows through empty pixels as radiance, with T = 0.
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
                // The ground catcher's L = 0 and T = 1 - s let the environment through as L = sky
                // (1 - s) and T = 0, and so does glass with its L and T.
                const real3 behind = sky * bg.scale;
                const real3 through = exposed + (behind * t);
                exposed = wide::select(covered, exposed, tinted ? through : wide::select(hit, through, behind));
                t = wide::select(covered, t, real3(0.0f));
            }
            const bool overlaid = (!empty || f.overlay.wire) && planes[Plane::OverlayR] != nullptr;
            return composite_values(f, exposed, t, tinted, back, overlaid ? &planes : nullptr, offset);
        }

        // The composite over the background. In a gray tile a run without geometry holds no
        // radiance (shade_tile skips it): it is black with full transmittance. Outside the
        // environment background every such run of a row gives the same samples, computed once per
        // row by the same composite_values, and without dithering the same pixels. A tinted tile
        // has radiance and per-channel T in every run. Direct encodes the pixels, or FXAA's words,
        // to the output; otherwise the samples go back to the radiance planes. Both instantiations
        // stay out of line, so the direct loop carries none of the sample path and
        // tools/check_vectorized.py finds each. As one loop, or with both inlined into
        // composite_tile, the direct composite ran 6 to 15% slower.
        template <bool Direct>
        RASTERMINAL_NOINLINE void
        composite(const FrameInputs &f, const TileJob &tile, const TilePlanes &planes) noexcept
        {
            const Background &bg = f.display.background;
            const bool sampled = bg.mode == BackgroundMode::Environment && bg.source != EnvironmentSource::None &&
                                 f.lights.environment != nullptr;
            const real3 empty_radiance = real3(0.0f) * f.display.exposure;
            const bool tinted = planes[Plane::TransmittanceG] != nullptr;
            // Empty runs carry the Wireframe overlay too, in a tile a segment reaches.
            const bool wired = f.overlay.wire && planes[Plane::OverlayR] != nullptr;
            [[maybe_unused]] const bool transparent = bg.mode == BackgroundMode::Transparent;
            real3 solid(0.0f);
            if (bg.mode == BackgroundMode::Color)
            {
                solid = wide::background_color(real3(bg.top.x, bg.top.y, bg.top.z));
            }
            const uint32_t end_x = tile.x + TILE_SIZE < f.view.width ? tile.x + TILE_SIZE : f.view.width;
            const uint32_t end_y = tile.y + TILE_SIZE < f.view.height ? tile.y + TILE_SIZE : f.view.height;
            [[maybe_unused]] alignas(LANE_ALIGN) int32_t pixels[LANES];
            // The gradient of the tile's rows, LANES at a time: a lane gives the scalar result. Zeroed
            // because GCC cannot tell that only gradient tiles read it.
            alignas(LANE_ALIGN) float gradient[3][TILE_SIZE] = {};
            if (bg.mode == BackgroundMode::Gradient)
            {
                for (uint32_t r = 0; r < TILE_SIZE; r += LANES)
                {
                    const real3 color = wide::background_gradient(
                        real3(bg.top.x, bg.top.y, bg.top.z), real3(bg.bottom.x, bg.bottom.y, bg.bottom.z),
                        simd::to_f32(simd::lane_indices() + static_cast<int32_t>(tile.y + r)),
                        f32v(static_cast<float>(f.view.height))
                    );
                    simd::store(gradient[0] + r, color.x);
                    simd::store(gradient[1] + r, color.y);
                    simd::store(gradient[2] + r, color.z);
                }
            }
            for (uint32_t y = tile.y; y < end_y; ++y)
            {
                real3 back = solid;
                if (bg.mode == BackgroundMode::Gradient)
                {
                    const uint32_t r = y - tile.y;
                    back = real3(f32v(gradient[0][r]), f32v(gradient[1][r]), f32v(gradient[2][r]));
                }
                // Only the Direct instantiation writes through it.
                // NOLINTNEXTLINE(misc-const-correctness)
                [[maybe_unused]] void *row =
                    f.output.encoded != nullptr
                        ? static_cast<void *>(f.output.encoded + (size_t{ y } * f.output.width))
                        : static_cast<void *>(f.output.pixels + (size_t{ y } * f.output.stride));
                bool have_empty = false;
                // The row's empty run once computed: its pixels when Direct, else its samples.
                std::conditional_t<Direct, i32v, Composited> cached_empty{};
                for (uint32_t x0 = tile.x; x0 < end_x; x0 += LANES)
                {
                    const size_t offset = (size_t{ y - tile.y } * TILE_SIZE) + (x0 - tile.x);
                    const simd::u32v ids = simd::loadu(tile.instance + offset);
                    const m32v hit = ids != simd::u32v(NO_GEOMETRY);
                    const m32v covered = hit & (ids != simd::u32v(GROUND_INSTANCE));
                    const bool empty = !tinted && simd::bitmask(hit) == 0;
                    if constexpr (Direct)
                    {
                        i32v run;
                        if (empty && !sampled && !wired && f.output.noise == nullptr)
                        {
                            if (!have_empty)
                            {
                                cached_empty = encode_composited(
                                    f, x0, y, composite_values(f, empty_radiance, real3(1.0f), false, back, nullptr, 0)
                                );
                                have_empty = true;
                            }
                            run = cached_empty;
                        }
                        else
                        {
                            run = encode_composited(
                                f, x0, y,
                                composite_run(
                                    f, planes, offset, x0, y, covered, hit, empty, sampled, tinted, empty_radiance, back
                                )
                            );
                        }
                        simd::store(pixels, run);
                        // A constant size for full runs keeps the copy a vector move.
                        uint8_t *out = static_cast<uint8_t *>(row) + (size_t{ x0 } * 4);
                        if (end_x - x0 >= LANES)
                        {
                            std::memcpy(out, pixels, sizeof pixels);
                        }
                        else
                        {
                            std::memcpy(out, pixels, size_t{ end_x - x0 } * sizeof(int32_t));
                        }
                    }
                    else
                    {
                        Composited c;
                        if (empty && !sampled && !wired)
                        {
                            if (!have_empty)
                            {
                                cached_empty =
                                    composite_values(f, empty_radiance, real3(1.0f), false, back, nullptr, 0);
                                have_empty = true;
                            }
                            c = cached_empty;
                        }
                        else
                        {
                            c = composite_run(
                                f, planes, offset, x0, y, covered, hit, empty, sampled, tinted, empty_radiance, back
                            );
                        }
                        simd::storeu(planes[Plane::Red] + offset, c.color.x);
                        simd::storeu(planes[Plane::Green] + offset, c.color.y);
                        simd::storeu(planes[Plane::Blue] + offset, c.color.z);
                        if (transparent)
                        {
                            simd::storeu(planes[Plane::TransmittanceR] + offset, c.alpha);
                        }
                    }
                }
            }
        }
    } // namespace

    void composite_tile(const FrameInputs &f, const TileJob &tile, const TilePlanes &planes) noexcept
    {
        if (f.output.supersample == 1 && f.output.alpha == nullptr)
        {
            composite<true>(f, tile, planes);
        }
        else
        {
            composite<false>(f, tile, planes);
        }
    }

    // Each bucket's code at its start and, where the code at its end differs, the first offset
    // with the higher code by bisection, which needs the encode not to decrease within a bucket.
    // tests/render/test_cpu_shading.cpp checks the floats around every code boundary.
    void fill_encode_table(int32_t *table) noexcept
    {
        constexpr auto floor_bits = std::bit_cast<int32_t>(ENCODE_FLOOR);
        constexpr int32_t bucket = 0x10000;
        const auto code_at = [](int32_t bits)
        { return static_cast<int32_t>(scalar::encode_unorm8(std::bit_cast<float>(bits))); };
        for (size_t b = 0; b < ENCODE_BUCKETS; ++b)
        {
            const int32_t first = floor_bits + (static_cast<int32_t>(b) * bucket);
            const int32_t code = code_at(first);
            int32_t next = bucket;
            if (b + 1 < ENCODE_BUCKETS && code_at(first + bucket - 1) != code)
            {
                int32_t below = first;
                int32_t above = first + bucket - 1;
                while (above - below > 1)
                {
                    const int32_t middle = below + ((above - below) / 2);
                    (code_at(middle) != code ? above : below) = middle;
                }
                next = above - first;
            }
            table[b] = static_cast<int32_t>((static_cast<uint32_t>(code) << 17U) | static_cast<uint32_t>(next));
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
