// The shading of a tile's transparent fragments, in every style.

#include "src/frame/frame_desc.h" // IWYU pragma: keep
#include "src/math/linalg.h"      // IWYU pragma: keep
#include "src/platform/compiler.h"
#include "src/prep/environment.h" // IWYU pragma: keep
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h" // IWYU pragma: keep
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/styles.h" // IWYU pragma: keep
#include "src/scene/types.h"   // IWYU pragma: keep

#include <algorithm> // IWYU pragma: keep
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator> // IWYU pragma: keep
#include <limits>   // IWYU pragma: keep
#include <utility>  // IWYU pragma: keep

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/shade/fragments_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/shade/lighting.h"
#include "src/render/cpu/shade/shade_isa.h"
#include "src/render/cpu/shade/stream.h"
#include "src/render/cpu/shade/styles.h"

    namespace
    {
        using namespace shading; // NOLINT(google-build-using-namespace): the pass is written in its terms

        // What a batch of fragments leaves for the resolve (FragmentPlane). `glass` is set where the
        // program transmits.
        struct FragmentColor
        {
            real3 color;
            f32v alpha;
            Glass glass;

            // Written out, as Glass's.
            FragmentColor() noexcept {} // NOLINT(hicpp-use-equals-default,modernize-use-equals-default)
        };

        // The 8-bit code of `x` in [0, 1], as the GPU rounds it: NaN gives 0.
        f32v unorm8_code(const f32v &x) noexcept
        {
            return simd::floor((simd::min(simd::max(x, f32v(0.0f)), f32v(1.0f)) * 255.0f) + 0.5f);
        }

        // `x` rounded to the nearest half float, ties to even, for values within the half range;
        // others and NaN give 0.
        f32v round_to_half(const f32v &x) noexcept
        {
            const u32v bits = simd::as_u32(x);
            const u32v magnitude = bits & 0x7FFFFFFFU;
            // Below the smallest normal half, 2^-14: adding 0.5 lines the float's mantissa up with
            // the half's subnormal steps of 2^-24, and the addition rounds to even.
            const f32v subnormal = (simd::as_f32(magnitude) + 0.5f) - 0.5f;
            // The 13 mantissa bits a half lacks, rounded to even.
            const u32v odd = (magnitude >> 13) & 1U;
            const f32v normal = simd::as_f32((magnitude + 0xFFFU + odd) & 0xFFFFE000U);
            const f32v rounded = simd::select(simd::as_f32(magnitude) < 0x1p-14f, subnormal, normal);
            const f32v is_signed = simd::as_f32(simd::as_u32(rounded) | (bits & 0x80000000U));
            return simd::select(simd::as_f32(magnitude) <= MAX_HALF, is_signed, f32v(0.0f));
        }

        // The coverage a transmission fragment of resolved opacity `opacity` stores, by its material's
        // mode. Masked glass below its cutoff, or with NaN opacity, is no fragment.
        f32v glass_coverage(const ShadeProgram &program, const TriangleLanes &triangles, const f32v &opacity) noexcept
        {
            switch (program.coverage)
            {
            case prep::AlphaClass::Opaque:
                return { 1.0f };
            case prep::AlphaClass::Mask:
            {
                alignas(LANE_ALIGN) std::array<float, LANES> cutoff;
                for (size_t l = 0; l < LANES; ++l)
                {
                    cutoff[l] = triangles.in[l]->material->opacity.cutoff;
                }
                return simd::select(opacity >= simd::load(cutoff.data()), f32v(1.0f), f32v(NO_FRAGMENT));
            }
            case prep::AlphaClass::Blend:
                break;
            }
            return unorm8_code(opacity) / 255.0f;
        }

        // The color of a batch in the PBR style, and in `glass` what it asks of the background.
        real3 lit_fragment(
            const FrameInputs &frame,
            const TileJob &tile,
            const Batch &batch,
            const TriangleLanes &triangles,
            const Barycentrics &bary,
            const Evaluated &evaluated,
            Glass &glass
        ) noexcept
        {
            const ShadeProgram &program = *batch.program;
            if (program.unlit)
            {
                return base_color_of(evaluated, bary, triangles);
            }
            if (program.layer_mask == 0)
            {
                return lit_radiance<0>(frame, tile, batch, triangles, bary, evaluated, nullptr);
            }
            Glass *shown = (program.layer_mask & TRANSMISSION_LAYER) != 0 ? &glass : nullptr;
            if ((program.layer_mask & RARE_LAYERS) == 0)
            {
                return lit_radiance<COMMON_LAYERS>(frame, tile, batch, triangles, bary, evaluated, shown);
            }
            return lit_radiance<ALL_LAYERS>(frame, tile, batch, triangles, bary, evaluated, shown);
        }

        // The color of a batch in the Solid and Unlit styles. Transmission fragments show the style's
        // color over the background tinted by the albedo the style shows, unrefracted: (1 - t) times
        // the color, and t times that albedo as the background's weight, white unless it is the
        // material's.
        template <ShadeStyle Style>
        real3 styled_fragment(
            const FrameInputs &frame,
            const Batch &batch,
            const TriangleLanes &triangles,
            const Barycentrics &bary,
            const Evaluated &evaluated,
            Glass &glass
        ) noexcept
        {
            real3 color;
            real3 albedo(1.0f);
            if constexpr (Style == ShadeStyle::Unlit)
            {
                color = base_color_of(evaluated, bary, triangles);
                albedo = color;
            }
            else
            {
                color = solid_radiance<Style>(frame, batch, triangles, bary);
                if (frame.style.material_colors)
                {
                    albedo = solid_albedo(frame, batch);
                }
            }
            if ((batch.program->layer_mask & TRANSMISSION_LAYER) == 0)
            {
                return color;
            }
            const f32v t = transmission_of(evaluated);
            glass.weight = albedo * t;
            return color * (1.0f - t);
        }

        template <ShadeStyle Style>
        FragmentColor fragment_color(
            const FrameInputs &frame, const TileJob &tile, const Batch &batch, TriangleLanes &triangles
        ) noexcept
        {
            const ShadeProgram &program = *batch.program;
            load(frame, batch, program.needs, triangles);
            const Barycentrics bary = barycentrics(frame, batch, triangles);
            // Multiply fragments show the unlit base color in every style.
            const uint32_t slots =
                program.multiply ? (1U << slot_index(CoreSlot::BaseColor)) | (1U << OPACITY_SLOT) : ~0U;
            const Evaluated evaluated(frame, batch, triangles, bary, slots);
            FragmentColor out;
            out.alpha = opacity_of(evaluated, bary, triangles);
            out.glass.weight = real3(0.0f);
            out.glass.offset = { f32v(0.0f), f32v(0.0f) };
            out.glass.blur = f32v(0.0f);
            if (program.multiply)
            {
                out.color = base_color_of(evaluated, bary, triangles);
            }
            else if constexpr (Style == ShadeStyle::Pbr)
            {
                out.color = lit_fragment(frame, tile, batch, triangles, bary, evaluated, out.glass);
            }
            else
            {
                out.color = styled_fragment<Style>(frame, batch, triangles, bary, evaluated, out.glass);
            }
            if (program.transmits)
            {
                out.alpha = glass_coverage(program, triangles, out.alpha);
            }
            return out;
        }

        // `disperses`: whether the fragments' red and blue offsets are set.
        void store_fragments(
            const FragmentArena &arena, const Targets &targets, const FragmentColor &f, bool transmits, bool disperses
        ) noexcept
        {
            const auto store = [&](FragmentPlane plane, const f32v &value) SIMD_LAMBDA
            { targets.store(arena[plane], value); };
            const real3 color = stored(f.color);
            store(FragmentPlane::Red, color.x);
            store(FragmentPlane::Green, color.y);
            store(FragmentPlane::Blue, color.z);
            store(FragmentPlane::Alpha, f.alpha);
            if (transmits)
            {
                // Finite, which keeps an alpha of 0 without effect in the resolve.
                const real3 weight = stored(f.glass.weight);
                store(FragmentPlane::WeightR, weight.x);
                store(FragmentPlane::WeightG, weight.y);
                store(FragmentPlane::WeightB, weight.z);
                store(FragmentPlane::OffsetX, round_to_half(f.glass.offset.x));
                store(FragmentPlane::OffsetY, round_to_half(f.glass.offset.y));
                store(FragmentPlane::Blur, unorm8_code(f.glass.blur));
                if (arena[FragmentPlane::RedX] != nullptr)
                {
                    const wide::real2 none(f32v(0.0f), f32v(0.0f));
                    const wide::real2 red = disperses ? f.glass.red : none;
                    const wide::real2 blue = disperses ? f.glass.blue : none;
                    store(FragmentPlane::RedX, round_to_half(red.x));
                    store(FragmentPlane::RedY, round_to_half(red.y));
                    store(FragmentPlane::BlueX, round_to_half(blue.x));
                    store(FragmentPlane::BlueY, round_to_half(blue.y));
                }
            }
        }

        constexpr Purpose purpose_of(ShadeStyle style) noexcept
        {
            switch (style)
            {
            case ShadeStyle::Pbr:
                return Purpose::Lit;
            case ShadeStyle::Unlit:
                return Purpose::Unlit;
            case ShadeStyle::SolidStudio:
            case ShadeStyle::SolidMatcap:
                break;
            }
            return Purpose::Solid;
        }

        // Takes the fragments of runs, LANES at a time, from wherever the last call stopped.
        class RunReader
        {
          public:
            // The runs order[first] to order[end - 1] of the arena.
            RunReader(
                const FragmentArena &arena, const TileJob &tile, const uint32_t *order, ProgramRange range
            ) noexcept
                : m_runs(arena.runs), m_x(tile.x), m_y(tile.y), m_next(order + range.first), m_end(order + range.end)
            {
            }

            // Fills `lanes` and the pixels (x, y) with the next fragments and gives their number, at most
            // LANES. The lanes past them repeat the first.
            uint32_t take(Gathered &lanes, i32v &x, i32v &y) noexcept
            {
                if (m_left == 0 && m_next == m_end)
                {
                    return 0;
                }
                if (m_left == 0 && m_runs[*m_next].mask == ALL_LANES)
                {
                    const FragmentRun &run = m_runs[*m_next++];
                    const uint32_t pixel = run.group * RUN_PIXELS;
                    lanes.ids.instance.fill(run.instance);
                    lanes.ids.primitive.fill(run.primitive & PRIMITIVE_INDEX);
                    for (uint32_t l = 0; l < LANES; ++l)
                    {
                        lanes.target[l] = run.first + l;
                    }
                    x = simd::lane_indices() + static_cast<int32_t>(m_x + (pixel % TILE_SIZE));
                    y = i32v(static_cast<int32_t>(m_y + (pixel / TILE_SIZE)));
                    return LANES;
                }
                alignas(LANE_ALIGN) std::array<int32_t, LANES> xs;
                alignas(LANE_ALIGN) std::array<int32_t, LANES> ys;
                uint32_t used = 0;
                for (; used < LANES && (m_left != 0 || m_next != m_end); ++used)
                {
                    if (m_left == 0)
                    {
                        m_run = &m_runs[*m_next++];
                        m_left = m_run->mask;
                        m_at = m_run->first;
                    }
                    const uint32_t pixel =
                        (m_run->group * RUN_PIXELS) + static_cast<uint32_t>(std::countr_zero(m_left));
                    m_left &= m_left - 1;
                    lanes.ids.instance[used] = m_run->instance;
                    lanes.ids.primitive[used] = m_run->primitive & PRIMITIVE_INDEX;
                    lanes.target[used] = m_at++;
                    xs[used] = static_cast<int32_t>(m_x + (pixel % TILE_SIZE));
                    ys[used] = static_cast<int32_t>(m_y + (pixel / TILE_SIZE));
                }
                for (uint32_t l = used; l < LANES; ++l)
                {
                    lanes.ids.instance[l] = lanes.ids.instance[0];
                    lanes.ids.primitive[l] = lanes.ids.primitive[0];
                    lanes.target[l] = lanes.target[0];
                    xs[l] = xs[0];
                    ys[l] = ys[0];
                }
                x = simd::load(xs.data());
                y = simd::load(ys.data());
                return used;
            }

          private:
            const FragmentRun *m_runs;
            uint32_t m_x;
            uint32_t m_y;
            const uint32_t *m_next;
            const uint32_t *m_end;
            // The run taken last, its pixels still to take and the next one's fragment.
            const FragmentRun *m_run = nullptr;
            uint32_t m_left = 0;
            uint32_t m_at = 0;
        };

        template <ShadeStyle Style>
        RASTERMINAL_NOINLINE void fragment_runs(
            const FrameInputs &frame, const TileJob &tile, const ShadeScratch &scratch, const FragmentArena &arena
        ) noexcept
        {
            static_assert(RUN_PIXELS == LANES);
            constexpr Purpose purpose = purpose_of(Style);
            ProgramOrder order(scratch.programs);
            for (uint32_t r = 0; r < arena.kept_runs; ++r)
            {
                order.count(program_of(frame, arena.runs[r].instance, purpose), 1);
            }
            order.place();
            for (uint32_t r = 0; r < arena.kept_runs; ++r)
            {
                scratch.runs[order.take(program_of(frame, arena.runs[r].instance, purpose), 1)] = r;
            }
            TriangleLanes triangles;
            order.each(
                [&](uint32_t number, const ProgramRange &range) SIMD_LAMBDA
                {
                    const ShadeProgram &program = frame.scene.programs[number];
                    RunReader reader(arena, tile, scratch.runs, range);
                    Gathered lanes;
                    i32v x;
                    i32v y;
                    for (uint32_t used = reader.take(lanes, x, y); used != 0; used = reader.take(lanes, x, y))
                    {
                        Batch batch;
                        batch.instance = lanes.ids.instance.data();
                        batch.primitive = lanes.ids.primitive.data();
                        batch.covered = ALL_LANES >> (LANES - used);
                        batch.program = &program;
                        batch.purpose = purpose;
                        set_centers(frame, x, y, batch);
                        store_fragments(
                            arena, Targets(lanes.target.data(), batch.covered),
                            fragment_color<Style>(frame, tile, batch, triangles), program.transmits,
                            Style == ShadeStyle::Pbr && (program.layer_mask & DISPERSION_LAYER) != 0
                        );
                    }
                }
            );
        }
    } // namespace

    void shade_fragments(
        const FrameInputs &frame, const TileJob &tile, const ShadeScratch &scratch, const FragmentArena &arena
    ) noexcept
    {
        switch (frame.style.shading)
        {
        case ShadeStyle::Pbr:
            fragment_runs<ShadeStyle::Pbr>(frame, tile, scratch, arena);
            break;
        case ShadeStyle::SolidStudio:
            fragment_runs<ShadeStyle::SolidStudio>(frame, tile, scratch, arena);
            break;
        case ShadeStyle::SolidMatcap:
            fragment_runs<ShadeStyle::SolidMatcap>(frame, tile, scratch, arena);
            break;
        case ShadeStyle::Unlit:
            fragment_runs<ShadeStyle::Unlit>(frame, tile, scratch, arena);
            break;
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
