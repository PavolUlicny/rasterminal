// The shading of a tile's transparent fragments, in every style.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/platform/compiler.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/styles.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator> // IWYU pragma: keep
#include <utility>  // IWYU pragma: keep

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/shade/fragments_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/shade/lighting.h"
#include "src/render/cpu/shade/shade_isa.h"
#include "src/render/cpu/shade/styles.h"

    namespace
    {
        using namespace shading;

        // What a batch of fragments leaves for the resolve (FragmentPlane). `glass` is set where the
        // program transmits.
        struct FragmentColor
        {
            real3 color;
            f32v alpha;
            Glass glass;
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
                    cutoff[l] = triangles.in[l]->material->opacity_read.cutoff;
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
            return lit_radiance<ALL_LAYERS>(
                frame, tile, batch, triangles, bary, evaluated,
                (program.layer_mask & TRANSMISSION_LAYER) != 0 ? &glass : nullptr
            );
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
            out.glass = { real3(0.0f), { f32v(0.0f), f32v(0.0f) }, f32v(0.0f) };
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

        // Stores the lanes `lanes` of LANES fragments from `first` on.
        void store_fragments(
            const FragmentArena &arena, uint32_t first, uint32_t lanes, const FragmentColor &f, bool transmits
        ) noexcept
        {
            const m32v on = simd::lanes_of(lanes);
            const auto store = [&](FragmentPlane plane, const f32v &value) SIMD_LAMBDA
            { simd::store_masked(arena[plane] + first, on, value); };
            const real3 color = stored(f.color);
            store(FragmentPlane::Red, color.x);
            store(FragmentPlane::Green, color.y);
            store(FragmentPlane::Blue, color.z);
            store(FragmentPlane::Alpha, f.alpha);
            if (transmits)
            {
                store(FragmentPlane::WeightR, f.glass.weight.x);
                store(FragmentPlane::WeightG, f.glass.weight.y);
                store(FragmentPlane::WeightB, f.glass.weight.z);
                store(FragmentPlane::OffsetX, round_to_half(f.glass.offset.x));
                store(FragmentPlane::OffsetY, round_to_half(f.glass.offset.y));
                store(FragmentPlane::Blur, unorm8_code(f.glass.blur));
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

        template <ShadeStyle Style>
        RASTERMINAL_NOINLINE void
        fragment_runs(const FrameInputs &frame, const TileJob &tile, const FragmentArena &arena) noexcept
        {
            TriangleLanes triangles;
            const FragmentRun *run_at = arena.runs;
            uint32_t left = 0; // the pixels of the run before run_at still to shade
            for (uint32_t first = 0; first < arena.kept; first += LANES)
            {
                const uint32_t count = std::min<uint32_t>(arena.kept - first, LANES);
                BatchIds from{};
                alignas(LANE_ALIGN) std::array<int32_t, LANES> x{};
                alignas(LANE_ALIGN) std::array<int32_t, LANES> y{};
                for (uint32_t l = 0; l < count; ++l)
                {
                    if (left == 0)
                    {
                        left = run_at->mask;
                        ++run_at;
                    }
                    const FragmentRun &run = *(run_at - 1);
                    const uint32_t pixel = (run.group * RUN_PIXELS) + static_cast<uint32_t>(std::countr_zero(left));
                    left &= left - 1;
                    from.instance[l] = run.instance;
                    from.primitive[l] = run.primitive & PRIMITIVE_INDEX;
                    x[l] = static_cast<int32_t>(tile.x + (pixel % TILE_SIZE));
                    y[l] = static_cast<int32_t>(tile.y + (pixel / TILE_SIZE));
                }
                // NDC y as reconstruct::center_y computes it, per lane.
                const f32v px = reconstruct::center_x(simd::load(x.data()), frame.view.ndc_x);
                const f32v py = 1.0f - ((simd::to_f32(simd::load(y.data())) + 0.5f) * frame.view.ndc_y);
                for_programs(
                    frame, from.instance.data(), (1U << count) - 1, purpose_of(Style),
                    [&](const ShadeProgram &program, uint32_t lanes) SIMD_LAMBDA
                    {
                        BatchIds ids;
                        Batch batch{ .px = px, .py = py, .program = &program, .purpose = purpose_of(Style) };
                        set_ids(batch, lanes, from.instance.data(), from.primitive.data(), ids);
                        store_fragments(
                            arena, first, lanes, fragment_color<Style>(frame, tile, batch, triangles), program.transmits
                        );
                    }
                );
            }
        }
    } // namespace

    void shade_fragments(const FrameInputs &frame, const TileJob &tile, const FragmentArena &arena) noexcept
    {
        switch (frame.style.shading)
        {
        case ShadeStyle::Pbr:
            fragment_runs<ShadeStyle::Pbr>(frame, tile, arena);
            break;
        case ShadeStyle::SolidStudio:
            fragment_runs<ShadeStyle::SolidStudio>(frame, tile, arena);
            break;
        case ShadeStyle::SolidMatcap:
            fragment_runs<ShadeStyle::SolidMatcap>(frame, tile, arena);
            break;
        case ShadeStyle::Unlit:
            fragment_runs<ShadeStyle::Unlit>(frame, tile, arena);
            break;
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
