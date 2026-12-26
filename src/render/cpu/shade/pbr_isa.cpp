// shade_tile, and the PBR shading of its surfaces.

#include "src/frame/frame_desc.h" // IWYU pragma: keep
#include "src/frame/look.h"
#include "src/math/linalg.h"               // IWYU pragma: keep
#include "src/platform/compiler.h"         // IWYU pragma: keep
#include "src/prep/environment.h"          // IWYU pragma: keep
#include "src/prep/material.h"             // IWYU pragma: keep
#include "src/prep/prepared_scene.h"       // IWYU pragma: keep
#include "src/render/cpu/data/fragments.h" // IWYU pragma: keep
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/scene.h" // IWYU pragma: keep
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h" // IWYU pragma: keep
#include "src/scene/types.h"               // IWYU pragma: keep

#include <algorithm>   // IWYU pragma: keep
#include <array>       // IWYU pragma: keep
#include <bit>         // IWYU pragma: keep
#include <cstdint>     // IWYU pragma: keep
#include <cstring>     // IWYU pragma: keep
#include <iterator>    // IWYU pragma: keep
#include <limits>      // IWYU pragma: keep
#include <type_traits> // IWYU pragma: keep
#include <utility>     // IWYU pragma: keep

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/shade/pbr_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/shade/ground.h"
#include "src/render/cpu/shade/lighting.h"
#include "src/render/cpu/shade/shade_isa.h"
#include "src/render/cpu/shade/stream.h"

    namespace
    {
        using namespace shading; // NOLINT(google-build-using-namespace): the pass is written in its terms

        real3 surface_color(
            const FrameInputs &frame, const TileJob &tile, const Batch &batch, TriangleLanes &triangles
        ) noexcept
        {
            const ShadeProgram &program = *batch.program;
            load(frame, batch, program.needs, triangles);
            const Barycentrics bary = barycentrics(frame, batch, triangles);
            const Evaluated evaluated(frame, batch, triangles, bary);
            if (program.unlit)
            {
                return base_color_of(evaluated, bary, triangles);
            }
            if ((program.layer_mask & OPAQUE_LAYERS) == 0)
            {
                return lit_radiance<0>(frame, tile, batch, triangles, bary, evaluated, nullptr);
            }
            if ((program.layer_mask & RARE_LAYERS) == 0)
            {
                return lit_radiance<OPAQUE_LAYERS & ~RARE_LAYERS>(
                    frame, tile, batch, triangles, bary, evaluated, nullptr
                );
            }
            return lit_radiance<OPAQUE_LAYERS>(frame, tile, batch, triangles, bary, evaluated, nullptr);
        }
    } // namespace

    void pbr_tile(
        const FrameInputs &frame, const TileJob &tile, const ShadeScratch &scratch, const TilePlanes &planes
    ) noexcept
    {
        clear_rows(frame, tile, planes);
        TriangleLanes triangles;
        for_sorted_pixels(
            frame, tile, Purpose::Lit, scratch, [&](const Batch &batch, const Targets &targets) SIMD_LAMBDA
            { store_pixels(planes, targets, surface_color(frame, tile, batch, triangles)); }
        );
    }

    // An inspection view, or else the style, picks the tile's surfaces, and edges, the back-face
    // highlight or the Wireframe style's lines go over them.
    void shade_tile(
        const FrameInputs &frame, const TileJob &tile, const ShadeScratch &scratch, const TilePlanes &planes
    ) noexcept
    {
        const OverlayPart &overlay = frame.overlay;
        if (overlay.inspect != frame::Inspect::None)
        {
            view_tile(frame, tile, planes);
        }
        else
        {
            switch (frame.style.shading)
            {
            case ShadeStyle::Pbr:
                pbr_tile(frame, tile, scratch, planes);
                break;
            case ShadeStyle::SolidStudio:
            case ShadeStyle::SolidMatcap:
                solid_tile(frame, tile, planes);
                break;
            case ShadeStyle::Unlit:
                unlit_tile(frame, tile, planes);
                break;
            }
            if (overlay.wire)
            {
                // Null in a tile no Wireframe segment reaches (tile_runner.cpp).
                if (planes[Plane::OverlayR] != nullptr)
                {
                    wire_tile(frame, tile, planes);
                }
                return;
            }
        }
        if (overlay.highlight || overlay.edges)
        {
            overlay_tile(frame, tile, planes);
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
