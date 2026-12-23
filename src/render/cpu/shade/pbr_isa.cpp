// shade_tile, and the PBR shading of its surfaces.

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
#define HWY_TARGET_INCLUDE "src/render/cpu/shade/pbr_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/shade/ground.h"
#include "src/render/cpu/shade/lighting.h"
#include "src/render/cpu/shade/shade_isa.h"

    namespace
    {
        using namespace shading;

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
            return (program.layer_mask & OPAQUE_LAYERS) != 0
                       ? lit_radiance<OPAQUE_LAYERS>(frame, tile, batch, triangles, bary, evaluated, nullptr)
                       : lit_radiance<0>(frame, tile, batch, triangles, bary, evaluated, nullptr);
        }
    } // namespace

    void pbr_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
    {
        clear_rows(frame, tile, planes);
        TriangleLanes triangles;
        for_pixels(
            frame, tile,
            [&](const Pixels &at) SIMD_LAMBDA
            {
                for_programs(
                    frame, tile.instance + at.offset, at.covered & ~at.ground, Purpose::Lit,
                    [&](const ShadeProgram &program, uint32_t lanes) SIMD_LAMBDA
                    {
                        BatchIds ids;
                        Batch batch = batch_of(frame, tile, at, lanes, ids);
                        batch.program = &program;
                        const real3 color = surface_color(frame, tile, batch, triangles);
                        store_pixels(planes, at.offset, lanes, stored(color));
                    }
                );
            }
        );
    }

    // An inspection view, or else the style, picks the tile's surfaces, and edges, the back-face
    // highlight or the Wireframe style's lines go over them.
    void shade_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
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
                pbr_tile(frame, tile, planes);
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
