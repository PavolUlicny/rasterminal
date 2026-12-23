// The surfaces of the Solid and Unlit styles, which no light of the scene reaches.

#include "src/frame/frame_desc.h" // IWYU pragma: keep
#include "src/math/linalg.h"      // IWYU pragma: keep
#include "src/platform/compiler.h"
#include "src/prep/material.h"             // IWYU pragma: keep
#include "src/prep/prepared_scene.h"       // IWYU pragma: keep
#include "src/render/cpu/data/fragments.h" // IWYU pragma: keep
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/scene.h"   // IWYU pragma: keep
#include "src/render/cpu/data/scratch.h" // IWYU pragma: keep
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h" // IWYU pragma: keep
#include "src/render/styles.h"             // IWYU pragma: keep
#include "src/scene/types.h"               // IWYU pragma: keep

#include <algorithm> // IWYU pragma: keep
#include <array>     // IWYU pragma: keep
#include <bit>       // IWYU pragma: keep
#include <cstdint>
#include <iterator> // IWYU pragma: keep
#include <limits>   // IWYU pragma: keep
#include <utility>  // IWYU pragma: keep

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/shade/styles_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/shade/ground.h"
#include "src/render/cpu/shade/materials.h"
#include "src/render/cpu/shade/shade_isa.h"
#include "src/render/cpu/shade/styles.h"

    namespace
    {
        using namespace shading; // NOLINT(google-build-using-namespace): the pass is written in its terms

        template <ShadeStyle Style>
        RASTERMINAL_NOINLINE void
        solid_rows(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
        {
            TriangleLanes triangles;
            for_pixels(
                frame, tile,
                [&](const Pixels &at) SIMD_LAMBDA
                {
                    const uint32_t drawn = at.covered & ~at.ground;
                    if (drawn == 0)
                    {
                        return;
                    }
                    BatchIds ids;
                    const Batch batch = batch_of(frame, tile, at, drawn, ids);
                    load(frame, batch, NEEDS_NORMALS, triangles);
                    const Barycentrics bary = barycentrics(frame, batch, triangles);
                    store_pixels(
                        planes, Targets(at.offset, drawn), solid_radiance<Style>(frame, batch, triangles, bary)
                    );
                }
            );
        }
    } // namespace

    void solid_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
    {
        clear_rows(frame, tile, planes);
        if (frame.style.shading == ShadeStyle::SolidStudio)
        {
            solid_rows<ShadeStyle::SolidStudio>(frame, tile, planes);
        }
        else
        {
            solid_rows<ShadeStyle::SolidMatcap>(frame, tile, planes);
        }
    }

    void unlit_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
    {
        clear_rows(frame, tile, planes);
        TriangleLanes triangles;
        for_pixels(
            frame, tile,
            [&](const Pixels &at) SIMD_LAMBDA
            {
                for_programs(
                    frame, tile.instance + at.offset, at.covered & ~at.ground, Purpose::Unlit,
                    [&](const ShadeProgram &program, uint32_t lanes) SIMD_LAMBDA
                    {
                        BatchIds ids;
                        Batch batch = batch_of(frame, tile, at, lanes, ids);
                        batch.program = &program;
                        batch.purpose = Purpose::Unlit;
                        load(frame, batch, program.needs, triangles);
                        const Barycentrics bary = barycentrics(frame, batch, triangles);
                        const Evaluated evaluated(frame, batch, triangles, bary);
                        store_pixels(planes, Targets(at.offset, lanes), base_color_of(evaluated, bary, triangles));
                    }
                );
            }
        );
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
