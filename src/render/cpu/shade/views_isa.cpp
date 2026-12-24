// What a tile shows over its surfaces, or instead of them: the inspection views, the back-face
// highlight, edges and the Wireframe style's lines, in the overlay planes.

#include "src/frame/frame_desc.h" // IWYU pragma: keep
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/platform/compiler.h"
#include "src/prep/material.h"             // IWYU pragma: keep
#include "src/prep/prepared_scene.h"       // IWYU pragma: keep
#include "src/render/cpu/data/fragments.h" // IWYU pragma: keep
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/scratch.h" // IWYU pragma: keep
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/scene/types.h" // IWYU pragma: keep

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
#define HWY_TARGET_INCLUDE "src/render/cpu/shade/views_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/shade/ground.h"
#include "src/render/cpu/shade/materials.h"
#include "src/render/cpu/shade/shade_isa.h"
#include "src/render/cpu/shade/wire.h"

    namespace
    {
        using namespace shading; // NOLINT(google-build-using-namespace): the pass is written in its terms

        // Stores the overlay of LANES pixels whose planes start at `offset`: `color`, premultiplied,
        // and `coverage` in the lanes `lanes`, and nothing in the others.
        void store_overlay(
            const TilePlanes &planes, size_t offset, uint32_t lanes, const real3 &color, const f32v &coverage
        ) noexcept
        {
            const m32v on = simd::lanes_of(lanes);
            const f32v none(0.0f);
            simd::storeu(planes[Plane::OverlayR] + offset, simd::select(on, color.x, none));
            simd::storeu(planes[Plane::OverlayG] + offset, simd::select(on, color.y, none));
            simd::storeu(planes[Plane::OverlayB] + offset, simd::select(on, color.z, none));
            simd::storeu(planes[Plane::OverlayCoverage] + offset, simd::select(on, coverage, none));
        }

        // The base color or the shading normal of the pixels' materials, as PBR evaluates them in
        // every style, as a linear display value.
        template <frame::Inspect View>
        RASTERMINAL_NOINLINE void
        material_rows(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
        {
            constexpr bool base = View == frame::Inspect::BaseColor;
            static_assert(base || View == frame::Inspect::Normals);
            constexpr uint32_t slots = 1U << slot_index(base ? CoreSlot::BaseColor : CoreSlot::Normal);
            TriangleLanes triangles;
            for_pixels(
                frame, tile,
                [&](const Pixels &at) SIMD_LAMBDA
                {
                    const uint32_t drawn = at.covered & ~at.ground;
                    real3 color(0.0f);
                    for_programs(
                        frame, tile.instance + at.offset, drawn, Purpose::Lit,
                        [&](const ShadeProgram &program, uint32_t lanes) SIMD_LAMBDA
                        {
                            BatchIds ids;
                            Batch batch = batch_of(frame, tile, at, lanes, ids);
                            batch.program = &program;
                            // Unlit programs read no normals.
                            load(frame, batch, program.needs | (base ? 0U : NEEDS_NORMALS), triangles);
                            const Barycentrics bary = barycentrics(frame, batch, triangles);
                            const Evaluated evaluated(frame, batch, triangles, bary, slots);
                            real3 shown;
                            if constexpr (base)
                            {
                                shown = base_color_of(evaluated, bary, triangles);
                            }
                            else
                            {
                                const TangentFrame tangents =
                                    tangent_frame(bary, triangles, normals_at(frame, bary, triangles), program.needs);
                                shown = wide::normal_view_color(mapped_normal(
                                    evaluated, tangents, CoreSlot::Normal, evaluated.row(ValueRow::IorScales).y
                                ));
                            }
                            color = wide::select(simd::lanes_of(lanes), shown, color);
                        }
                    );
                    store_overlay(planes, at.offset, drawn, color, f32v(1.0f));
                }
            );
        }

        // The UV checker's color of a batch, and gray (sRGB 0.5) where the primitive has no UVs.
        real3 checker_of(const TriangleLanes &triangles, const Barycentrics &bary) noexcept
        {
            const vec2 none;
            uint32_t mapped = 0;
            for (size_t l = 0; l < LANES; ++l)
            {
                mapped |= triangles.in[l]->checker_uvs != nullptr ? 1U << l : 0U;
            }
            f32v u(0.0f);
            f32v v(0.0f);
            f32v du_dx(0.0f);
            f32v du_dy(0.0f);
            f32v dv_dx(0.0f);
            f32v dv_dy(0.0f);
            for (size_t k = 0; k < 3; ++k)
            {
                const simd::Pair<f32v> uv = simd::load_pairs(
                    [&](int l) SIMD_LAMBDA
                    {
                        const vec2 *uvs = triangles.in[l]->checker_uvs;
                        return &(uvs != nullptr ? uvs + triangles.index[k][l] : &none)->x;
                    }
                );
                u = u + (bary.b[k] * uv.first);
                v = v + (bary.b[k] * uv.second);
                du_dx = du_dx + (bary.dx[k] * uv.first);
                du_dy = du_dy + (bary.dy[k] * uv.first);
                dv_dx = dv_dx + (bary.dx[k] * uv.second);
                dv_dy = dv_dy + (bary.dy[k] * uv.second);
            }
            const real3 checker = wide::uv_checker_color(
                u, v, simd::max(simd::abs(du_dx), simd::abs(du_dy)), simd::max(simd::abs(dv_dx), simd::abs(dv_dy))
            );
            return wide::select(simd::lanes_of(mapped), checker, real3(0.214041f));
        }

        void checker_rows(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
        {
            TriangleLanes triangles;
            for_pixels(
                frame, tile,
                [&](const Pixels &at) SIMD_LAMBDA
                {
                    const uint32_t drawn = at.covered & ~at.ground;
                    real3 color(0.0f);
                    if (drawn != 0)
                    {
                        BatchIds ids;
                        const Batch batch = batch_of(frame, tile, at, drawn, ids);
                        load(frame, batch, 0, triangles);
                        color = checker_of(triangles, barycentrics(frame, batch, triangles));
                    }
                    store_overlay(planes, at.offset, drawn, color, f32v(1.0f));
                }
            );
        }

        // The highlight's tint over (`color`, `coverage`) in the lanes that show a back face.
        void highlight(const Batch &batch, const TriangleLanes &triangles, real3 &color, f32v &coverage) noexcept
        {
            // The edge functions' sum at the pixel center has the sign of the clip-space determinant
            // (reconstruct::clip_edges) wherever the triangle is visible, so it tells the screen
            // winding.
            const auto edge_at = [&batch, &triangles](size_t k) SIMD_LAMBDA
            {
                const f32v(&edge)[3] = triangles.edge[k];
                return (edge[0] * batch.px) + (edge[1] * batch.py) + edge[2];
            };
            const f32v sum = edge_at(0) + edge_at(1) + edge_at(2);
            alignas(LANE_ALIGN) std::array<float, LANES> winding;
            for (size_t l = 0; l < LANES; ++l)
            {
                winding[l] = triangles.in[l]->winding;
            }
            const m32v back = (sum * simd::load(winding.data())) < 0.0f;
            const f32v share(wide::BACK_FACE_COVERAGE);
            const real3 tint = real3(wide::BACK_FACE_TINT_R, wide::BACK_FACE_TINT_G, wide::BACK_FACE_TINT_B) * share;
            color = wide::select(back, tint + (color * (1.0f - share)), color);
            coverage = simd::select(back, share + (coverage * (1.0f - share)), coverage);
        }

        // The lines along the drawn edges of the lanes' triangles over (`color`, `coverage`).
        void edges(
            const FrameInputs &frame, const Batch &batch, const TriangleLanes &triangles, real3 &color, f32v &coverage
        ) noexcept
        {
            alignas(LANE_ALIGN) std::array<int32_t, LANES> masks;
            for (size_t l = 0; l < LANES; ++l)
            {
                const uint8_t *drawn = triangles.in[l]->edge_masks;
                masks[l] = drawn != nullptr ? drawn[batch.primitive[l] & ~ELEMENT_PRIMITIVE] : 0;
            }
            const Barycentrics bary = barycentrics(frame, batch, triangles);
            const i32v mask = simd::load(masks.data());
            const f32v half(frame.overlay.edge_half_width);
            f32v line(0.0f);
            for (size_t i = 0; i < 3; ++i)
            {
                // Edge i runs from corner i to corner i + 1, where corner i + 2's barycentric is 0.
                const size_t k = (i + 2) % 3;
                const f32v at = wide::line_coverage(wide::edge_distance(bary.b[k], bary.dx[k], bary.dy[k]), half);
                line = simd::select((mask & static_cast<int32_t>(1U << i)) != 0, simd::max(line, at), line);
            }
            color = (broadcast(frame.overlay.edge_color) * line) + (color * (1.0f - line));
            coverage = line + (coverage * (1.0f - line));
        }
    } // namespace

    void view_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
    {
        clear_rows(frame, tile, planes);
        switch (frame.overlay.inspect)
        {
        case frame::Inspect::None:
            break;
        case frame::Inspect::BaseColor:
            material_rows<frame::Inspect::BaseColor>(frame, tile, planes);
            break;
        case frame::Inspect::Normals:
            material_rows<frame::Inspect::Normals>(frame, tile, planes);
            break;
        case frame::Inspect::UvChecker:
            checker_rows(frame, tile, planes);
            break;
        }
    }

    void overlay_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
    {
        const bool over_view = frame.overlay.inspect != frame::Inspect::None;
        TriangleLanes triangles;
        for_pixels(
            frame, tile,
            [&](const Pixels &at) SIMD_LAMBDA
            {
                // In tiles with transparent fragments composite_tile reads the overlay of every pixel.
                const uint32_t drawn = at.covered & ~at.ground;
                real3 color(0.0f);
                f32v coverage(0.0f);
                if (over_view)
                {
                    color.x = simd::loadu(planes[Plane::OverlayR] + at.offset);
                    color.y = simd::loadu(planes[Plane::OverlayG] + at.offset);
                    color.z = simd::loadu(planes[Plane::OverlayB] + at.offset);
                    coverage = simd::loadu(planes[Plane::OverlayCoverage] + at.offset);
                }
                if (drawn != 0)
                {
                    BatchIds ids;
                    const Batch batch = batch_of(frame, tile, at, drawn, ids);
                    load(frame, batch, 0, triangles);
                    if (frame.overlay.highlight)
                    {
                        highlight(batch, triangles, color, coverage);
                    }
                    if (frame.overlay.edges)
                    {
                        edges(frame, batch, triangles, color, coverage);
                    }
                }
                store_overlay(planes, at.offset, drawn, color, coverage);
            }
        );
    }

    // The Wireframe style's overlay: from (0, 0), each segment the tile's wire bins hold
    // composites (wire_color * c, c) with `over` in bin order, c being line_coverage at a
    // covered pixel center's distance to the segment's line. With one color for every segment,
    // `over` keeps the color at wire_color times the coverage, so the segments composite
    // coverage alone and the color planes follow from it, which changes only rounding. Runs of
    // up to LANES entries of one draw-instance are set up together.
    void wire_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
    {
        float *coverage = planes[Plane::OverlayCoverage];
        for (size_t i = 0; i < TILE_PIXELS; i += LANES)
        {
            simd::storeu(coverage + i, f32v(0.0f));
        }
        const auto tile_x = static_cast<int32_t>(tile.x);
        const auto tile_y = static_cast<int32_t>(tile.y);
        WireLanes lanes{};
        size_t cursor = 0;
        for (size_t c = 0; c < tile.wire_chunk_count; ++c)
        {
            const BinChunk &chunk = tile.wire_chunks[c];
            const uint32_t end = chunk.tile_start[tile.tile + 1];
            for (uint32_t entry = chunk.tile_start[tile.tile]; entry < end;)
            {
                size_t element = chunk.first + (chunk.entries[entry] & ENTRY_INDEX);
                const ElementDraw &draw =
                    reconstruct::element_draw(tile.wire_draws, tile.wire_draw_count, element, cursor);
                const size_t draw_end = draw.first + (size_t{ draw.count } * draw.instance_count);
                uint32_t index = 0;
                const uint32_t instance = reconstruct::element_instance(draw, element - draw.first, index);
                uint32_t count = 0;
                for (;;)
                {
                    uint32_t v[2];
                    reconstruct::element_vertices(ElementKind::Wire, draw.indices, index, v);
                    const vec3 &p0 = draw.positions[v[0]];
                    const vec3 &p1 = draw.positions[v[1]];
                    lanes.ends[0][count] = p0.x;
                    lanes.ends[1][count] = p0.y;
                    lanes.ends[2][count] = p0.z;
                    lanes.ends[3][count] = p1.x;
                    lanes.ends[4][count] = p1.y;
                    lanes.ends[5][count] = p1.z;
                    ++count;
                    ++entry;
                    if (count == LANES || entry == end)
                    {
                        break;
                    }
                    element = chunk.first + (chunk.entries[entry] & ENTRY_INDEX);
                    if (element >= draw_end ||
                        reconstruct::element_instance(draw, element - draw.first, index) != instance)
                    {
                        break;
                    }
                }
                const uint32_t drawn = wire_lanes(
                    frame, frame.scene.instances[instance].clip_rows, draw.half, count, tile_x, tile_y, lanes
                );
                const f32v half(draw.half);
                for (uint32_t bits = drawn; bits != 0; bits &= bits - 1)
                {
                    wire_lane(lanes, static_cast<size_t>(std::countr_zero(bits)), half, tile_x, tile_y, coverage);
                }
            }
        }
        const real3 color = broadcast(frame.overlay.wire_color);
        for (size_t i = 0; i < TILE_PIXELS; i += LANES)
        {
            const f32v a = simd::loadu(coverage + i);
            simd::storeu(planes[Plane::OverlayR] + i, color.x * a);
            simd::storeu(planes[Plane::OverlayG] + i, color.y * a);
            simd::storeu(planes[Plane::OverlayB] + i, color.z * a);
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"
