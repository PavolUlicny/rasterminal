#pragma once

// What one frame runs and keeps, decided once from its look and its bins, before the first pass over
// its tiles.

#include "src/frame/look.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/tile.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace render::cpu
{
    // A pass over the frame's tiles, or over its whole output. Each finishes before the next starts.
    enum class Step : uint8_t
    {
        // The raster and the normal prepass of every tile, then the main AO pass of every tile: a
        // pixel's AO reads its neighbors' depth and normal, and its denoise their AO.
        OcclusionDepth,
        Occlusion,
        // Every tile from its raster to the composite, back to back on one thread, so its planes
        // stay in that thread's cache. In a frame that refracts it also stores each tile's backdrop,
        // and leaves the tiles with a refracting fragment to RefractingTiles.
        Tiles,
        BackdropMips,
        // Draws the tiles Tiles left again, with the finished backdrop.
        RefractingTiles,
        // The blocks across tile edges (Output::seam_columns).
        Seams,
        Fxaa,
    };

    // A bit per Plane.
    using PlaneSet = uint32_t;
    static_assert(PLANES <= 32);

    template <class... Planes> constexpr PlaneSet plane_set(Planes... planes) noexcept
    {
        return ((PlaneSet{ 1 } << static_cast<uint32_t>(planes)) | ... | PlaneSet{ 0 });
    }

    // What the front end binned.
    struct BinSummary
    {
        bool any = false;     // a record of the visibility raster; without one no pixel is covered
        bool blended = false; // a blend draw
    };

    struct SceneFacts
    {
        // Some transmission fragment can refract at the frame's size (plan_backdrop).
        bool refracts = false;
    };

    struct FramePlan
    {
        std::array<Step, 16> steps{};
        size_t step_count = 0;
        // What opaque surfaces and transparent fragments evaluate their materials for.
        Purpose surfaces = Purpose::Lit;
        Purpose fragments = Purpose::Lit;
        bool blended = false;  // tiles run the transparency passes
        bool refracts = false; // tiles store the backdrop, and those with glass run twice
        bool occluded = false; // shading reads AO, which OcclusionDepth and Occlusion prepare
        bool direct = false;   // the composite writes the output itself, without the average
        PlaneSet planes = 0;   // those a tile may use

        [[nodiscard]] std::span<const Step> sequence() const noexcept { return { steps.data(), step_count }; }
    };

    // Whether the frame reads the shadow maps, for which the caller renders them before plan_frame.
    [[nodiscard]] bool reads_shadows(const FrameInputs &inputs, bool blended) noexcept;

    // Whether the frame's surfaces take ambient occlusion when any of them is drawn.
    [[nodiscard]] bool reads_ao(const FrameInputs &inputs, const frame::Look &look) noexcept;

    // `inputs` holds the frame's look and its fitted Output, but no backdrop yet.
    [[nodiscard]] FramePlan plan_frame(
        const FrameInputs &inputs, const frame::Look &look, const BinSummary &bins, const SceneFacts &scene
    ) noexcept;
} // namespace render::cpu
