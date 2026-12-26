#pragma once

// The transparent fragments a tile's blend records leave, and how the resolve composites them.

#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/tile.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // The fragments of one blend record in one group of RUN_PIXELS pixels of a tile's row.
    struct FragmentRun
    {
        uint32_t instance = 0;
        uint32_t primitive = 0; // with the blend mode, as PackedTriangle::primitive
        uint32_t first = 0;     // the leftmost fragment's index in the planes; the others follow it
        uint16_t group = 0;     // the tile's groups, row-major
        uint16_t mask = 0;      // the group's pixels that have a fragment, bit 0 the leftmost
    };
    static_assert(sizeof(FragmentRun) == 16);
    inline constexpr uint32_t TILE_GROUPS = TILE_PIXELS / RUN_PIXELS;

    // What a fragment holds, a float each. The raster writes the depth, shading the rest.
    enum class FragmentPlane : uint8_t
    {
        Depth, // reverse-Z, so the nearer of two has the larger depth
        // Straight color and alpha. The color is the shaded radiance, or the unlit base color for
        // multiply; alpha is the resolved opacity. A transmission fragment holds its surface
        // radiance and its coverage, rounded to an 8-bit code as the GPU stores it, or
        // NO_FRAGMENT.
        Red,
        Green,
        Blue,
        Alpha,
        // Transmission fragments only: the weight of the background seen through them, their screen
        // offset in render pixels, rounded to half floats as the GPU stores them, and the roughness
        // that blurs what they refract, as an 8-bit code from 0 to 255.
        WeightR,
        WeightG,
        WeightB,
        OffsetX,
        OffsetY,
        Blur,
        // Scenes with dispersion only: how far the offsets of red and blue light lie from that one, as half
        // floats too.
        RedX,
        RedY,
        BlueX,
        BlueY,
        Count
    };
    inline constexpr size_t FRAGMENT_PLANES = static_cast<size_t>(FragmentPlane::Count);
    // Those of scenes without transmission.
    inline constexpr size_t LAYER_PLANES = static_cast<size_t>(FragmentPlane::WeightR);
    // Those of scenes with transmission but no dispersion.
    inline constexpr size_t GLASS_PLANES = static_cast<size_t>(FragmentPlane::RedX);

    // The alpha of masked glass below its cutoff, which composites as no fragment.
    inline constexpr float NO_FRAGMENT = -1.0f;

    // The fragments of one tile's rows from row_begin up to row_end, in storage the caller owns and
    // grows. The raster counts every fragment and run it finds and keeps the runs, whole and in the
    // order it finds them, up to the first that lacks room, so kept_runs below run_count asks for
    // more room and a second raster. Shading and the resolve take what was kept. The resolve sets
    // only those rows, so a tile can composite in bands of rows when its fragments outgrow a capped
    // arena.
    struct FragmentArena
    {
        // Each has MAX_LANES floats past fragment_room, which stores of whole vectors run into.
        // Null for those that the scene does not need.
        std::array<float *, FRAGMENT_PLANES> planes{};
        FragmentRun *runs = nullptr;
        uint32_t fragment_room = 0;
        uint32_t run_room = 0;
        uint32_t fragments = 0;
        uint32_t run_count = 0;
        uint32_t kept = 0;
        uint32_t kept_runs = 0;
        uint32_t row_begin = 0;
        uint32_t row_end = TILE_SIZE;

        [[nodiscard]] constexpr float *operator[](FragmentPlane plane) const noexcept
        {
            return planes[static_cast<size_t>(plane)];
        }
    };

    // How resolve_fragments composites a pixel's fragments. Behind the first refracting fragment
    // of a pixel (src/render/backdrop.h) stands the backdrop, which the first run over a
    // refracting frame's tiles stores and the second run samples.
    enum class Resolve : uint8_t
    {
        // Every fragment as a layer over the opaque result.
        Layers,
        // The first run: the fragments behind the pixel's first refracting one, or all of them
        // without one, over the opaque result, with the depth of the nearest one composited, or
        // else the opaque depth, in Plane::BackdropDepth, and the refracting one's depth, or else 0,
        // in Plane::RefractingDepth.
        Backdrop,
        // The second run: the fragments in front of the first refracting one as layers, then that
        // one over FrameInputs::backdrop; pixels without one as Layers.
        Refract,
        // The second run in scenes with dispersion.
        Disperse,
    };
} // namespace render::cpu
