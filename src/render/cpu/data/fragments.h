#pragma once

// The transparent fragments a tile's blend records leave, and how the resolve composites them.

#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/tile.h"

#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // One transparent fragment of a tile, 32 bytes.
    struct Fragment
    {
        float depth = 0.0f; // reverse-Z, so the nearer of two has the larger depth
        uint32_t instance = 0;
        uint32_t primitive = 0; // with the blend mode, as TriangleSetup::primitive
        uint32_t pixel = 0;     // within the tile, row-major with a stride of TILE_SIZE
        // Written by shading: straight color and alpha. The color is the shaded radiance, or the
        // unlit base color for multiply; alpha is the resolved opacity. A transmission fragment
        // holds its surface radiance and its coverage, rounded to an 8-bit code as the GPU stores
        // it, with the rest in FragmentExtras.
        float color[4] = {};
    };

    // What a transmission fragment keeps beside its Fragment, written by shading: the weight of the
    // background seen through it, its screen offset in render pixels as half floats (x, then y),
    // and the roughness that blurs what it refracts as an 8-bit code.
    struct FragmentExtras
    {
        float weight[3] = {};
        uint16_t offset[2] = {};
        uint8_t blur = 0;
    };

    // The fragments of one tile's rows from row_begin up to row_end, in storage the caller owns
    // and grows: the raster fills `fragments` up to `capacity` and sets `count` to every fragment
    // it found, so a count above the capacity asks for more room and a second raster. `order` has
    // room for `capacity` indices, which the composite sorts. The composite resolves only those
    // rows, so a tile can composite in bands of rows when its fragments outgrow a capped arena.
    // In scenes with transmission `extras` has room for `capacity` entries, one per fragment at the
    // same index; it is null in other scenes, whose fragments have no transmission mode.
    struct FragmentArena
    {
        Fragment *fragments = nullptr;
        uint32_t *order = nullptr;
        size_t capacity = 0;
        size_t count = 0;
        uint32_t row_begin = 0;
        uint32_t row_end = TILE_SIZE;
        FragmentExtras *extras = nullptr;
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
        // else the opaque depth, in TileRadiance::backdrop_depth, and the refracting one's depth,
        // or else 0, in TileRadiance::refracting_depth.
        Backdrop,
        // The second run: the fragments in front of the first refracting one as layers, then that
        // one over ShadeFrame::backdrop; pixels without one as Layers.
        Refract,
    };
} // namespace render::cpu
