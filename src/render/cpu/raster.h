#pragma once

// What the CPU front end hands the tile raster (PLAN 5.3 and 5.10): set-up triangles binned into
// TILE_SIZE tiles, the visibility targets of one tile they are drawn into, and the arena of
// transparent fragments the tile's blend records leave (PLAN 5.5).

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    struct ShadeFrame;

    inline constexpr uint32_t TILE_SIZE = 32;
    inline constexpr uint32_t TILE_PIXELS = TILE_SIZE * TILE_SIZE;
    inline constexpr uint32_t BLOCK_SIZE = 8;
    inline constexpr uint32_t TILE_BLOCKS = (TILE_SIZE / BLOCK_SIZE) * (TILE_SIZE / BLOCK_SIZE);
    // Vertices snap to 1/256 pixel (PLAN 5.1): one pixel, and its center's offset from its corner.
    inline constexpr int32_t SUBPIXEL_ONE = 256;
    inline constexpr int32_t SUBPIXEL_HALF = SUBPIXEL_ONE / 2;
    // Id x of a pixel no geometry covers.
    inline constexpr uint32_t NO_GEOMETRY = 0xFFFFFFFFU;
    // Id x of the ground shadow catcher's pixels (PLAN 5.6.3); id y is its triangle, 0 or 1.
    inline constexpr uint32_t GROUND_INSTANCE = 0xFFFFFFFEU;
    // A blend record's primitive holds its draw's prep::BlendMode from this bit up and its
    // triangle below (PLAN 5.5), which prep::MAX_PRIMITIVE_ELEMENTS keeps within the bits.
    inline constexpr uint32_t BLEND_MODE_SHIFT = 30;
    inline constexpr uint32_t PRIMITIVE_INDEX = (1U << BLEND_MODE_SHIFT) - 1;

    // One triangle after clipping, snapping and setup, oriented so that its edge functions are
    // positive inside.
    struct TriangleSetup
    {
        // Edge k covers render pixel (x, y) when edge_c[k] + edge_a[k] * x + edge_b[k] * y >= 0.
        // That is the edge function at the pixel center in 1/256 pixel units, floor-divided by 256,
        // with the top-left rule folded into edge_c. Snapped coordinates stay within 2^23, so
        // |edge_a| and |edge_b| stay below 2^24.
        std::array<int32_t, 3> edge_a{};
        std::array<int32_t, 3> edge_b{};
        std::array<int64_t, 3> edge_c{};
        // Reverse-Z depth z/w at pixel (x, y): depth + depth_dx * dx + depth_dy * dy, with dx the
        // pixel center's distance from (origin_x, origin_y) in pixels.
        float depth = 0.0f;
        float depth_dx = 0.0f;
        float depth_dy = 0.0f;
        // Above every depth the raster computes from the coefficients over the triangle, and
        // what the raster adds to a block's corner depths to bound its pixels: both cover float
        // rounding.
        float depth_max = 0.0f;
        float depth_error = 0.0f;
        int32_t origin_x = 0; // vertex 0 in 1/256 pixel
        int32_t origin_y = 0;
        uint32_t instance = 0;  // draw-instance index, id x
        uint32_t primitive = 0; // triangle within the draw's primitive, id y, or a blend record's
        // Pixels whose centers the triangle's bounds contain, inclusive, within the frame.
        uint32_t min_x = 0;
        uint32_t min_y = 0;
        uint32_t max_x = 0;
        uint32_t max_y = 0;
    };

    // A triangle whose snapped bounds hold one pixel center, which it covers. The raster writes
    // that pixel alone, with the depth it would compute there from the triangle's TriangleSetup.
    struct CompactRecord
    {
        uint16_t x = 0; // render pixel
        uint16_t y = 0;
        float depth = 0.0f;
        uint32_t instance = 0;  // id x
        uint32_t primitive = 0; // id y
    };

    // A bin entry with COMPACT_ENTRY set indexes `compact` with its ENTRY_INDEX bits, one without
    // indexes `triangles`. MASKED_ENTRY marks a record of a masked draw (frame::DrawClass::Mask),
    // whose pixels pass only where the material's opacity reaches its cutoff.
    inline constexpr uint32_t COMPACT_ENTRY = 1U << 31U;
    inline constexpr uint32_t MASKED_ENTRY = 1U << 30U;
    inline constexpr uint32_t ENTRY_INDEX = MASKED_ENTRY - 1;

    // One front-end chunk's records and their bins: tile t holds entries[tile_start[t]] up to
    // entries[tile_start[t + 1]], in the submission order of the triangles they came from.
    struct BinChunk
    {
        const TriangleSetup *triangles = nullptr;
        const CompactRecord *compact = nullptr;
        const uint32_t *tile_start = nullptr;
        const uint32_t *entries = nullptr;
    };

    // One transparent fragment of a tile, 32 bytes.
    struct Fragment
    {
        float depth = 0.0f; // reverse-Z, so the nearer of two has the larger depth
        uint32_t instance = 0;
        uint32_t primitive = 0; // with the blend mode, as TriangleSetup::primitive
        uint32_t pixel = 0;     // within the tile, row-major with a stride of TILE_SIZE
        // Written by shading: straight color and alpha. The color is the shaded radiance, or the
        // unlit base color for multiply; alpha is the resolved opacity.
        float color[4] = {};
    };

    // The fragments of one tile in storage the caller owns and grows: the raster fills
    // `fragments` up to `capacity` and sets `count` to every fragment it found, so a count above
    // the capacity asks for more room and a second raster. `order` has room for `capacity`
    // indices, which the composite sorts.
    struct FragmentArena
    {
        Fragment *fragments = nullptr;
        uint32_t *order = nullptr;
        size_t capacity = 0;
        size_t count = 0;
    };

    // One tile of the visibility raster. The targets are the tile's TILE_PIXELS pixels, row-major
    // with a stride of TILE_SIZE, and the raster clears them first. A shadow map's depth-only
    // raster has no id targets.
    struct TileJob
    {
        const BinChunk *chunks = nullptr; // in submission order
        size_t chunk_count = 0;
        const BinChunk *blend_chunks = nullptr; // the frame's blend draws, in submission order
        size_t blend_chunk_count = 0;
        uint32_t tile = 0;
        uint32_t x = 0; // render pixel of the tile's top-left corner
        uint32_t y = 0;
        float *depth = nullptr;
        uint32_t *instance = nullptr;
        uint32_t *primitive = nullptr;
        // The frame's shading inputs, which masked records read; null when none is masked.
        const ShadeFrame *shade = nullptr;
        // The final ambient occlusion codes of the tile's pixels (PLAN 5.7), laid out as the
        // targets, which shading reads; null when AO is off.
        const uint8_t *ao = nullptr;
    };
} // namespace render::cpu
