#pragma once

// What the front end hands the tile raster: set-up triangles, points and segments, binned into
// TILE_SIZE tiles.

#include "src/math/linalg.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // Vertices snap to 1/256 pixel: one pixel, and its center's offset from its corner.
    inline constexpr int32_t SUBPIXEL_ONE = 256;
    inline constexpr int32_t SUBPIXEL_HALF = SUBPIXEL_ONE / 2;
    // Pixels a triangle or segment may reach past each side of the frame before clipping trims it.
    // With the 16384 render limit, snapped coordinates stay within (16384 + 8192) * 256 < 2^23.
    inline constexpr float GUARD_PIXELS = 8192.0f;
    // A blend record's primitive holds its draw's prep::BlendMode from this bit up and its triangle
    // below, which prep::MAX_PRIMITIVE_ELEMENTS keeps within the bits.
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

    // A bin entry with COMPACT_ENTRY set indexes `compact` with its ENTRY_INDEX bits, one with
    // ELEMENT_ENTRY names the element of its pass that many after the chunk's first (ElementDraw),
    // and one with neither indexes `triangles`. MASKED_ENTRY marks a record of a masked draw
    // (frame::DrawClass::Mask), whose pixels pass only where the material's opacity reaches its
    // cutoff.
    inline constexpr uint32_t COMPACT_ENTRY = 1U << 31U;
    inline constexpr uint32_t MASKED_ENTRY = 1U << 30U;
    inline constexpr uint32_t ELEMENT_ENTRY = 1U << 29U;
    inline constexpr uint32_t ENTRY_INDEX = ELEMENT_ENTRY - 1;

    // One front-end chunk's records and their bins: tile t holds entries[tile_start[t]] up to
    // entries[tile_start[t + 1]], in the submission order of the triangles and elements they came
    // from.
    struct BinChunk
    {
        const TriangleSetup *triangles = nullptr;
        const CompactRecord *compact = nullptr;
        const uint32_t *tile_start = nullptr;
        const uint32_t *entries = nullptr;
        size_t first = 0; // the chunk's first triangle or element in its pass's submission order
    };

    // What a draw-instance draws: triangles, or points or line segments, which the raster draws as
    // screen-aligned quads and shading reconstructs as impostors, or, for a Wireframe draw, the
    // segments of its triangles' edges.
    enum class ElementKind : uint8_t
    {
        Triangles,
        CirclePoints,
        SpherePoints,
        Lines,
        Wire,
    };

    // A point, line or Wireframe draw of a front-end pass, whose bin entries carry ELEMENT_ENTRY
    // and need no record: the tile passes rebuild each element from these streams and the
    // draw-instance's clip rows (ShadeInstance). Its elements follow its first one in the pass's
    // submission order, `count` per instance and each instance's in turn: a point per vertex, a
    // segment per index pair, or for Wire three per triangle, corner i drawing the edge to corner
    // (i + 1) % 3 when bit i + 3 of its edge mask is set.
    struct ElementDraw
    {
        size_t first = 0;
        uint32_t count = 0;
        uint32_t first_instance = 0;
        uint32_t instance_count = 0;
        ElementKind kind = ElementKind::CirclePoints;
        // Render pixels: half a point's side or half a line's width.
        float half = 0.5f;
        const vec3 *positions = nullptr; // the deformed ones for a deformed draw
        const uint32_t *indices = nullptr;
        const uint8_t *edge_masks = nullptr;
    };
} // namespace render::cpu
