#pragma once

// What the front end hands the tile raster: set-up triangles, points and segments, binned into
// TILE_SIZE tiles.

#include "src/math/linalg.h"
#include "src/render/cpu/data/tile.h"

#include <algorithm>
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

    // One triangle after clipping, snapping and setup, one cache line: its corners, from which each
    // tile works out the edge functions (edges_of).
    struct alignas(64) PackedTriangle
    {
        // Snapped to 1/256 pixel, in the order that makes the edge functions positive inside.
        // Corner 0 is the depth's origin.
        int32_t x[3];
        int32_t y[3];
        // Reverse-Z depth z/w at pixel (x, y): depth + depth_dx * dx + depth_dy * dy, with dx the
        // pixel center's distance from corner 0 in pixels.
        float depth;
        float depth_dx;
        float depth_dy;
        // Above every depth the raster computes from the coefficients over the triangle, and
        // what the raster adds to a block's corner depths to bound its pixels: both cover float
        // rounding.
        float depth_max;
        float depth_error;
        uint32_t instance;  // draw-instance index, id x
        uint32_t primitive; // triangle within the draw's primitive, id y, or a blend record's
        // Pixels whose centers the triangle's bounds contain, inclusive, within the frame.
        uint16_t min_x;
        uint16_t min_y;
        uint16_t max_x;
        uint16_t max_y;
        uint32_t unused;
    };
    static_assert(sizeof(PackedTriangle) == 64);

    // Edge k covers render pixel (x, y) when c[k] + a[k] * x + b[k] * y >= 0. That is the edge
    // function at the pixel center in 1/256 pixel units, floor-divided by 256, with the top-left
    // rule folded into c. Snapped coordinates stay within 2^23, so |a| and |b| stay below 2^24.
    struct TriangleEdges
    {
        std::array<int32_t, 3> a{};
        std::array<int32_t, 3> b{};
        std::array<int64_t, 3> c{};
    };

    // Whether pixel centers exactly on an edge along (dx, dy) are inside: top edges run right along a
    // row and left edges run up.
    inline bool is_top_left(int32_t dx, int32_t dy) noexcept
    {
        return dy < 0 || (dy == 0 && dx > 0);
    }

    inline TriangleEdges edges_of(const PackedTriangle &t) noexcept
    {
        TriangleEdges e;
        for (size_t k = 0; k < 3; ++k)
        {
            // E(p) = dx * (p.y - y[k]) - dy * (p.x - x[k]), positive inside. The -1 puts centers on
            // the other edges outside.
            const size_t to = k == 2 ? 0 : k + 1;
            const int32_t dx = t.x[to] - t.x[k];
            const int32_t dy = t.y[to] - t.y[k];
            const int64_t at_first_center = (int64_t{ dx } * (SUBPIXEL_HALF - t.y[k])) -
                                            (int64_t{ dy } * (SUBPIXEL_HALF - t.x[k])) - (is_top_left(dx, dy) ? 0 : 1);
            e.a[k] = -dy;
            e.b[k] = dx;
            // Pixel steps are multiples of 256 in the edge function, so floor division keeps its
            // sign at every pixel center. C++20 shifts signed values arithmetically.
            static_assert(SUBPIXEL_ONE == 256);
            e.c[k] = at_first_center >> 8; // NOLINT(hicpp-signed-bitwise)
        }
        return e;
    }

    // Whether a pixel of tile (tx, ty) within the triangle's bounds can pass all three edges. The
    // setup kernel counts bin entries with it and the front end places them, so both must agree.
    inline bool reaches_tile(const PackedTriangle &t, const TriangleEdges &e, uint32_t tx, uint32_t ty) noexcept
    {
        const int64_t left = std::max<uint32_t>(tx * TILE_SIZE, t.min_x);
        const int64_t right = std::min<uint32_t>((tx * TILE_SIZE) + TILE_SIZE - 1, t.max_x);
        const int64_t top = std::max<uint32_t>(ty * TILE_SIZE, t.min_y);
        const int64_t bottom = std::min<uint32_t>((ty * TILE_SIZE) + TILE_SIZE - 1, t.max_y);
        for (size_t k = 0; k < 3; ++k)
        {
            const int64_t a = e.a[k];
            const int64_t b = e.b[k];
            if (e.c[k] + std::max(a * left, a * right) + std::max(b * top, b * bottom) < 0)
            {
                return false;
            }
        }
        return true;
    }

    // A triangle whose snapped bounds hold one pixel center, which it covers. The raster writes
    // that pixel alone, with the depth it would compute there from its PackedTriangle.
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
        const PackedTriangle *triangles = nullptr;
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
