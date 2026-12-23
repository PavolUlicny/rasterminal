#pragma once

// What the front end's kernels read and write: the frame's size and guard band, a run of triangles
// to set up, a run of elements to bin and the records they leave.

#include "src/math/linalg.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // What the front end's kernels know of the frame.
    struct FrontFrame
    {
        uint32_t width = 0; // render pixels
        uint32_t height = 0;
        uint32_t tiles_x = 0;
        // The guard band in clip space: |x| <= guard_x * w and |y| <= guard_y * w.
        float guard_x = 1.0f;
        float guard_y = 1.0f;
    };

    // Vertices transform_triangles keeps for the blocks of one job, a power of two.
    inline constexpr size_t RING_VERTICES = 16384;

    // Triangles [first, end) of one draw instance's primitive for transform_triangles, then
    // setup_triangles.
    struct SetupJob
    {
        const vec3 *positions = nullptr;
        size_t vertex_count = 0; // entries of positions, above every index
        const uint32_t *indices = nullptr;
        // Column-major: column c, row r at 4 c + r.
        std::array<float, 16> clip_from_local{};
        size_t first = 0;
        size_t end = 0;
        uint32_t instance = 0;
        bool cull_back = false;
        bool flip_winding = false;
        bool masked = false; // the records' bin entries carry MASKED_ENTRY
        // ORed into every record's primitive: a blend draw's mode at BLEND_MODE_SHIFT, else 0.
        uint32_t primitive_bits = 0;
        // RING_VERTICES entries, x and y of entry v at xy[2 v] and xy[2 v + 1], which
        // transform_triangles fills in a form only setup_triangles reads. Vertex v is at
        // v % RING_VERTICES while ring_first <= v <= ring_last, which carries over from one block
        // to the next of the same job. A block whose indices span RING_VERTICES or more has its
        // corners transformed one by one instead, corner k of triangle t at
        // 3 (t - corner_base) + k, which empties the ring.
        int32_t *xy = nullptr;
        float *depth = nullptr;
        size_t ring_first = 1; // empty while above ring_last
        size_t ring_last = 0;
        size_t corner_base = 0;
        bool per_corner = false;
    };

    // One front-end chunk's records so far, in storage the caller owns and grows between calls.
    // `order` lists every record once as its bin entry, in submission order, and has room for
    // both capacities together.
    struct SetupBins
    {
        PackedTriangle *triangles = nullptr;
        CompactRecord *compact = nullptr;
        uint32_t *order = nullptr;
        uint32_t *tile_counts = nullptr; // the entries of tile t at t + 1
        size_t triangle_capacity = 0;
        size_t compact_capacity = 0;
        size_t triangle_count = 0;
        size_t compact_count = 0;
    };

    // A triangle clipped against the near plane and the guard band becomes a fan of at most this
    // many triangles.
    inline constexpr size_t MAX_FAN = 6;
    // The room `triangles` and `compact` each need when setup_triangles starts or goes on. At any
    // level it holds a vector of triangles or a fan, so every call gets further.
    inline constexpr size_t SETUP_ROOM = MAX_LANES;
    static_assert(SETUP_ROOM >= MAX_FAN);

    // What bin_elements writes for an element whose tiles fit a square of two by two: the tile
    // index of the top-left one, with REACH_WIDE for the tile right of it as well, REACH_TALL for
    // the tile below it, and both for those two and the one below right. REACH_NONE for an element
    // that reaches no tile, REACH_OTHER for one the caller bins.
    inline constexpr uint32_t REACH_WIDE = 1U << 30U;
    inline constexpr uint32_t REACH_TALL = 1U << 31U;
    inline constexpr uint32_t REACH_TILE = REACH_WIDE - 1;
    inline constexpr uint32_t REACH_NONE = 0xFFFFFFFFU;
    inline constexpr uint32_t REACH_OTHER = 0xFFFFFFFEU;

    // Elements [first, end) of one instance of a point, line or Wireframe draw (ElementDraw) for
    // bin_elements.
    struct ElementJob
    {
        ElementKind kind = ElementKind::CirclePoints;
        const vec3 *positions = nullptr;
        const uint32_t *indices = nullptr;
        const uint8_t *edge_masks = nullptr;
        // Column-major: column c, row r at 4 c + r.
        std::array<float, 16> clip_from_local{};
        size_t first = 0;
        size_t end = 0;
        // Render pixels on each axis past a point's center or a segment's ends: the element's
        // tiles hold every pixel center within it.
        float reach = 0.0f;
        uint32_t *tile_counts = nullptr; // the entries of tile t at t + 1
        uint32_t *reached = nullptr;     // end - first entries
    };
} // namespace render::cpu
