#pragma once

#include "src/math/linalg.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace importer
{
    // Splits polygons into corners - 2 triangles each. Concave polygons, polygons whose holes
    // join the outline through zero-width bridges, and polygons with hundreds of thousands of
    // corners keep their exact area. A polygon that crosses itself can take time that grows at
    // least with the square of its corner count. Holds scratch memory between calls, so a loader keeps one
    // per primitive.
    class PolygonTriangulator
    {
      public:
        // Appends corners - 2 triangles to `out` as triples of corner numbers (0 to
        // count - 1), wound as the polygon is. `count` must be at least 3 and below 2^32.
        void triangulate(const vec3 *corners, size_t count, std::vector<uint32_t> &out);

      private:
        // An open angle swept counter-clockwise from one direction to another.
        struct Sector
        {
            double from_x;
            double from_y;
            double to_x;
            double to_y;
        };

        // A k-d tree node over a range of order_, with the bounding box of its corners and
        // how many of them remain.
        struct Node
        {
            double min_x;
            double min_y;
            double max_x;
            double max_y;
            uint32_t begin;
            uint32_t end;
            uint32_t left;
            uint32_t right;
            uint32_t parent;
            uint32_t alive;
        };

        void build_groups();
        void build_tree();
        void clip_polygon(std::vector<uint32_t> &out);
        void clip(uint32_t corner, std::vector<uint32_t> &out);
        void clip_flats(std::vector<uint32_t> &out);
        [[nodiscard]] bool clippable_flat(uint32_t corner) const;
        [[nodiscard]] uint32_t live(uint32_t corner) const;
        [[nodiscard]] bool is_ear(uint32_t corner);
        [[nodiscard]] bool outside_edge(const Node &node, uint32_t u, uint32_t v) const;
        [[nodiscard]] bool blocks(uint32_t point, uint32_t a, uint32_t b, uint32_t c) const;
        [[nodiscard]] Sector interior(uint32_t corner) const;
        [[nodiscard]] static bool overlaps(const Sector &p, const Sector &q);
        [[nodiscard]] double orient(uint32_t a, uint32_t b, uint32_t c) const;

        std::vector<double> x_;
        std::vector<double> y_;
        std::vector<uint32_t> prev_;
        std::vector<uint32_t> next_;
        std::vector<uint8_t> clipped_;
        std::vector<uint32_t> flat_;
        // Corners grouped by position: group_ per corner, group_left_ the remaining corners of
        // each group, members_ the corners sorted by group, group_begin_ each group's first.
        std::vector<uint32_t> group_;
        std::vector<uint32_t> group_left_;
        std::vector<uint32_t> group_begin_;
        std::vector<uint32_t> members_;
        // The k-d tree, built above kTreeCorners corners: nodes_, the corners in leaf order,
        // each corner's leaf, and the traversal stack.
        std::vector<Node> nodes_;
        std::vector<uint32_t> order_;
        std::vector<uint32_t> leaf_;
        std::vector<uint32_t> stack_;
        bool indexed_ = false;
        size_t remaining_ = 0;
    };
} // namespace importer
