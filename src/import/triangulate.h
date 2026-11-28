#pragma once

#include "src/math/linalg.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace importer
{
    // Splits polygons into corners - 2 triangles each. Holds scratch memory between calls, so
    // a loader keeps one per primitive.
    class PolygonTriangulator
    {
      public:
        // Appends corners - 2 triangles to `out` as triples of corner numbers (0 to
        // count - 1), wound as the polygon is. `count` must be at least 3.
        void triangulate(const vec3 *corners, size_t count, std::vector<uint32_t> &out);

      private:
        std::vector<vec2> projected_;
        std::vector<uint32_t> remaining_;
    };
} // namespace importer
