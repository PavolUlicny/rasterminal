#pragma once

#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"

#include <cstdint>
#include <span>

namespace prep
{
    // Whether `triangles`, corners by threes into `positions`, enclose a volume, and which way they wind.
    // `welded` names, per position, the first one at the same point. Seams that miss by up to 1e-5 of the
    // mesh's size are closed, and so are holes that need less than a twentieth of the surface to fill.
    // A point that lies on a neighbor's edge without splitting it counts as a hole as large as the faces
    // there, so a mesh with many of those is open and casts from both sides.
    [[nodiscard]] Closure
    closure_of(std::span<const vec3> positions, std::span<const uint32_t> welded, std::span<const uint32_t> triangles);
} // namespace prep
