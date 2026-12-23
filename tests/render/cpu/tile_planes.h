#pragma once

// The planes of a tile without transparent fragments, for tests that call its kernels by hand.

#include "src/render/cpu/data/tile.h"

#include <cstddef>

namespace render::cpu::checks
{
    // Radiance r, g and b, then the gray transmittance, TILE_PIXELS each from `first`.
    inline TilePlanes gray_planes(float *first)
    {
        TilePlanes planes;
        planes[Plane::Red] = first;
        planes[Plane::Green] = first + TILE_PIXELS;
        planes[Plane::Blue] = first + (size_t{ 2 } * TILE_PIXELS);
        planes[Plane::TransmittanceR] = first + (size_t{ 3 } * TILE_PIXELS);
        return planes;
    }
} // namespace render::cpu::checks
