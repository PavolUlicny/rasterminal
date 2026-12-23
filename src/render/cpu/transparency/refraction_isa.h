#pragma once

// The kernels of refraction_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/frame.h, data/tile.h

void store_backdrop(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept;
void backdrop_mip_rows(const Backdrop &backdrop, uint32_t level, uint32_t first, uint32_t end) noexcept;
