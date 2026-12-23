#pragma once

// The kernels of ao_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/ao.h, data/frame.h, data/tile.h

void ao_prepass_tile(const ShadeFrame &frame, const AoFrame &ao, const TileJob &job) noexcept;
void ao_tile(const AoFrame &ao, const TileJob &job) noexcept;
void ao_denoise_tile(const AoFrame &ao, const TileJob &job, float *halo, uint8_t *codes) noexcept;
