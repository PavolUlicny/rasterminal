#pragma once

// The kernels of post_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/frame.h, data/output.h, data/tile.h

void average_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &samples) noexcept;
void average_seam(const Output &output, uint32_t seam, bool row) noexcept;
void fxaa_tile(const Output &output, uint32_t x, uint32_t y) noexcept;
void fill_word_tables(int32_t *rg, int32_t *b) noexcept;
