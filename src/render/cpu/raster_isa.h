#pragma once

// The tile rasters of raster_isa.cpp. Include it inside a per-ISA source's level namespace, as
// simd.h is, after raster.h and isa.h; kernels_isa.cpp exports it through that level's table.

void raster_tile(const TileJob &job) noexcept;
void raster_depth_tile(const TileJob &job) noexcept;
void raster_blend_tile(const TileJob &job, FragmentArena &arena) noexcept;
