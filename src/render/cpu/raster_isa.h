#pragma once

// The tile rasters of raster_isa.cpp. Include it inside a per-ISA source's level namespace, as
// simd.h is, after raster.h and isa.h; kernels_isa.cpp exports it through that level's table.

void RASTERMINAL_KERNEL_CALL raster_tile(const TileJob &job) noexcept;
void RASTERMINAL_KERNEL_CALL raster_depth_tile(const TileJob &job) noexcept;
void RASTERMINAL_KERNEL_CALL raster_blend_tile(const TileJob &job, FragmentArena &arena) noexcept;
