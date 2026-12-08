#pragma once

// The tile raster of raster_isa.cpp. Include it inside a per-ISA source's level namespace, as
// simd.h is, after raster.h and isa.h; kernels_isa.cpp exports it through that level's table.

void RASTERMINAL_KERNEL_CALL raster_tile(const TileJob &job) noexcept;
