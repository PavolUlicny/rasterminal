#pragma once

// The refraction backdrop's kernels of refraction_isa.cpp. Include it inside a per-ISA source's
// level namespace after raster.h, shading.h, kernels.h and isa.h; kernels_isa.cpp exports them
// through that level's table.

void RASTERMINAL_KERNEL_CALL
store_backdrop(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept;
void RASTERMINAL_KERNEL_CALL
backdrop_mip_rows(const Backdrop &backdrop, uint32_t level, uint32_t first, uint32_t end) noexcept;
