#pragma once

// The ambient occlusion kernels of ao_isa.cpp. Include it inside a per-ISA source's level
// namespace after raster.h, shading.h and isa.h; kernels_isa.cpp exports them through that level's
// table.

void RASTERMINAL_KERNEL_CALL ao_prepass_tile(const ShadeFrame &frame, const AoFrame &ao, const TileJob &job) noexcept;
void RASTERMINAL_KERNEL_CALL ao_tile(const AoFrame &ao, const TileJob &job) noexcept;
void RASTERMINAL_KERNEL_CALL
ao_denoise_tile(const AoFrame &ao, const TileJob &job, float *halo, uint8_t *codes) noexcept;
