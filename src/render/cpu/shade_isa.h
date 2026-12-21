#pragma once

// The shading and composite kernels of shade_isa.cpp. Include it inside a per-ISA source's level
// namespace after raster.h, shading.h, kernels.h and isa.h; kernels_isa.cpp exports them through
// that level's table.

void RASTERMINAL_KERNEL_CALL
shade_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept;
void RASTERMINAL_KERNEL_CALL
shade_fragments(const ShadeFrame &frame, const TileJob &tile, FragmentArena &arena) noexcept;
bool RASTERMINAL_KERNEL_CALL resolve_fragments(
    const ShadeFrame &frame, const TileJob &tile, const FragmentArena &arena, const TileRadiance &radiance, Resolve mode
) noexcept;
void RASTERMINAL_KERNEL_CALL
composite_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept;
void RASTERMINAL_KERNEL_CALL fill_encode_table(int32_t *table) noexcept;
void RASTERMINAL_KERNEL_CALL
environment_probe(const ShadeEnvironment &env, EnvironmentProbe probe, const SharedArrays &arrays) noexcept;
void RASTERMINAL_KERNEL_CALL
texture_probe(const ShadeTexture &texture, const float *srgb, const SharedArrays &arrays) noexcept;
void RASTERMINAL_KERNEL_CALL shadow_probe(const ShadeFrame &frame, uint32_t map, const SharedArrays &arrays) noexcept;
