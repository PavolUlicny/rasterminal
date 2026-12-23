#pragma once

// The shading and composite kernels of shade_isa.cpp. Include it inside a per-ISA source's level
// namespace after raster.h, shading.h, kernels.h and isa.h; kernels_isa.cpp exports them through
// that level's table.

void shade_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept;
void shade_fragments(const ShadeFrame &frame, const TileJob &tile, FragmentArena &arena) noexcept;
bool resolve_fragments(
    const ShadeFrame &frame, const TileJob &tile, const FragmentArena &arena, const TileRadiance &radiance, Resolve mode
) noexcept;
void composite_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept;
void fill_encode_table(int32_t *table) noexcept;
void environment_probe(const ShadeEnvironment &env, EnvironmentProbe probe, const SharedArrays &arrays) noexcept;
void texture_probe(const ShadeTexture &texture, const float *srgb, const SharedArrays &arrays) noexcept;
void shadow_probe(const ShadeFrame &frame, uint32_t map, const SharedArrays &arrays) noexcept;
