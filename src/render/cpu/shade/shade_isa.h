#if defined(RT_SHADE_SHADE_ISA_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_SHADE_ISA_H
#undef RT_SHADE_SHADE_ISA_H
#else
#define RT_SHADE_SHADE_ISA_H
#endif

// The kernels of shade_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/fragments.h, data/frame.h, data/materials.h, data/scene.h, data/tile.h, kernels.h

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

#endif
