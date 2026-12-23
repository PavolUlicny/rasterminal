#if defined(RT_SHADE_SHADE_ISA_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_SHADE_ISA_H
#undef RT_SHADE_SHADE_ISA_H
#else
#define RT_SHADE_SHADE_ISA_H
#endif

// The kernels of shade_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/fragments.h, data/frame.h, data/materials.h, data/scene.h, data/tile.h

void shade_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept;
void shade_fragments(const ShadeFrame &frame, const TileJob &tile, FragmentArena &arena) noexcept;
bool resolve_fragments(
    const ShadeFrame &frame, const TileJob &tile, const FragmentArena &arena, const TileRadiance &radiance, Resolve mode
) noexcept;

#endif
