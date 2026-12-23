#if defined(RT_POST_COMPOSITE_ISA_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_POST_COMPOSITE_ISA_H
#undef RT_POST_COMPOSITE_ISA_H
#else
#define RT_POST_COMPOSITE_ISA_H
#endif

// The kernels of composite_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/frame.h, data/tile.h

void composite_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &radiance) noexcept;
void fill_encode_table(int32_t *table) noexcept;

#endif
