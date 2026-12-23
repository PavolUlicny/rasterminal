#if defined(RT_RASTER_RASTER_ISA_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_RASTER_RASTER_ISA_H
#undef RT_RASTER_RASTER_ISA_H
#else
#define RT_RASTER_RASTER_ISA_H
#endif

// The kernels of raster_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/fragments.h, data/tile.h

void raster_tile(const TileJob &job) noexcept;
void raster_depth_tile(const TileJob &job) noexcept;
void raster_blend_tile(const TileJob &job, FragmentArena &arena) noexcept;

#endif
