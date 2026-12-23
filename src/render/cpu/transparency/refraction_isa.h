#if defined(RT_TRANSPARENCY_REFRACTION_ISA_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_TRANSPARENCY_REFRACTION_ISA_H
#undef RT_TRANSPARENCY_REFRACTION_ISA_H
#else
#define RT_TRANSPARENCY_REFRACTION_ISA_H
#endif

// The kernels of refraction_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/frame.h, data/scratch.h, data/tile.h

void store_backdrop(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept;
void backdrop_mip_rows(
    const Backdrop &backdrop, uint32_t level, uint32_t first, uint32_t end, const MipScratch &scratch
) noexcept;

#endif
