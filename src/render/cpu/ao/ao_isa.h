#if defined(RT_AO_AO_ISA_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_AO_AO_ISA_H
#undef RT_AO_AO_ISA_H
#else
#define RT_AO_AO_ISA_H
#endif

// The kernels of ao_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/ao.h, data/frame.h, data/tile.h

void ao_prepass_tile(const FrameInputs &frame, const AoFrame &ao, const TileJob &job) noexcept;
void ao_tile(const AoFrame &ao, const TileJob &job) noexcept;
void ao_denoise_tile(const AoFrame &ao, const TileJob &job, float *halo, uint8_t *codes) noexcept;

#endif
