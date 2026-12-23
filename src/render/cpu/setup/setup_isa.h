#if defined(RT_SETUP_SETUP_ISA_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SETUP_SETUP_ISA_H
#undef RT_SETUP_SETUP_ISA_H
#else
#define RT_SETUP_SETUP_ISA_H
#endif

// The kernels of setup_isa.cpp; kernels_isa.cpp puts them in the level's table.
// Needs: data/front.h

void transform_triangles(const FrontFrame &frame, SetupJob &job) noexcept;
size_t setup_triangles(const FrontFrame &frame, const SetupJob &job, SetupBins &bins) noexcept;
void bin_elements(const FrontFrame &frame, const ElementJob &job) noexcept;

#endif
