#if defined(RT_TRANSPARENCY_RESOLVE_ISA_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_TRANSPARENCY_RESOLVE_ISA_H
#undef RT_TRANSPARENCY_RESOLVE_ISA_H
#else
#define RT_TRANSPARENCY_RESOLVE_ISA_H
#endif

// The kernel of resolve_isa.cpp; kernels_isa.cpp puts it in the level's table.
// Needs: data/fragments.h, data/frame.h, data/scratch.h, data/tile.h

bool resolve_fragments(
    const FrameInputs &frame,
    const TileJob &tile,
    const FragmentArena &arena,
    const ResolveScratch &scratch,
    const TilePlanes &planes,
    Resolve mode
) noexcept;

#endif
