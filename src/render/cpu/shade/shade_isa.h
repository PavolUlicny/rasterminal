#if defined(RT_SHADE_SHADE_ISA_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_SHADE_ISA_H
#undef RT_SHADE_SHADE_ISA_H
#else
#define RT_SHADE_SHADE_ISA_H
#endif

// What the folder's per-ISA sources call across objects. Each source is its own object because
// compilers weigh inlining over a whole one, so a pass added to another's object changes its speed.
// Needs: data/fragments.h, data/frame.h, data/materials.h, data/scene.h, data/scratch.h, data/tile.h

// The kernels, which kernels_isa.cpp puts in the level's table: pbr_isa.cpp and fragments_isa.cpp.
void shade_tile(
    const FrameInputs &frame, const TileJob &tile, const ShadeScratch &scratch, const TilePlanes &planes
) noexcept;
void shade_fragments(
    const FrameInputs &frame, const TileJob &tile, const ShadeScratch &scratch, const FragmentArena &arena
) noexcept;

// The passes of shade_tile. Those that shade surfaces write the radiance and the transmittance of
// every pixel: pbr_isa.cpp and styles_isa.cpp.
void pbr_tile(
    const FrameInputs &frame, const TileJob &tile, const ShadeScratch &scratch, const TilePlanes &planes
) noexcept;
void solid_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept;
void unlit_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept;
// The inspection view in the overlay planes, over surfaces without radiance (views_isa.cpp).
void view_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept;
// The back-face highlight and edges, over the view or else from an empty overlay.
void overlay_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept;
// The Wireframe style's lines, as the whole overlay.
void wire_tile(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept;

#endif
