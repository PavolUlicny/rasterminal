#pragma once

// The table of kernels each CPU ISA level exports. Every entry is compiled for its level, so code
// reaches it only through the table select_kernels (levels.h) chose.

#include "src/render/cpu/data/ao.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/front.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/output.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"

#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    struct Kernels
    {
        int64_t target = 0; // Highway's bit for the level
        bool plain = false; // the level computes with simd/plain.h
        // Transforms the vertices the job's triangles use to clip space, then projects and snaps
        // those inside the near plane and the guard band: the indices from the lowest to the
        // highest the triangles name that the ring does not hold yet, or, when they span the
        // ring, every corner on its own. Updates the job's ring, corner_base and per_corner.
        // The job holds at most RING_VERTICES / 3 triangles.
        void (*transform_triangles)(const FrontFrame &frame, SetupJob &job) noexcept = nullptr;
        // Sets up the job's triangles LANES at a time in submission order and appends what reaches a
        // pixel center to `bins`: a CompactRecord for a triangle whose bounds hold one center, a
        // PackedTriangle for every other one or for each piece of a clipped one. Back faces where
        // cull_back, triangles outside the frustum, of zero area after snapping or with no pixel
        // center in their bounds add nothing. Returns the first triangle it did not set up, which
        // is before `end` only when `bins` ran out of room (SETUP_ROOM).
        size_t (*setup_triangles)(const FrontFrame &frame, const SetupJob &job, SetupBins &bins) noexcept = nullptr;
        // Projects the job's elements LANES at a time and writes each one's REACH code to
        // reached[e - first], counting those that reach a square of tiles into tile_counts. An
        // undrawn Wireframe edge and an element outside every tile reach none; a point near or
        // past the depth range's ends or behind the eye, a segment that crosses the near plane or
        // the guard band, an element whose tiles do not fit the square and one whose projection
        // is not finite are the caller's.
        void (*bin_elements)(const FrontFrame &frame, const ElementJob &job) noexcept = nullptr;
        // Clears the job's depth and instance targets, then draws its binned records into them in
        // submission order. A masked record writes only the pixels that pass the depth test and
        // whose resolved opacity reaches the material's cutoff, reconstructed and sampled from
        // `job.inputs` as shade_tile would.
        void (*raster_tile)(const TileJob &job) noexcept = nullptr;
        // raster_tile for a shadow map: clears the job's depth target and draws the depth of its
        // records alone, with the same coverage, depth and masked test. The id targets are unused.
        void (*raster_depth_tile)(const TileJob &job) noexcept = nullptr;
        // Draws the job's blend records against the depth raster_tile left in `job`, which it
        // only reads: the pixels a record covers in front of it become runs in `arena`, in bin
        // order, with their depths. Sets the arena's counts and keeps the runs that fit.
        void (*raster_blend_tile)(const TileJob &job, FragmentArena &arena) noexcept = nullptr;
        // Shades the tile's covered pixels from the visibility targets raster_tile left in `job`
        // and writes the HDR radiance L, clamped to [0, 65504], and the gray transmittance T (0
        // covered, 1 empty) of every pixel of the tile to the color planes and TransmittanceR. Each
        // pixel depends only on its own id, so the image does not depend on how tiles are split between
        // threads. The kernels call no function defined elsewhere, which would run at the baseline
        // level and under fast math: `frame` holds everything they read, prepared outside them
        // (scene/shade_inputs.h).
        void (*shade_tile)(
            const FrameInputs &frame, const TileJob &job, const ShadeScratch &scratch, const TilePlanes &planes
        ) noexcept = nullptr;
        // Fills in the other planes of the runs raster_blend_tile kept in `arena`, LANES fragments
        // at a time through the code that shades covered pixels, each from its own pixel center and
        // triangle.
        void (*shade_fragments)(
            const FrameInputs &frame, const TileJob &job, const ShadeScratch &scratch, const FragmentArena &arena
        ) noexcept = nullptr;
        // The transparent resolve: composites each pixel's shaded fragments front to back over what
        // shade_tile wrote, in the order of depth, then instance, then primitive, as `mode` says,
        // and writes L and the per-channel T of every pixel of the arena's rows to `planes`, and in
        // the Backdrop mode BackdropDepth and RefractingDepth. Pixels without geometry start at
        // L = 0, T = 1. Returns whether a pixel has a refracting fragment, which only the
        // Backdrop and Refract modes look for.
        bool (*resolve_fragments)(
            const FrameInputs &frame,
            const TileJob &job,
            const FragmentArena &arena,
            const ResolveScratch &scratch,
            const TilePlanes &planes,
            Resolve mode
        ) noexcept = nullptr;
        // Stores the tile's pixels in level 0 of frame.backdrop and their depths: L and T as
        // shade_tile left them, gray with pixels without geometry at L = 0, T = 1 and the depth
        // raster_tile left, or with TransmittanceG set as resolve_fragments left them in the
        // Backdrop mode. In the environment background the environment joins L through T, scaled by
        // Backdrop::environment_scale, and T becomes 0.
        void (*store_backdrop)(const FrameInputs &frame, const TileJob &job, const TilePlanes &planes) noexcept =
            nullptr;
        // Fills rows [first, end) of the backdrop's level `level` from the level below, which must
        // be complete, with the tent kernel (tent_combine). `scratch` has room for the level's
        // width.
        void (*backdrop_mip_rows)(
            const Backdrop &backdrop, uint32_t level, uint32_t first, uint32_t end, const MipScratch &scratch
        ) noexcept = nullptr;
        // Composites the tile's samples from `planes`: the exposure, the tone mapper and the
        // background (the environment's radiance through what T lets through). With TransmittanceG
        // null, T is gray in TransmittanceR and pixels without geometry are empty; with it set,
        // resolve_fragments wrote every pixel. At supersample 1 without FXAA's alpha plane it
        // writes the encoded pixels, or FXAA's encoded words, to frame.output; otherwise it writes
        // each sample's display color, or premultiplied color and coverage, back to the
        // color planes and TransmittanceR for average_tile.
        void (*composite_tile)(const FrameInputs &frame, const TileJob &job, const TilePlanes &planes) noexcept =
            nullptr;
        // Averages the blocks of composite_tile's samples that lie inside the tile into
        // frame.output: the pixels without FXAA, the encoded planes with it. At SEAM_FACTOR it
        // copies the samples of the blocks across the tile's edges to the seam planes.
        void (*average_tile)(const FrameInputs &frame, const TileJob &job, const TilePlanes &planes) noexcept = nullptr;
        // Averages the blocks of seam column `seam`, or seam row with `row`, into the output as
        // average_tile does, from the seam planes every tile's average_tile filled.
        void (*average_seam)(const Output &output, uint32_t seam, bool row) noexcept = nullptr;
        // FXAA of the output tile of TILE_SIZE pixels at (x, y), in output pixels, from the encoded
        // planes every block's average filled, into output.pixels.
        void (*fxaa_tile)(const Output &output, uint32_t x, uint32_t y) noexcept = nullptr;
        // Ambient occlusion, each over the tile's rows inside the frame. The prepass copies the
        // depth raster_tile left in `job` to the depth plane and writes the view-space normal of
        // each covered pixel to the normal plane, from its triangle in `frame` as shading
        // reconstructs it, before normal mapping.
        void (*ao_prepass_tile)(const FrameInputs &frame, const AoFrame &ao, const TileJob &job) noexcept = nullptr;
        // The main pass of the tile's covered pixels into the raw plane, from the depth and normal
        // planes, which every tile's prepass must have filled.
        void (*ao_tile)(const AoFrame &ao, const TileJob &job) noexcept = nullptr;
        // The denoise of the tile's covered pixels from the raw plane and its neighbors up to
        // AO_HALO pixels away, which every tile's main pass must have filled: the final codes,
        // laid out as the tile's targets, into `codes`. `halo` is AO_HALO_FLOATS of scratch.
        // Covered pixels get a final code; other pixels get any value.
        void (*ao_denoise_tile)(const AoFrame &ao, const TileJob &job, float *halo, uint8_t *codes) noexcept = nullptr;
        // Fills the ENCODE_BUCKETS entries of Output::encode_table for this level.
        void (*fill_encode_table)(int32_t *table) noexcept = nullptr;
        // Fills Output::word_rg_table and word_b_table for this level, WORD_RG_TABLE.buckets() and
        // WORD_B_TABLE.buckets() entries.
        void (*fill_word_tables)(int32_t *rg, int32_t *b) noexcept = nullptr;
        // Fills the Solid style's matcap (StylePart::matcap) before its rounding to half
        // precision: texel (i, j), j counted from the top, is studio_terms of matcap_normal at its
        // center seen along -z with the rig in view space (render::STUDIO_KEY, STUDIO_FILL,
        // STUDIO_RIM and up +y) and no occlusion, its x then its y, MATCAP_SIZE squared pairs.
        void (*fill_matcap)(float *texels) noexcept = nullptr;
    };

    // The table of the level Highway picks, which is the best one this CPU runs unless levels.cpp has
    // told Highway otherwise.
    [[nodiscard]] const Kernels *dispatched_kernels();

    // Highway's bits of the levels in this build.
    [[nodiscard]] int64_t compiled_targets() noexcept;
} // namespace render::cpu
