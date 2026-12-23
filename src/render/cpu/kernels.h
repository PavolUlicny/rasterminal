#pragma once

// The table of kernels each CPU ISA level exports. Every entry is compiled for its level, so code
// reaches it only through the table select_kernels (isa.h) chose.

#include "src/math/linalg.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shading.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // The denoise's scratch: the view-space position and raw code of each pixel of a tile and the
    // AO_HALO pixels around it, as four planes of AO_HALO_ROWS rows of AO_HALO_STRIDE floats.
    inline constexpr uint32_t AO_HALO = 2;
    inline constexpr uint32_t AO_HALO_STRIDE = 40;
    inline constexpr uint32_t AO_HALO_ROWS = TILE_SIZE + (2 * AO_HALO);
    inline constexpr size_t AO_HALO_FLOATS = size_t{ 4 } * AO_HALO_STRIDE * AO_HALO_ROWS;
    // The scratch is filled in runs of 8 and holds every column the tile's taps read.
    static_assert(AO_HALO_STRIDE % 8 == 0 && AO_HALO_STRIDE >= TILE_SIZE + (2 * AO_HALO));

    // The shared shading functions, and the polynomial standard functions under them, that the
    // table evaluates for the shared-math test, numbered as
    // src/render/shaders/shared_math_check.slang numbers them.
    enum class SharedFn : uint8_t
    {
        SrgbEncode,
        SrgbDecode,
        TonemapKhronosNeutral,
        TonemapAgx,
        TonemapAces,
        TonemapNone,
        Exp2,
        Log2,
        Pow,
        F0FromIor,
        GgxDistribution,
        SmithVisibility,
        FresnelSchlick,
        AlphaOf,
        BrdfDirect,
        IblRadiance,
        ShIrradiance,
        RangeWindow,
        DecayFalloff,
        AttenuationFalloff,
        SpotCone,
        BrdfDirectSpecular,
        IblRadianceSpecular,
        NormalMapped,
        OcclusionWeight,
        ResolvedOpacity,
        LightmapResult,
        SplitIrradiance,
        ShadowRow,
        ShadowFilter,
        ShadowDepthBias,
        ShadowNormalOffset,
        GroundWeight,
        GroundShadow,
        AoAcos,
        AoFalloff,
        AoHorizon,
        AoStepShare,
        AoSlice,
        AoVisibility,
        AoEdgeWeight,
        AoOctEncode,
        AoOctDecode,
        FxaaLuma,
        FxaaRange,
        FxaaOrientation,
        FxaaSubpixel,
        FxaaOffset,
        EncodeUnorm8Dithered,
        Unorm8Code,
        DitherCode,
        StudioTerms,
        MatcapNormal,
        MatcapUv,
        UvCheckerColor,
        NormalViewColor,
        EdgeDistance,
        LineCoverage,
        ApplyIorToRoughness,
        TransmissionBtdf,
        VolumeAttenuation,
        RefractionDirection,
        TransmissionRay,
        WorldThickness,
        Rgb9e5Pack,
        Rgb9e5Unpack,
        Unorm10x3Pack,
        Unorm10x3Unpack,
        BackdropLod,
        BackdropPosition,
        BackdropBilinear,
        TentCombine,
        DepthGuard,
        DielectricRemainder,
    };

    // Input channels for the widest function, sh_irradiance: nine coefficients and a normal.
    inline constexpr size_t SHARED_INPUTS = 30;

    // Structure of arrays, `count` elements per channel. A function reads its parameters in
    // order from channel 0 on, a vector as one channel per component and an Sh9 as its nine
    // vectors, and writes its result to channel 0, or channels 0 to 2 for a vector. An unsigned
    // parameter arrives as a float holding the integer, and a packed word as two such floats, its
    // low and high 16 bits, as a packed result leaves in channels 0 and 1.
    struct SharedArrays
    {
        std::array<const float *, SHARED_INPUTS> in{};
        std::array<float *, 3> out{};
        size_t count = 0;
    };

    // What the front end's kernels know of the frame.
    struct FrontFrame
    {
        uint32_t width = 0; // render pixels
        uint32_t height = 0;
        uint32_t tiles_x = 0;
        // The guard band in clip space: |x| <= guard_x * w and |y| <= guard_y * w.
        float guard_x = 1.0f;
        float guard_y = 1.0f;
    };

    // How resolve_fragments composites a pixel's fragments. Behind the first refracting fragment
    // of a pixel (src/render/backdrop.h) stands the backdrop, which the first run over a
    // refracting frame's tiles stores and the second run samples.
    enum class Resolve : uint8_t
    {
        // Every fragment as a layer over the opaque result.
        Layers,
        // The first run: the fragments behind the pixel's first refracting one, or all of them
        // without one, over the opaque result, with the depth of the nearest one composited, or
        // else the opaque depth, in TileRadiance::backdrop_depth, and the refracting one's depth,
        // or else 0, in TileRadiance::refracting_depth.
        Backdrop,
        // The second run: the fragments in front of the first refracting one as layers, then that
        // one over ShadeFrame::backdrop; pixels without one as Layers.
        Refract,
    };

    // Vertices transform_triangles keeps for the blocks of one job, a power of two.
    inline constexpr size_t RING_VERTICES = 16384;

    // Triangles [first, end) of one draw instance's primitive for transform_triangles, then
    // setup_triangles.
    struct SetupJob
    {
        const vec3 *positions = nullptr;
        size_t vertex_count = 0; // entries of positions, above every index
        const uint32_t *indices = nullptr;
        // Column-major: column c, row r at 4 c + r.
        std::array<float, 16> clip_from_local{};
        size_t first = 0;
        size_t end = 0;
        uint32_t instance = 0;
        bool cull_back = false;
        bool flip_winding = false;
        bool masked = false; // the records' bin entries carry MASKED_ENTRY
        // ORed into every record's primitive: a blend draw's mode at BLEND_MODE_SHIFT, else 0.
        uint32_t primitive_bits = 0;
        // RING_VERTICES entries each, which transform_triangles fills in a form only
        // setup_triangles reads. Vertex v is at v % RING_VERTICES while ring_first <= v <=
        // ring_last, which carries over from one block to the next of the same job. A block whose
        // indices span RING_VERTICES or more has its corners transformed one by one instead,
        // corner k of triangle t at 3 (t - corner_base) + k, which empties the ring.
        int32_t *x = nullptr;
        int32_t *y = nullptr;
        float *depth = nullptr;
        size_t ring_first = 1; // empty while above ring_last
        size_t ring_last = 0;
        size_t corner_base = 0;
        bool per_corner = false;
    };

    // One front-end chunk's records so far, in storage the caller owns and grows between calls.
    // `order` lists every record once as its bin entry, in submission order, and has room for
    // both capacities together.
    struct SetupBins
    {
        TriangleSetup *triangles = nullptr;
        CompactRecord *compact = nullptr;
        uint32_t *order = nullptr;
        uint32_t *tile_counts = nullptr; // the entries of tile t at t + 1
        size_t triangle_capacity = 0;
        size_t compact_capacity = 0;
        size_t triangle_count = 0;
        size_t compact_count = 0;
    };

    // A triangle clipped against the near plane and the guard band becomes a fan of at most this
    // many triangles, so setup_triangles goes on only while `triangles` has room for MAX_FAN and
    // `compact` for one.
    inline constexpr size_t MAX_FAN = 6;

    // What bin_elements writes for an element whose tiles fit a square of two by two: the tile
    // index of the top-left one, with REACH_WIDE for the tile right of it as well, REACH_TALL for
    // the tile below it, and both for those two and the one below right. REACH_NONE for an element
    // that reaches no tile, REACH_OTHER for one the caller bins.
    inline constexpr uint32_t REACH_WIDE = 1U << 30U;
    inline constexpr uint32_t REACH_TALL = 1U << 31U;
    inline constexpr uint32_t REACH_TILE = REACH_WIDE - 1;
    inline constexpr uint32_t REACH_NONE = 0xFFFFFFFFU;
    inline constexpr uint32_t REACH_OTHER = 0xFFFFFFFEU;

    // Elements [first, end) of one instance of a point, line or Wireframe draw (ElementDraw) for
    // bin_elements.
    struct ElementJob
    {
        ElementKind kind = ElementKind::CirclePoints;
        const vec3 *positions = nullptr;
        const uint32_t *indices = nullptr;
        const uint8_t *edge_masks = nullptr;
        // Column-major: column c, row r at 4 c + r.
        std::array<float, 16> clip_from_local{};
        size_t first = 0;
        size_t end = 0;
        // Render pixels on each axis past a point's center or a segment's ends: the element's
        // tiles hold every pixel center within it.
        float reach = 0.0f;
        uint32_t *tile_counts = nullptr; // the entries of tile t at t + 1
        uint32_t *reached = nullptr;     // end - first entries
    };

    struct Kernels
    {
        Level level = Level::Baseline;
        // Evaluate a shared function on every element: one at a time through the scalar
        // compilation of the shared math, or eight at a time through the 8-wide one.
        void(RASTERMINAL_KERNEL_CALL *shared_scalar)(SharedFn fn, const SharedArrays &arrays) noexcept = nullptr;
        void(RASTERMINAL_KERNEL_CALL *shared_wide)(SharedFn fn, const SharedArrays &arrays) noexcept = nullptr;
        // Transforms the vertices the job's triangles use to clip space, then projects and snaps
        // those inside the near plane and the guard band: the indices from the lowest to the
        // highest the triangles name that the ring does not hold yet, or, when they span the
        // ring, every corner on its own. Updates the job's ring, corner_base and per_corner.
        // The job holds at most RING_VERTICES / 3 triangles.
        void(RASTERMINAL_KERNEL_CALL *transform_triangles)(const FrontFrame &frame, SetupJob &job) noexcept = nullptr;
        // Sets up the job's triangles 8 at a time in submission order and appends what reaches a
        // pixel center to `bins`: a CompactRecord for a triangle whose bounds hold one center, a
        // TriangleSetup for every other one or for each piece of a clipped one. Back faces where
        // cull_back, triangles outside the frustum, of zero area after snapping or with no pixel
        // center in their bounds add nothing. Returns the first triangle it did not set up, which
        // is before `end` only when `bins` ran out of room (MAX_FAN).
        size_t(RASTERMINAL_KERNEL_CALL *setup_triangles)(
            const FrontFrame &frame, const SetupJob &job, SetupBins &bins
        ) noexcept = nullptr;
        // Projects the job's elements 8 at a time and writes each one's REACH code to
        // reached[e - first], counting those that reach a square of tiles into tile_counts. An
        // undrawn Wireframe edge and an element outside every tile reach none; a point near or
        // past the depth range's ends or behind the eye, a segment that crosses the near plane or
        // the guard band, an element whose tiles do not fit the square and one whose projection
        // is not finite are the caller's.
        void(RASTERMINAL_KERNEL_CALL *bin_elements)(const FrontFrame &frame, const ElementJob &job) noexcept = nullptr;
        // Clears the job's depth and instance targets, then draws its binned records into them in
        // submission order. A masked record writes only the pixels that pass the depth test and
        // whose resolved opacity reaches the material's cutoff, reconstructed and sampled from
        // `job.shade` as shade_tile would.
        void(RASTERMINAL_KERNEL_CALL *raster_tile)(const TileJob &job) noexcept = nullptr;
        // raster_tile for a shadow map: clears the job's depth target and draws the depth of its
        // records alone, with the same coverage, depth and masked test. The id targets are unused.
        void(RASTERMINAL_KERNEL_CALL *raster_depth_tile)(const TileJob &job) noexcept = nullptr;
        // Draws the job's blend records against the depth raster_tile left in `job`, which it
        // only reads: each pixel a record covers in front of it becomes a Fragment in `arena` in
        // bin order, without color. Sets arena.count to the fragments found and stores those that
        // fit.
        void(RASTERMINAL_KERNEL_CALL *raster_blend_tile)(const TileJob &job, FragmentArena &arena) noexcept = nullptr;
        // Shades the tile's covered pixels from the visibility targets raster_tile left in `job`
        // and writes the HDR radiance L, clamped to [0, 65504], and the gray transmittance T (0
        // covered, 1 empty) of every pixel of the tile to radiance.r, g, b and tr. Each pixel
        // depends only on its own id, so the image does not depend on how tiles are split between
        // threads. 32-bit clang-cl compiles these objects with __vectorcall as the default, so the
        // kernels call no function defined elsewhere: `frame` holds everything they read,
        // prepared outside them (shade_inputs.h).
        void(RASTERMINAL_KERNEL_CALL *shade_tile)(
            const ShadeFrame &frame, const TileJob &job, const TileRadiance &radiance
        ) noexcept = nullptr;
        // Fills in the color of the arena's first arena.count fragments, which raster_blend_tile
        // left, eight at a time through the code that shades covered pixels, each from its own
        // pixel center and triangle.
        void(RASTERMINAL_KERNEL_CALL *shade_fragments)(
            const ShadeFrame &frame, const TileJob &job, FragmentArena &arena
        ) noexcept = nullptr;
        // The transparent resolve: composites each pixel's shaded fragments front to back over what
        // shade_tile wrote, in the order of depth, then instance, then primitive, as `mode` says,
        // and writes L and the per-channel T of every pixel of the arena's rows to `radiance`, whose
        // tg and tb are set, and in the Backdrop mode its backdrop_depth and refracting_depth. Pixels without geometry
        // start at L = 0, T = 1. Returns whether a pixel has a refracting fragment, which only the
        // Backdrop and Refract modes look for.
        bool(RASTERMINAL_KERNEL_CALL *resolve_fragments)(
            const ShadeFrame &frame,
            const TileJob &job,
            const FragmentArena &arena,
            const TileRadiance &radiance,
            Resolve mode
        ) noexcept = nullptr;
        // Stores the tile's pixels in level 0 of frame.backdrop and their depths: L and T as
        // shade_tile left them, gray with pixels without geometry at L = 0, T = 1 and the depth
        // raster_tile left, or with radiance.tg set as resolve_fragments left them in the Backdrop
        // mode. In the environment background the environment joins L through T, scaled by
        // Backdrop::environment_scale, and T becomes 0.
        void(RASTERMINAL_KERNEL_CALL *store_backdrop)(
            const ShadeFrame &frame, const TileJob &job, const TileRadiance &radiance
        ) noexcept = nullptr;
        // Fills rows [first, end) of the backdrop's level `level` from the level below, which must
        // be complete, with the tent kernel (tent_downsample_row).
        void(RASTERMINAL_KERNEL_CALL *backdrop_mip_rows)(
            const Backdrop &backdrop, uint32_t level, uint32_t first, uint32_t end
        ) noexcept = nullptr;
        // Composites the tile's samples from `radiance`: the exposure, the tone mapper and the
        // background (the environment's radiance through what T lets through). With radiance.tg
        // null, T is gray in tr and pixels without geometry are empty; with it set,
        // resolve_fragments wrote every pixel. At supersample 1 without FXAA's alpha plane it
        // writes the encoded pixels, or FXAA's encoded words, to frame.output; otherwise it writes
        // each sample's display color, or premultiplied color and coverage, back to radiance.r, g,
        // b and tr for average_tile.
        void(RASTERMINAL_KERNEL_CALL *composite_tile)(
            const ShadeFrame &frame, const TileJob &job, const TileRadiance &radiance
        ) noexcept = nullptr;
        // Averages the blocks of composite_tile's samples that lie inside the tile into
        // frame.output: the pixels without FXAA, the encoded planes with it. At SEAM_FACTOR it
        // copies the samples of the blocks across the tile's edges to the seam planes.
        void(RASTERMINAL_KERNEL_CALL *average_tile)(
            const ShadeFrame &frame, const TileJob &job, const TileRadiance &samples
        ) noexcept = nullptr;
        // Averages the blocks of seam column `seam`, or seam row with `row`, into the output as
        // average_tile does, from the seam planes every tile's average_tile filled.
        void(RASTERMINAL_KERNEL_CALL *average_seam)(const Output &output, uint32_t seam, bool row) noexcept = nullptr;
        // FXAA of the output tile of TILE_SIZE pixels at (x, y), in output pixels, from the encoded
        // planes every block's average filled, into output.pixels.
        void(RASTERMINAL_KERNEL_CALL *fxaa_tile)(const Output &output, uint32_t x, uint32_t y) noexcept = nullptr;
        // Ambient occlusion, each over the tile's rows inside the frame. The prepass copies the
        // depth raster_tile left in `job` to the depth plane and writes the view-space normal of
        // each covered pixel to the normal plane, from its triangle in `frame` as shading
        // reconstructs it, before normal mapping.
        void(RASTERMINAL_KERNEL_CALL *ao_prepass_tile)(
            const ShadeFrame &frame, const AoFrame &ao, const TileJob &job
        ) noexcept = nullptr;
        // The main pass of the tile's covered pixels into the raw plane, from the depth and normal
        // planes, which every tile's prepass must have filled.
        void(RASTERMINAL_KERNEL_CALL *ao_tile)(const AoFrame &ao, const TileJob &job) noexcept = nullptr;
        // The denoise of the tile's covered pixels from the raw plane and its neighbors up to
        // AO_HALO pixels away, which every tile's main pass must have filled: the final codes,
        // laid out as the tile's targets, into `codes`. `halo` is AO_HALO_FLOATS of scratch.
        // Covered pixels get a final code; other pixels get any value.
        void(RASTERMINAL_KERNEL_CALL *ao_denoise_tile)(
            const AoFrame &ao, const TileJob &job, float *halo, uint8_t *codes
        ) noexcept = nullptr;
        // Fills the ENCODE_BUCKETS entries of Output::encode_table for this level.
        void(RASTERMINAL_KERNEL_CALL *fill_encode_table)(int32_t *table) noexcept = nullptr;
        // Fills Output::word_rg_table and word_b_table for this level, WORD_RG_TABLE.buckets() and
        // WORD_B_TABLE.buckets() entries.
        void(RASTERMINAL_KERNEL_CALL *fill_word_tables)(int32_t *rg, int32_t *b) noexcept = nullptr;
        // Fills the Solid style's matcap (ShadeFrame::matcap) before its rounding to half
        // precision: texel (i, j), j counted from the top, is studio_terms of matcap_normal at its
        // center seen along -z with the rig in view space (render::STUDIO_KEY, STUDIO_FILL,
        // STUDIO_RIM and up +y) and no occlusion, its x then its y, MATCAP_SIZE squared pairs.
        void(RASTERMINAL_KERNEL_CALL *fill_matcap)(float *texels) noexcept = nullptr;
        // Evaluates the environment lookups the kernels use on `arrays` (EnvironmentProbe), for
        // the tests.
        void(RASTERMINAL_KERNEL_CALL *environment_probe)(
            const ShadeEnvironment &environment, EnvironmentProbe probe, const SharedArrays &arrays
        ) noexcept = nullptr;
        // Samples `texture` as a material slot does, through the sRGB table `srgb` unless it is
        // null, at the coordinates in channels 0 to 5 of `arrays` (s, t, ds/dx, dt/dx, ds/dy and
        // dt/dy), and writes R, G and B to its channels 0 to 2, for the tests.
        void(RASTERMINAL_KERNEL_CALL *texture_probe)(
            const ShadeTexture &texture, const float *srgb, const SharedArrays &arrays
        ) noexcept = nullptr;
        // The filtered visibility shading reads from `frame.shadow_maps[map]` at the receivers in
        // `arrays`: the camera-relative position in channels 0 to 2, the normal before normal
        // mapping in 3 to 5 and the unit direction toward the light in 6 to 8, written to channel
        // 0, for the tests.
        void(RASTERMINAL_KERNEL_CALL *shadow_probe)(
            const ShadeFrame &frame, uint32_t map, const SharedArrays &arrays
        ) noexcept = nullptr;
    };

    // One table per level, defined by that level's kernels_isa.cpp; only the compiled levels exist.
    namespace baseline
    {
        extern const Kernels kernels;
    }
    namespace avx2
    {
        extern const Kernels kernels;
    }
    namespace neon
    {
        extern const Kernels kernels;
    }
    namespace native
    {
        extern const Kernels kernels;
    }
} // namespace render::cpu
