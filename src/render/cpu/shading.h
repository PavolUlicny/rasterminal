#pragma once

// What the CPU shading and composite kernels read: plain arrays and records that shade_inputs.cpp
// builds at upload (textures, materials, environments) and per frame (instances, lights), outside
// the per-ISA objects, so the kernels only read memory. Pointers stay valid until the next upload
// or frame that rebuilds them.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backdrop.h"
#include "src/render/background.h"
#include "src/render/cpu/raster.h"
#include "src/scene/types.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // A 16384 texel image has 15 levels.
    inline constexpr uint32_t MAX_TEXTURE_LEVELS = 16;

    // An image read through a sampler. `words` holds every level's texels as 32-bit words, level
    // 0 first: one word per texel for RGBA8 (R in the low byte), two for RGBA16 and RGBA16F (R in
    // the low half of the first, B in the low half of the second), four for RGBA32F. Only RGBA8
    // has one more word after the last texel, for the sampler's paired read of a texel and its
    // right neighbor, which may touch that word but never samples it. Word indices stay below
    // 2^31.
    struct ShadeTexture
    {
        const int32_t *words = nullptr;
        prep::TexelFormat format = prep::TexelFormat::RGBA8;
        prep::Filter mag = prep::Filter::Linear;
        prep::Filter min = prep::Filter::Linear;
        prep::Filter mip = prep::Filter::Linear;
        prep::Wrap wrap_u = prep::Wrap::Repeat;
        prep::Wrap wrap_v = prep::Wrap::Repeat;
        float anisotropy = 1.0f; // the sampler's maximum ratio; 1 turns it off
        int32_t level_count = 0;
        int32_t width[MAX_TEXTURE_LEVELS] = {};
        int32_t height[MAX_TEXTURE_LEVELS] = {};
        int32_t first_texel[MAX_TEXTURE_LEVELS] = {}; // where each level starts, in texels
    };

    // An sRGB encode to integer codes as a lookup that gives the code of the level's own formula for
    // every float. A display value clamps to [floor, 1], below which every code is 0, and its bits
    // less floor's pick a bucket by their upper bits and an offset by the low `bucket_bits`. Entry
    // b holds the code at the bucket's start shifted left by CODE_SHIFT and, below that, the offset
    // of the first value one code higher, or 2^bucket_bits when the bucket has none: buckets are
    // narrow enough to hold at most one boundary. The last bucket holds 1 alone.
    struct CodeTable
    {
        float floor; // a power of two
        uint32_t bucket_bits;

        [[nodiscard]] constexpr size_t buckets() const noexcept
        {
            return ((std::bit_cast<uint32_t>(1.0f) - std::bit_cast<uint32_t>(floor)) >> bucket_bits) + 1;
        }
    };
    inline constexpr uint32_t CODE_SHIFT = 17;

    // The composite's 8-bit encode_unorm8 (Kernels::fill_encode_table): 13 binades of 128 buckets.
    inline constexpr CodeTable ENCODE_TABLE = { .floor = 0x1p-13f, .bucket_bits = 16 };
    inline constexpr float ENCODE_FLOOR = ENCODE_TABLE.floor;
    inline constexpr size_t ENCODE_BUCKETS = ENCODE_TABLE.buckets();
    // The fields of FXAA's encoded word (Output::encoded; Kernels::fill_word_tables), each
    // floor(srgb_encode(saturate(x)) * top + 0.5): the 11-bit red and green with top 2047 in 16
    // binades of 1024 buckets, the 10-bit blue with top 1023 in 15 binades of 512. Each floor lies
    // below its field's first boundary.
    inline constexpr CodeTable WORD_RG_TABLE = { .floor = 0x1p-16f, .bucket_bits = 13 };
    inline constexpr CodeTable WORD_B_TABLE = { .floor = 0x1p-15f, .bucket_bits = 14 };
    // A word table entry with WORD_EXACT marks a bucket that one step cannot describe, because the
    // level's srgb_encode puts a code out of order next to a boundary; the encode takes its lanes'
    // codes from the formula.
    inline constexpr int32_t WORD_EXACT = 0x10000;
    static_assert(WORD_RG_TABLE.bucket_bits < 16 && WORD_B_TABLE.bucket_bits < 16);
    static_assert(ENCODE_BUCKETS == (13 * 128) + 1 && WORD_RG_TABLE.buckets() == (16 * 1024) + 1);

    // The blue-noise texture dithering reads, NOISE_SIZE texels square, repeated across the output
    // image from its top-left pixel.
    inline constexpr uint32_t NOISE_SIZE = 64;

    // The largest supersample factor (render pixels per output pixel along each axis).
    inline constexpr uint32_t MAX_SUPERSAMPLE = 4;
    // Factors 1, 2 and 4 tile the render tiles with whole blocks. Factor 3 does not: a tile edge
    // at render x = TILE_SIZE k is a block edge only where k is a multiple of 3, so the blocks
    // across the other edges are averaged from seam planes once every tile is done.
    inline constexpr uint32_t SEAM_FACTOR = 3;
    static_assert(TILE_SIZE % 4 == 0 && TILE_SIZE % SEAM_FACTOR != 0);
    // The samples of one seam block.
    inline constexpr uint32_t SEAM_SAMPLES = SEAM_FACTOR * SEAM_FACTOR;

    // The seams among the edges between `tiles` tiles in a row or column.
    constexpr uint32_t seam_count(uint32_t tiles) noexcept
    {
        return tiles <= 1 ? 0 : tiles - 1 - ((tiles - 1) / SEAM_FACTOR);
    }

    // The seam at the tile edge at render coordinate TILE_SIZE `edge`, which must not be a
    // multiple of SEAM_FACTOR, and the edge of a seam.
    constexpr uint32_t seam_of_edge(uint32_t edge) noexcept
    {
        return edge - (edge / SEAM_FACTOR) - 1;
    }
    constexpr uint32_t edge_of_seam(uint32_t seam) noexcept
    {
        return seam + (seam / (SEAM_FACTOR - 1)) + 1;
    }

    // Where the composite's samples end up: the render is `supersample` times the output per axis,
    // and each output pixel averages its block of supersample x supersample render samples.
    struct Output
    {
        uint32_t supersample = 1;
        uint32_t width = 0; // output pixels
        uint32_t height = 0;
        uint8_t *pixels = nullptr; // RGBA8 rows, sRGB-encoded, straight alpha
        size_t stride = 0;
        const int32_t *encode_table = nullptr; // ENCODE_BUCKETS entries
        // Look::dither: the noise texels, row-major, each one word with R in the low byte and A
        // in the high one; null leaves the output undithered.
        const int32_t *noise = nullptr;
        // The composite's samples are premultiplied color and coverage rather than display color.
        bool transparent = false;
        // With FXAA, the average (or at supersample 1 without `alpha`, the composite) writes each
        // output pixel's encoded color here (r in bits 0 to 10, g in 11 to 21 and b in 22 to 31,
        // as floor(e * 2047 + 0.5) and floor(e * 1023 + 0.5)), rows of `width`, and with a
        // transparent background its final alpha code to `alpha`; FXAA reads them and writes
        // `pixels`. Null without FXAA, as are the tables of the word's fields (WORD_RG_TABLE and
        // WORD_B_TABLE).
        int32_t *encoded = nullptr;
        uint8_t *alpha = nullptr;
        const int32_t *word_rg_table = nullptr;
        const int32_t *word_b_table = nullptr;
        // At SEAM_FACTOR, the samples of the blocks that straddle a tile edge, laid out so that a
        // tile writes its share of a seam as one run per channel. Seam column s holds channels * 9
        // * height floats from seam_columns + s times that many, seam row s as many with `width`
        // from seam_rows. Of a seam's blocks, near = (TILE_SIZE edge_of_seam(s)) % SEAM_FACTOR
        // render columns (rows) lie before its edge: one plane of those per channel c (r, g, b,
        // then alpha when transparent), then one of the rest per channel. A column's plane holds
        // its render columns for one render row after another, a row's plane its render rows of
        // the render width. Blocks on both a seam column and a seam row are in the columns. Null at
        // other factors.
        float *seam_columns = nullptr;
        float *seam_rows = nullptr;
    };

    // The core material slots in the order ShadeMaterial::slots and ShadeInstance::uvs list them.
    enum class CoreSlot : uint8_t
    {
        BaseColor,
        Metallic,
        Roughness,
        Emissive,
        Normal,
        Occlusion,
        Specular,
        Glossiness,
    };
    inline constexpr size_t CORE_SLOTS = 8;

    // The texture slots of the shading layers' parameter blocks (prep::LAYERS), which follow the
    // core slots in ShadeMaterial::slots and ShadeInstance::uvs.
    enum class LayerSlot : uint8_t
    {
        Lightmap,
        Transmission,
        Thickness,
    };
    inline constexpr size_t LAYER_SLOTS = 3;
    inline constexpr size_t TEXTURE_SLOTS = CORE_SLOTS + LAYER_SLOTS;

    constexpr size_t slot_index(CoreSlot slot)
    {
        return static_cast<size_t>(slot);
    }

    constexpr size_t slot_index(LayerSlot slot)
    {
        return CORE_SLOTS + static_cast<size_t>(slot);
    }

    struct ShadeSlot
    {
        const ShadeTexture *texture = nullptr;                       // null when the slot has no texture
        float transform[6] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f }; // prep::TextureSlot::transform
        prep::Channel channel = prep::Channel::R;                    // scalar slots
        uint32_t uv_set = 0;                                         // prep::TextureSlot::uv_set
        float scale = 1.0f;                                          // the normal scale or the occlusion strength
    };

    // prep::Material as the kernels read it.
    struct ShadeMaterial
    {
        float base_color[3] = { 1.0f, 1.0f, 1.0f }; // linear; the diffuse color of specular-glossiness
        float metallic = 0.0f;
        float roughness = 1.0f; // 1 - glossiness for specular-glossiness
        float ior = 1.5f;
        float emissive[3] = {};                   // linear, strength applied
        float specular[3] = { 1.0f, 1.0f, 1.0f }; // F0 of specular-glossiness
        ShadeSlot slots[TEXTURE_SLOTS];
        uint32_t textured_slots = 0; // a bit at slot_index for each slot with a texture
        // Opacity (prep::Material): the factor times the source's channel, and the cutoff masked
        // draws keep pixels at or above. The opacity slot holds the source prep chose, the base
        // color texture with channel A or the opacity texture, and no texture for the factor alone.
        float opacity = 1.0f;
        float alpha_cutoff = 0.5f;
        ShadeSlot opacity_slot;
        uint32_t layer_mask = 0; // prep::Material::layer_mask
        // The transmission and volume layers' values, which their slots' channels scale: the
        // transmission factor, the thickness in mesh units, the attenuation distance in world units
        // (0 for infinity) and the attenuation color.
        float transmission = 0.0f;
        float thickness = 0.0f;
        float attenuation_distance = 0.0f;
        float attenuation_color[3] = { 1.0f, 1.0f, 1.0f };
        // Under prep::BlendMode::Transmission, how the material covers (prep::Material::coverage);
        // Opaque under the other modes.
        prep::AlphaClass coverage = prep::AlphaClass::Opaque;
        bool unlit = false;
        bool specular_glossiness = false;
        // The metallic and roughness slots read the same texels (a packed map): one sample
        // serves both.
        bool packed_metallic_roughness = false;
        // The occlusion slot reads those packed texels too (an occlusion-roughness-metallic map).
        bool packed_occlusion = false;
        // The specular slot's sRGB sample holds the glossiness in its alpha, which sRGB views
        // leave linear: one sample serves both.
        bool packed_specular_glossiness = false;
    };

    // One draw-instance of the frame (id x), for the reconstruction of its triangles.
    struct ShadeInstance
    {
        const vec3 *positions = nullptr; // null: the instance draws nothing
        const vec3 *normals = nullptr;   // null: the geometric normal
        const prep::Color16 *colors = nullptr;
        // Null unless the material has a normal map and the primitive tangents.
        const vec4 *tangents = nullptr;
        const uint32_t *indices = nullptr;
        // Per texture slot, its UV set's stream; null when the slot has no texture or the
        // primitive lacks the set.
        const vec2 *uvs[TEXTURE_SLOTS] = {};
        const vec2 *opacity_uvs = nullptr; // the same for the material's opacity slot
        const ShadeMaterial *material = nullptr;
        // Local to camera-relative world: a row-major 3x4 (frame::InstanceTransform).
        float rows[3][4] = {};
        // The cofactor matrix of the upper 3x3, row-major: normals transform by it.
        float normal_rows[3][3] = {};
        float determinant_sign = 1.0f; // of the upper 3x3, -1 for a mirroring transform
        // Local to clip space, row-major 4x4 (rows x, y, z, w; only points and lines read z).
        float clip_rows[4][4] = {};
        // The primitive's prep::PreparedPrimitive::edge_masks, one per triangle; null when it has
        // none, which draws no edges.
        const uint8_t *edge_masks = nullptr;
        // -1 when the draw's frame::Draw::flip_winding is set: the authored front then winds
        // clockwise on screen.
        float winding = 1.0f;
        // UV set 0, the UV checker's coordinates; null when the primitive lacks it.
        const vec2 *uv0 = nullptr;
        // Points and lines: `indices` holds segment pairs, or nothing for points, and `half` is half
        // a point's side or a line's width in render pixels.
        ElementKind element = ElementKind::Triangles;
        float half = 0.5f;
    };

    struct ShadeLight
    {
        frame::LightType type = frame::LightType::Point;
        float radiance[3] = {};
        float position[3] = {};  // camera-relative world
        float direction[3] = {}; // unit, the way the light travels
        float range = 0.0f;      // 0 for unbounded
        uint32_t decay = 0;      // scene::LightDecay
        bool has_attenuation = false;
        float attenuation[3] = {};
        float cos_inner = 1.0f;
        float cos_outer = 1.0f;
        uint32_t shadow_map = scene::NONE; // ShadeFrame::shadow_maps
    };

    // A shadow map as the shading lookup reads it. Each face holds size x size reverse-Z depths in
    // tiles of 32 x 32 texels, the tiles row-major and each tile's texels row-major, as the tile
    // raster writes them; texel (x, y) covers the map pixel center (x + 0.5, y + 0.5) with row 0 at
    // NDC y = +1. Faces follow frame::ShadowMap's order.
    struct ShadeShadowMap
    {
        const float *depth = nullptr;
        frame::ShadowMapKind kind = frame::ShadowMapKind::Orthographic;
        int32_t size = 0;             // a multiple of 32
        uint32_t light = scene::NONE; // ShadeFrame::lights, NONE for the derived environment light
        // Per face, anchor-relative position to clip space, row-major: row r, column c of face f at
        // 16 f + 4 r + c.
        float matrix[6 * 16] = {};
        // Per face, 2 / (size * length of row 0's xyz): the world width of one texel at clip w 1.
        float texel_scale[6] = {};
        float light_anchor[3] = {}; // perspective and cube maps: the light's position, anchor-relative
        float travel[3] = {};       // orthographic maps: the way the light travels, unit
    };

    // A prepared environment converted for the kernels.
    struct ShadeEnvironment
    {
        // The specular cube in float RGB triples, each level's six faces with a one-texel border
        // (face size + 2 square, the cube's texel (x, y) at (x + 1, y + 1)) that holds the
        // neighbor faces' texels and, at corners, the mean of the three texels meeting there, so
        // bilinear reads cross edges as Vulkan's seamless cube sampling does.
        const float *cube = nullptr;
        int32_t cube_levels = 0;
        int32_t cube_size[MAX_TEXTURE_LEVELS] = {}; // without the border
        int32_t cube_first[MAX_TEXTURE_LEVELS] = {};
        // The prepared RGBA16F background, read in place as 4-byte words, two per texel, rows top
        // first; null for an EXT_lights_image_based environment.
        const int32_t *equirect = nullptr;
        int32_t equirect_width = 0;
        int32_t equirect_height = 0;
        float sh[9][3] = {};      // prep::Environment::irradiance
        float ambient[9][3] = {}; // prep::Environment::ambient
    };

    // How shade_tile and shade_fragments shade surfaces, each a compiled variant.
    enum class ShadeStyle : uint8_t
    {
        Pbr,
        SolidStudio,
        SolidMatcap,
        Unlit,
    };

    // The refraction backdrop of a frame whose transmission fragments refract
    // (src/render/backdrop.h): what lies behind each render pixel's first refracting fragment, as
    // a mip chain, with the device depth of its nearest content.
    struct Backdrop
    {
        // Every level's texels, two words each, as `levels` places them.
        uint32_t *texels = nullptr;
        // One depth per render pixel in rows of depth_stride, 0 for far.
        float *depth = nullptr;
        // The depth of each render pixel's refracting fragment in rows of depth_stride, 0 where none
        // refracts. The second run rasters only the blend fragments from there forward.
        float *refracting_depth = nullptr;
        uint32_t depth_stride = 0;
        std::array<BackdropLevel, BACKDROP_MAX_LEVELS> levels{};
        BackdropGuard guard;
        float width_scale = 0.0f; // backdrop_lod's
        uint32_t r_min = 256;     // the smallest blur code that refracts by blur alone
        uint32_t chain_top = 0;   // the full chain's last level, to which backdrop_lod clamps
        uint32_t built_top = 0;   // the last level built, to which sampling clamps
        // Background::scale without the exposure: the backdrop holds unexposed radiance, which the
        // composite exposes.
        float environment_scale = 0.0f;
    };

    // One frame's shading and composite inputs.
    struct ShadeFrame
    {
        const ShadeInstance *instances = nullptr; // by draw-instance index
        const ShadeLight *lights = nullptr;
        size_t light_count = 0;
        // The layers of the materials the frame shades, a prep::Material::layer_mask.
        uint32_t layer_mask = 0;
        const ShadeEnvironment *environment = nullptr; // the look's, or null
        float environment_intensity = 1.0f;            // the look's times the environment's
        float environment_rows[3][3] = {};             // world to environment, row-major
        // Surfaces take image-based light only when the environment has a specular cube and the
        // scene a BRDF table, as on the GPU.
        bool image_light = false;
        // The split-sum table: (scale, bias) pairs, N.V along a row, roughness down the rows.
        const float *brdf_table = nullptr;
        int32_t brdf_size = 0;
        const float *srgb_table = nullptr; // linear values of the 256 8-bit sRGB codes
        bool orthographic = false;
        // The view's axes in world space: backward, which orthographic views shade along, right
        // and up.
        float toward_eye[3] = { 0.0f, 0.0f, 1.0f };
        float view_right[3] = { 1.0f, 0.0f, 0.0f };
        float view_up[3] = { 0.0f, 1.0f, 0.0f };
        // Sphere points: the clip z and w of a unit step toward the eye, and the world size of one
        // render pixel at clip w 1.
        float toward_eye_z = 0.0f;
        float toward_eye_w = 0.0f;
        float pixel_world = 0.0f;
        // Render pixel to NDC: x' = (x + 0.5) * ndc_x - 1, y' = 1 - (y + 0.5) * ndc_y.
        float ndc_x = 0.0f;
        float ndc_y = 0.0f;
        // Rows x, y and w of projection times view for camera-relative points, row-major.
        float clip_rows[3][4] = {};
        ShadeStyle style = ShadeStyle::Pbr;
        // The overlay: display colors over the composite, which tiles keep in
        // TileRadiance::overlay. A frame has one when an inspection view, the back-face highlight
        // or edges are on, or in the Wireframe style. A view replaces the shading of triangle
        // pixels, whatever the style.
        bool overlay = false;
        // The Wireframe style: no surfaces, and TileJob::wire_chunks' lines composited into the
        // overlay in `wire_color`, a linear display value.
        bool wire = false;
        float wire_color[3] = {};
        frame::Inspect inspect = frame::Inspect::None;
        bool highlight = false;
        bool edges = false;
        float edge_color[3] = {};     // linear display value
        float edge_half_width = 0.5f; // render pixels: half the look's line width times the factor
        // Surfaces take their triangle's geometric normal.
        bool flat_shading = false;
        // The Solid style's albedo is the material's base color factor.
        bool material_colors = false;
        // The Solid style: render::studio_rig's key, fill and rim directions and up, the
        // camera-relative world to view space rotation (row-major), and per draw-instance its
        // albedo as three floats, which only Solid frames set.
        float rig[4][3] = {};
        float view_rows[3][3] = {};
        const float *solid_colors = nullptr;
        // Solid matcap: render::MATCAP_SIZE rows of as many (x, y) texel pairs, the top row first,
        // rounded to half precision.
        const float *matcap = nullptr;
        // Shadows: the frame's maps, frame::FrameDesc::eye_from_anchor, and the map of the derived
        // environment light, which splits the diffuse environment term.
        const ShadeShadowMap *shadow_maps = nullptr;
        size_t shadow_map_count = 0;
        float eye_from_anchor[3] = {};
        uint32_t derived_map = scene::NONE;
        // The ground catcher's triangles, GROUND_INSTANCE's, with its corners as positions, the
        // identity transform and no material; null when the ground is off.
        const ShadeInstance *ground = nullptr;

        // The backdrop of a frame whose transmission fragments refract; null in other frames, which
        // composite every fragment as a layer.
        const Backdrop *backdrop = nullptr;

        // Composite.
        Background background;
        float exposure = 1.0f; // 2^EV
        uint32_t width = 0;    // render pixels
        uint32_t height = 0;
        Output output;
    };

    // A tile's HDR radiance and transmittance between shading and composite, float32 planes of
    // TILE_PIXELS row-major with a stride of TILE_SIZE. The transmittance is per channel in tr, tg
    // and tb for tiles with transparent fragments. Other tiles leave tg and tb null and keep the
    // gray T of opaque shading in tr alone, which spares the planes and their traffic in scenes
    // without blend draws.
    struct TileRadiance
    {
        float *r = nullptr;
        float *g = nullptr;
        float *b = nullptr;
        float *tr = nullptr;
        float *tg = nullptr;
        float *tb = nullptr;
        // In frames with an overlay, four more planes: its premultiplied r, g and b, then its
        // coverage, linear display values. Null otherwise.
        float *overlay = nullptr;
        // In the backdrop resolve (Resolve::Backdrop), the device depth of the backdrop's nearest
        // content at each pixel, and of its refracting fragment (0 for none). Null otherwise.
        float *backdrop_depth = nullptr;
        float *refracting_depth = nullptr;
    };

    // The AO planes hold full rows of tiles, with AO_MARGIN columns on both sides that never hold a
    // surface, so the denoiser reads its 5 x 5 neighbors without a column check.
    inline constexpr uint32_t AO_MARGIN = 8;
    // The most slices the AO kernels walk.
    inline constexpr uint32_t AO_MAX_SLICES = 4;

    // What the AO kernels read and write in one frame. MSVC warns that the tables' alignment for
    // vector loads pads the struct, which costs nothing here.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
    struct AoFrame
    {
        // Full-frame planes, render pixel (x, y) at y * stride + AO_MARGIN + x: the reverse-Z
        // depth of the visibility raster (0 where nothing is drawn), the view-space normal as
        // ao_oct_encode's two int16 (x in the low half), and the main pass's 8-bit visibility.
        float *depth = nullptr;
        uint32_t *normal = nullptr;
        uint8_t *raw = nullptr;
        size_t stride = 0;
        uint32_t width = 0; // render pixels
        uint32_t height = 0;
        float ndc_x = 0.0f; // as ShadeFrame
        float ndc_y = 0.0f;
        float view_rows[3][3] = {};          // camera-relative world to view space, row-major
        float inverse_projection[4][4] = {}; // row-major
        float projection_x = 1.0f;           // the projection's x scale, P[0][0]
        float radius = 0.0f;                 // frame::FrameDesc::ao_radius
        bool orthographic = false;
        uint32_t slices = 0; // at most AO_MAX_SLICES
        uint32_t steps = 0;
        // Per row of the noise pattern (y % AO_NOISE_SIZE) and lane of a run that starts at a
        // multiple of 8 pixels, whose x % AO_NOISE_SIZE is the lane's: the sample noise and each
        // slice's direction (ao_noise and ao_directions in src/render/ao.h).
        alignas(32) float sample_noise[4][8] = {};
        alignas(32) float slice_cos[4][AO_MAX_SLICES][8] = {};
        alignas(32) float slice_sin[4][AO_MAX_SLICES][8] = {};
    };
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    // What Kernels::environment_probe evaluates, for tests.
    enum class EnvironmentProbe : uint8_t
    {
        EquirectUv,       // in x, y, z: a direction; out u, v
        EquirectRadiance, // in x, y, z; out r, g, b
        Cube,             // in x, y, z and a fractional level; out r, g, b
    };
} // namespace render::cpu
