#pragma once

// One frame's inputs to the shading and composite kernels: plain values and pointers that
// scene/shade_inputs.cpp gathers, so the kernels only read memory.

#include "src/frame/look.h"
#include "src/render/backdrop.h"
#include "src/render/background.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/output.h"
#include "src/render/cpu/data/scene.h"
#include "src/scene/types.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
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

    // The view, in camera-relative world space: its origin is the eye, its axes the world's.
    struct ViewPart
    {
        uint32_t width = 0; // render pixels
        uint32_t height = 0;
        // Render pixel to NDC: x' = (x + 0.5) * ndc_x - 1, y' = 1 - (y + 0.5) * ndc_y.
        float ndc_x = 0.0f;
        float ndc_y = 0.0f;
        bool orthographic = false;
        // The view's axes: backward, which orthographic views shade along, right and up.
        float toward_eye[3] = { 0.0f, 0.0f, 1.0f };
        float right[3] = { 1.0f, 0.0f, 0.0f };
        float up[3] = { 0.0f, 1.0f, 0.0f };
        // Sphere points: the clip z and w of a unit step toward the eye, and the world size of one
        // render pixel at clip w 1.
        float toward_eye_z = 0.0f;
        float toward_eye_w = 0.0f;
        float pixel_world = 0.0f;
        // Rows x, y and w of projection times view, row-major.
        float clip_rows[3][4] = {};
        // The rotation to view space, row-major.
        float rows[3][3] = {};
    };

    // What the draws read of the scene.
    struct ScenePart
    {
        const ShadeInstance *instances = nullptr; // by draw-instance index
        // What ShadeMaterial::binding indexes: the programs, the sizes of the texel groups and the
        // words of the texels' images.
        const ShadeProgram *programs = nullptr;
        const GroupSize *group_sizes = nullptr;
        const int32_t *const *texels = nullptr;
        // The layers of the materials the frame shades, a prep::Material::layer_mask.
        uint32_t layer_mask = 0;
        const float *srgb_table = nullptr; // linear values of the 256 8-bit sRGB codes
    };

    struct LightPart
    {
        const ShadeLight *lights = nullptr;
        size_t light_count = 0;
        // The frame's maps, frame::FrameDesc::eye_from_anchor, and the map of the derived
        // environment light, which splits the diffuse environment term.
        const ShadeShadowMap *shadow_maps = nullptr;
        size_t shadow_map_count = 0;
        float eye_from_anchor[3] = {};
        uint32_t derived_map = scene::NONE;
        const ShadeEnvironment *environment = nullptr; // the look's, or null
        float environment_intensity = 1.0f;            // the look's times the environment's
        float environment_rows[3][3] = {};             // world to environment, row-major
        // Surfaces take image-based light only when the environment has a specular cube and the
        // scene a BRDF table, as on the GPU.
        bool image_light = false;
        // The split-sum table: (scale, bias) pairs, N.V along a row, roughness down the rows.
        const float *brdf_table = nullptr;
        int32_t brdf_size = 0;
        // The ground catcher's triangles, GROUND_INSTANCE's, with its corners as positions, the
        // identity transform and no material; null when the ground is off.
        const ShadeInstance *ground = nullptr;
    };

    struct StylePart
    {
        ShadeStyle shading = ShadeStyle::Pbr;
        // Surfaces take the vertex normals where the interpolated one's squared length is above this,
        // and their triangle's geometric normal elsewhere. Flat shading sets it to infinity.
        float smooth_above = 0.0f;
        // The Solid style's albedo is the material's base color factor.
        bool material_colors = false;
        // The Solid style: render::studio_rig's key, fill and rim directions and up, and per
        // draw-instance its albedo as three floats, which only Solid frames set.
        float rig[4][3] = {};
        const float *solid_colors = nullptr;
        // Solid matcap: render::MATCAP_SIZE rows of as many (x, y) texel pairs, the top row first,
        // rounded to half precision.
        const float *matcap = nullptr;
    };

    // Display colors over the composite, which tiles keep in Plane::OverlayR to OverlayCoverage.
    struct OverlayPart
    {
        // An inspection view, the back-face highlight or edges are on, or the style is Wireframe. A
        // view replaces the shading of triangle pixels, whatever the style.
        bool on = false;
        // The Wireframe style: no surfaces, and TileJob::wire_chunks' lines composited into the
        // overlay in `wire_color`, a linear display value.
        bool wire = false;
        float wire_color[3] = {};
        frame::Inspect inspect = frame::Inspect::None;
        bool highlight = false;
        bool edges = false;
        float edge_color[3] = {};     // linear display value
        float edge_half_width = 0.5f; // render pixels: half the look's line width times the factor
    };

    // From radiance to display values.
    struct DisplayPart
    {
        Background background;
        float exposure = 1.0f; // 2^EV
    };

    // One frame's inputs to the kernels. A feature adds its fields to the part it belongs to.
    struct FrameInputs
    {
        ViewPart view;
        ScenePart scene;
        LightPart lights;
        StylePart style;
        OverlayPart overlay;
        DisplayPart display;
        Output output;
        // The backdrop of a frame whose transmission fragments refract; null in other frames, which
        // composite every fragment as a layer.
        const Backdrop *backdrop = nullptr;
    };
} // namespace render::cpu
