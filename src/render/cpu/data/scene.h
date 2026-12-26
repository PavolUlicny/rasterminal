#pragma once

// What the kernels read of the scene besides its materials: environments, which
// scene/shade_inputs.cpp converts at upload, and the instances, lights and shadow maps it converts
// per frame. Pointers stay valid until the next upload or frame that rebuilds them.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/triangles.h"
#include "src/scene/types.h"

#include <cstdint>

namespace render::cpu
{
    // One draw-instance of the frame (id x), for the reconstruction of its triangles.
    struct ShadeInstance
    {
        const vec3 *positions = nullptr; // null: the instance draws nothing
        const vec3 *normals = nullptr;   // null: the geometric normal
        const prep::Color16 *colors = nullptr;
        const vec4 *tangents = nullptr; // null when the primitive has none
        const uint32_t *indices = nullptr;
        // prep::PreparedPrimitive::uvs, null for an empty one.
        const vec2 *uvs[prep::MAX_UV_SETS] = {};
        const vec2 *checker_uvs = nullptr; // the set the UV checker shows, null for none
        const ShadeMaterial *material = nullptr;
        // Local to camera-relative world: a row-major 3x4 (frame::InstanceTransform).
        float rows[3][4] = {};
        // The cofactor matrix of the upper 3x3, row-major: normals transform by it. The 3x3 is
        // first scaled by a power of two that takes its largest element to [1, 2), which keeps the
        // normals' lengths in a float's range. Axes whose scales differ by more than about 1e9
        // still leave it.
        float normal_rows[3][3] = {};
        // That power of two, negative for a mirroring transform: what tangents take.
        float tangent_scale = 1.0f;
        // Local to clip space, row-major 4x4 (rows x, y, z, w; only points and lines read z).
        float clip_rows[4][4] = {};
        // The primitive's prep::PreparedPrimitive::edge_masks, one per triangle; null when it has
        // none, which draws no edges.
        const uint8_t *edge_masks = nullptr;
        // -1 when the draw's frame::Draw::flip_winding is set: the authored front then winds
        // clockwise on screen.
        float winding = 1.0f;
        // 1 on draws with frame::CasterFaces other than Both, which receive with ShadeShadowMap::lift.
        float lifted = 0.0f;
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
        uint32_t shadow_map = scene::NONE; // LightPart::shadow_maps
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
        uint32_t light = scene::NONE; // LightPart::lights, NONE for the derived environment light
        // Per face, anchor-relative position to clip space, row-major: row r, column c of face f at
        // 16 f + 4 r + c.
        float matrix[6 * 16] = {};
        float texel = 0.0f;         // frame::ShadowMap::texel
        float lift = 0.0f;          // frame::ShadowMap::lift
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
        const float *cube = nullptr; // two more floats follow it
        int32_t cube_levels = 0;
        int32_t cube_size[MAX_TEXTURE_LEVELS] = {}; // without the border
        int32_t cube_first[MAX_TEXTURE_LEVELS] = {};
        // The prepared background's RGB9E5 words, read in place, rows top first, each level's from
        // its first texel on; null for an EXT_lights_image_based environment.
        const int32_t *equirect = nullptr;
        int32_t equirect_levels = 0;
        int32_t equirect_width[MAX_TEXTURE_LEVELS] = {};
        int32_t equirect_height[MAX_TEXTURE_LEVELS] = {};
        int32_t equirect_first[MAX_TEXTURE_LEVELS] = {};
        float sh[9][3] = {};      // prep::Environment::irradiance
        float ambient[9][3] = {}; // prep::Environment::ambient
    };
} // namespace render::cpu
