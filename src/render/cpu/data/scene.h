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
} // namespace render::cpu
