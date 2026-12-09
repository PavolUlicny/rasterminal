#pragma once

// What the CPU shading and composite kernels read (PLAN 5.4 and 5.9): plain arrays and records
// that shade_inputs.cpp builds at upload (textures, materials, environments) and per frame
// (instances, lights), outside the per-ISA objects, so the kernels only read memory. Pointers
// stay valid until the next upload or frame that rebuilds them.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"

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

    // The composite's 8-bit sRGB encode as a lookup (Kernels::fill_encode_table) that gives the
    // code of the level's encode_unorm8 for every float. A display value clamps to
    // [ENCODE_FLOOR, 1], below which every code is 0, and its bits less ENCODE_FLOOR's pick a
    // bucket by their upper bits (13 binades of 128 buckets) and an offset by the low 16. Entry
    // b holds the code at the bucket's start shifted left by 17 and, below that, the offset of the
    // first value one code higher, or 2^16 when the bucket has none: buckets are narrow enough to
    // hold at most one boundary. The last bucket holds 1 alone.
    inline constexpr float ENCODE_FLOOR = 0x1p-13f;
    inline constexpr size_t ENCODE_BUCKETS = (13 * 128) + 1;

    // The core material slots in the order ShadeInstance::uvs lists their streams.
    enum class CoreSlot : uint8_t
    {
        BaseColor,
        Metallic,
        Roughness,
        Emissive,
    };
    inline constexpr size_t CORE_SLOTS = 4;

    struct ShadeSlot
    {
        const ShadeTexture *texture = nullptr;                       // null when the slot has no texture
        float transform[6] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f }; // prep::TextureSlot::transform
        prep::Channel channel = prep::Channel::R;                    // scalar slots
    };

    // prep::Material's metallic-roughness core.
    struct ShadeMaterial
    {
        float base_color[3] = { 1.0f, 1.0f, 1.0f }; // linear
        float metallic = 0.0f;
        float roughness = 1.0f;
        float ior = 1.5f;
        float emissive[3] = {}; // linear, strength applied
        ShadeSlot slots[CORE_SLOTS];
        // The metallic and roughness slots read the same texels (a packed map): one sample
        // serves both.
        bool packed_metallic_roughness = false;
    };

    // One draw-instance of the frame (id x), for the reconstruction of its triangles.
    struct ShadeInstance
    {
        const vec3 *positions = nullptr; // null: the instance draws nothing
        const vec3 *normals = nullptr;   // null: the geometric normal
        const prep::Color16 *colors = nullptr;
        const uint32_t *indices = nullptr;
        const vec2 *uvs[CORE_SLOTS] = {}; // per core slot, its UV set's stream; null when absent
        const ShadeMaterial *material = nullptr;
        // Local to camera-relative world: a row-major 3x4 (frame::InstanceTransform).
        float rows[3][4] = {};
        // The cofactor matrix of the upper 3x3, row-major: normals transform by it.
        float normal_rows[3][3] = {};
        // Local to clip space, row-major 4x4 (rows x, y, z, w; z is not used).
        float clip_rows[4][4] = {};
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
        float sh[9][3] = {}; // prep::Environment::irradiance
    };

    // One frame's shading and composite inputs.
    struct ShadeFrame
    {
        const ShadeInstance *instances = nullptr; // by draw-instance index
        const ShadeLight *lights = nullptr;
        size_t light_count = 0;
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
        float toward_eye[3] = { 0.0f, 0.0f, 1.0f }; // world, for orthographic views
        // Render pixel to NDC: x' = (x + 0.5) * ndc_x - 1, y' = 1 - (y + 0.5) * ndc_y.
        float ndc_x = 0.0f;
        float ndc_y = 0.0f;
        // TODO(5.1, 5.3): styles other than PBR and inspection views shade covered pixels with
        // the flat stand-in until their tasks.
        bool stand_in = false;

        // Composite.
        Background background;
        float exposure = 1.0f; // 2^EV
        uint32_t width = 0;
        uint32_t height = 0;
        uint8_t *pixels = nullptr; // RGBA8 rows, sRGB-encoded, straight alpha
        size_t stride = 0;
        const int32_t *encode_table = nullptr; // ENCODE_BUCKETS entries
    };

    // A tile's HDR radiance and transmittance between shading and composite (PLAN 5.9), float32
    // planes of TILE_PIXELS row-major with a stride of TILE_SIZE.
    // TODO(4.3): transmittance per channel once transparency can tint it; opaque shading leaves
    // only 0 and 1.
    struct TileRadiance
    {
        float *r = nullptr;
        float *g = nullptr;
        float *b = nullptr;
        float *t = nullptr;
    };

    // What Kernels::environment_probe evaluates, for tests.
    enum class EnvironmentProbe : uint8_t
    {
        EquirectUv,       // in x, y, z: a direction; out u, v
        EquirectRadiance, // in x, y, z; out r, g, b
        Cube,             // in x, y, z and a fractional level; out r, g, b
    };
} // namespace render::cpu
