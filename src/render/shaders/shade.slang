// Opaque shading, one thread per render pixel: the visibility buffer's surface is reconstructed
// from its id, its material evaluated, its radiance lit by the frame's punctual lights and the
// environment, shadowed by the frame's shadow maps, its indirect light occluded by the frame's
// ambient occlusion, passed through the material's shading layers, and written with
// transmittance 0. The Solid and Unlit styles replace the material and lighting. Empty pixels get
// L = 0 and T = 1, and ground catcher pixels L = 0 and T = 1 - s; the post pass draws the
// background there. Point and segment pixels are shaded from their impostor normal. Frames with an
// inspection view, edges or the back-face highlight carry the overlay in the radiance target too,
// as shade() describes. transparent.slang shades its fragments with the same shade_triangle.
// Bindings and layouts match src/render/gpu/shading.h, shading.cpp, shadows.cpp, ao.h,
// scene_geometry.h and scene_materials.h.

typealias real = float;
typealias real2 = float2;
typealias real3 = float3;
typealias real4 = float4;
typealias mask = bool;
typealias ivec = int;
typealias uvec = uint;
typealias sint = int;
typealias sreal = float;

#include "shared/brdf.slang"
#include "shared/ibl.slang"
#include "shared/transmission.slang"
#include "shared/clearcoat.slang"
#include "shared/sheen.slang"
#include "shared/angles.slang"
#include "shared/iridescence.slang"
#include "shared/anisotropy.slang"
#include "shared/sh.slang"
#include "shared/diffuse.slang"
#include "shared/lights.slang"
#include "shared/material.slang"
#include "shared/lightmap.slang"
#include "shared/shadow.slang"
#include "shared/srgb.slang"
#include "shared/styles.slang"
#include "surface.slang"

// gpu::NO_GEOMETRY.
static const uint NO_GEOMETRY = 0xFFFFFFFF;
// frame::LightType and frame::ShadowMapKind.
static const uint LIGHT_DIRECTIONAL = 0;
static const uint LIGHT_SPOT = 2;
static const uint LIGHT_AMBIENT = 3;
static const uint MAP_ORTHOGRAPHIC = 0;
static const uint MAP_CUBE = 2;
// gpu::MATERIAL_UNLIT, MATERIAL_SPECULAR_GLOSSINESS, MATERIAL_GLOSSINESS_IN_SPECULAR and
// MATERIAL_TANGENTS.
static const uint MATERIAL_UNLIT = 1;
static const uint MATERIAL_SPECULAR_GLOSSINESS = 2;
static const uint MATERIAL_GLOSSINESS_IN_SPECULAR = 4;
static const uint MATERIAL_TANGENTS = 32;
// The scene's material features (gpu::ShadeFeatures), set per pipeline variant: code for a
// feature no material uses compiles out.
[vk::constant_id(0)] const bool SCENE_UNLIT = true;
[vk::constant_id(1)] const bool SCENE_SPECULAR_GLOSSINESS = true;
[vk::constant_id(2)] const bool SCENE_TANGENTS = true;
[vk::constant_id(3)] const bool SCENE_OCCLUSION = true;
[vk::constant_id(4)] const uint SCENE_LAYERS = 0xFFFFFFFF;
// The frame's shadow maps and ground catcher (gpu::ShadeVariant).
[vk::constant_id(5)] const bool FRAME_SHADOWS = true;
[vk::constant_id(6)] const bool FRAME_GROUND = true;
// The frame runs ambient occlusion. Only the opaque pass sets it: transparent fragments keep the
// default and read visibility 1.
[vk::constant_id(7)] const bool FRAME_AO = false;
// The frame's style and its options (gpu::ShadeVariant): frame::Style, whether
// frame::SolidLighting is Matcap, frame::SolidColor, and frame::Look::flat_shading.
[vk::constant_id(8)] const uint FRAME_STYLE = 0;
[vk::constant_id(9)] const bool SOLID_MATCAP = false;
[vk::constant_id(10)] const uint SOLID_COLOR = 0;
[vk::constant_id(11)] const bool FLAT_SHADING = false;
// The frame's overlay (gpu::ShadeVariant): frame::Inspect, edges and the back-face highlight. Only
// the opaque pass sets them: transparent fragments carry no overlay.
[vk::constant_id(12)] const uint FRAME_INSPECT = 0;
[vk::constant_id(13)] const bool FRAME_EDGES = false;
[vk::constant_id(14)] const bool FRAME_BACK_FACES = false;
// The frame draws points or lines (gpu::ShadeVariant). Only the opaque pass sets it: transparent
// fragments are triangles.
[vk::constant_id(15)] const bool FRAME_IMPOSTORS = false;
static const uint STYLE_SOLID = 1;
static const uint STYLE_UNLIT = 2;
static const uint COLOR_MATERIAL = 0;
static const uint COLOR_RANDOM = 2;
static const uint INSPECT_BASE_COLOR = 1;
static const uint INSPECT_NORMALS = 2;
static const uint INSPECT_UV_CHECKER = 3;
// What the UV checker shows on a primitive without UVs: sRGB 0.5 as a linear display value.
static const float UV_CHECKER_GRAY = 0.214041;
// prep::SPECULAR_LEVELS: level k of the specular cube holds roughness k / 5.
static const float SPECULAR_LEVELS = 6.0;
// gpu::TRILINEAR_CLAMP_SAMPLER: the specular cube's levels and the BRDF table.
static const uint TRILINEAR_CLAMP_SAMPLER = 2;
// gpu::SHADOW_MAP_SAMPLER: nearest texels, depth 0 outside the map.
static const uint SHADOW_MAP_SAMPLER = 3;
// The largest half float.
static const float HALF_MAX = 65504.0;

// Radiance as a half target or a fragment list holds it: NaN and negative values become 0, and the rest
// clamps to the half range.
float3 stored(float3 radiance)
{
    return min(select(radiance > 0.0, radiance, 0.0), HALF_MAX);
}

struct Frame
{
    float4 clip[3];        // rows x, y and w of projection times view
    float4 eye_direction;  // toward the eye; w 1 when orthographic
    float4 environment[3]; // camera-relative to environment rotation, by rows
    float4 irradiance[9];  // radiance SH of the environment
    uint4 counts;          // width, height, lights, image-based light on
    uint4 slots;           // specular cube, BRDF table, texture table size, matcap
    float4 scales;         // environment intensity
    float4 eye_from_anchor;
    float4 ambient[9]; // radiance SH of the environment without its derived light
    uint4 shadows;     // shadow maps, the derived light's map or NONE
    float4 studio[4];  // the studio rig's key, fill and rim directions and up, camera-relative
    float4 view[3];    // rows of the camera-relative to view space rotation
    float4 neutral;    // the Solid style's neutral albedo
    float4 edge;       // the edge color, and the line width in render pixels
    float4 clip_depth; // row z of projection times view
};

struct Light
{
    float4 radiance;
    float4 position;    // w: range, 0 when unbounded
    float4 direction;   // the way the light travels; w: cosine of the outer cone
    float4 attenuation; // w: cosine of the inner cone
    uint4 kind;         // type, decay, has attenuation, shadow map or NONE
};

struct ShadowMapRecord
{
    uint4 info;      // frame::ShadowMapKind, size, bindless slot, light or NONE
    // The light's anchor-relative position, or the travel direction of an orthographic map; w:
    // frame::ShadowMap::texel.
    float4 light;
    float4 lift;     // x: frame::ShadowMap::lift
    float4 rows[24]; // per face, rows x, y, z and w of its view-projection
};

[[vk::binding(4, 0)]] ByteAddressBuffer normals;
[[vk::binding(12, 0)]] StructuredBuffer<Light> lights;
[[vk::binding(13, 0)]] StructuredBuffer<Frame> frames;
[[vk::binding(14, 0)]] ByteAddressBuffer tangents;
// Per prepared texture: its sRGB view, linear view and sampler slots (gpu::TextureRecord).
[[vk::binding(15, 0)]] StructuredBuffer<uint4> texture_table;
[[vk::binding(16, 0)]] StructuredBuffer<uint> layer_table;
// gpu::SHADOW_MAPS_BINDING
[[vk::binding(19, 0)]] StructuredBuffer<ShadowMapRecord> shadow_maps;
// gpu::NODE_COLORS_BINDING: the Solid style's random albedo per draw-instance, bound only while the
// color is Random.
[[vk::binding(25, 0)]] StructuredBuffer<float4> node_colors;
// gpu::EDGE_MASKS_BINDING: a byte per triangle, read as the word holding it.
[[vk::binding(26, 0)]] ByteAddressBuffer edge_masks;
// gpu::ID_BINDING and gpu::RADIANCE_BINDING.
#ifdef RASTERMINAL_METAL
// Metal has no read-write rg32ui texture, and Slang no read-only storage image type (Slang #8768),
// so on Metal the shader reads the ids as a sampled texture.
[[vk::binding(33, 0)]] Texture2D<uint2> ids;
#else
[[vk::binding(33, 0)]] [format("rg32ui")] RWTexture2D<uint2> ids;
#endif
[[vk::binding(34, 0)]] [format("rgba16f")] RWTexture2D<float4> radiance;
// gpu::AO_BINDING: the denoised visibility as 8-bit codes.
[[vk::binding(37, 0)]] [format("r8ui")] RWTexture2D<uint> ao_codes;

// The material at the pixel, as lighting and the layer hooks read it.
struct Surface
{
    float3 albedo; // the base color, or specular-glossiness's diffuse color
    float metallic;
    float roughness;
    float ior;
    // The dielectric's reflectance at normal incidence, and the share of its Fresnel it reflects at
    // every angle. Specular-glossiness materials have a texture for the first and no use for the second.
    float3 f0;
    float specular_weight;
    float3 metal_f0; // the same of the metal, the base color without a film over it
    // Whether the specular lobe is `stretch`, not the round one of `roughness`.
    bool stretched;
    Stretch stretch;
    // Whether the diffuse lobe is `diffuse`, not the Lambertian one of `albedo`.
    bool rough;
    RoughDiffuse diffuse;
    bool specular_glossiness;
    float occlusion; // the material's weight of indirect light
    float3 n;        // unit, on the eye's side
    float3 v;        // unit, toward the eye
    // The share of the diffuse lobe left after the layers took theirs.
    float diffuse_weight;
    float transmission;
    // The volume behind the surface: its thickness in mesh units, its attenuation distance (0 for
    // infinity) and color, and the share of light it lets through along the refracted ray.
    float thickness;
    float attenuation_distance;
    float3 attenuation_color;
    float3 attenuation;
    float spread; // dispersion_spread of the volume
    // The share of the diffuse light from the far side that comes through, a volume's attenuation included.
    float3 through;
    float remainder; // dielectric_remainder at the eye, on surfaces with either kind of transmission
    // The sheen: its linear color, its lobe toward the eye and the share of white light from everywhere that
    // a white one reflects there.
    float3 sheen_color;
    SheenLobe sheen_lobe;
    float sheen_albedo;
    // The clearcoat: its unit normal on the eye's side, the share of its light it reflects and the share of
    // the light from below it lets through.
    float3 coat_n;
    float coat_roughness;
    float coat_weight;
    float3 coat_transmittance;
};

// What the surface sends to the eye, as the light and the layers' result hooks build it up.
struct Sent
{
    float3 color;      // of the base; each result hook adds its layer to it
    float3 behind;     // the light on the far side, as the radiance of an even environment
    float3 sheen;      // what the sheen reflects of the punctual lights, before its color
    float3 arriving;   // for the sheen: the light from everywhere, as the radiance of an even environment
    float3 coat;       // what the clearcoat reflects, before its weight
    float3 background; // the weight of the background seen through the surface
};

// A punctual light as the layers' lobes take it.
struct LayerLight
{
    float3 l;       // unit, toward the light
    float3 shifted; // the same from the volume's far side
    float3 front;   // its radiance on the side of the eye, shadowed
    float3 either;  // and on the side it arrives at
};

// What tangent-space normal maps perturb at a pixel, whose material may have several, and the frame of an
// anisotropy's direction.
struct TangentFrame
{
    bool usable;  // without tangents, or a material that needs them, there is no frame, only `plain`
    float3 plain; // unit, on the eye's side: the normal without a map
    float3 n;     // the interpolated normal and tangent, turned by the instance at their lengths in the mesh
    float3 t;
    float w;
    float facing;
};

TangentFrame unmapped(float3 plain)
{
    TangentFrame frame;
    frame.usable = false;
    frame.plain = plain;
    frame.n = float3(0.0, 0.0, 0.0);
    frame.t = float3(0.0, 0.0, 0.0);
    frame.w = 1.0;
    frame.facing = 1.0;
    return frame;
}

// The unit shading normal on the eye's side under the normal map in `slot`, whose texels' x and y take
// `scale`.
float3 mapped_normal(TangentFrame frame, Primitive primitive, Corners c, Slot slot, float scale)
{
    if (!frame.usable || slot.info.x == NONE)
    {
        return frame.plain;
    }
    return normal_mapped(frame.n, frame.t, frame.w, sample_slot(primitive, c, slot).xyz, scale) * frame.facing;
}

// What a layer hook reads besides the surface: the pixel's triangle for its texture slots and normal
// maps, the material's layer mask and first block, and the texture table's size.
struct LayerInputs
{
    TangentFrame frame;
    Primitive primitive;
    Corners c;
    uint mask;   // the material's layers the pipeline shades
    uint blocks; // all of the material's layers, whose blocks follow each other from `offset`
    uint offset;
    uint texture_count;
};

#include "layers/layers.slang"

// False at compile time where no material of the scene stretches its lobe.
bool is_stretched(Surface s)
{
    return (SCENE_LAYERS & (1u << LAYER_ANISOTROPY)) != 0 && s.stretched;
}

// False at compile time where no material of the scene has a rough diffuse lobe.
bool is_rough(Surface s)
{
    return (SCENE_LAYERS & (1u << LAYER_DIFFUSE_ROUGHNESS)) != 0 && s.rough;
}

// The radiance reflected toward `v` from light arriving along unit `l` with radiance `incoming`.
float3 reflected(Surface s, float3 l, float3 incoming)
{
    const float3 h = normalize(l + s.v);
    const float n_dot_l = saturate(dot(s.n, l));
    const float n_dot_v = clamp(dot(s.n, s.v), 1e-4, 1.0);
    const float n_dot_h = saturate(dot(s.n, h));
    const float v_dot_h = saturate(dot(s.v, h));
    if (s.specular_glossiness)
    {
        return brdf_direct_specular(s.albedo, s.f0, s.roughness, n_dot_l, n_dot_v, n_dot_h, v_dot_h) * incoming;
    }
    float lobe = 0.0;
    if (is_stretched(s))
    {
        lobe = stretched_lobe(s.stretch, l, h, n_dot_l, n_dot_h);
    }
    else
    {
        lobe = specular_lobe(s.roughness, n_dot_l, n_dot_v, n_dot_h);
    }
    const float3 color = is_rough(s) ? rough_diffuse_color(s.diffuse, n_dot_l, n_dot_v, dot(l, s.v)) : s.albedo;
    return brdf_direct(color, s.metal_f0, s.metallic, s.f0, s.specular_weight, lobe, n_dot_l, v_dot_h,
                       s.diffuse_weight) *
           incoming;
}

float3 to_environment(Frame f, float3 d)
{
    return float3(dot(f.environment[0].xyz, d), dot(f.environment[1].xyz, d), dot(f.environment[2].xyz, d));
}

// The environment's radiance along unit `d`, blurred for `roughness`, before its intensity.
float3 environment_along(Frame f, float3 d, float roughness)
{
    return bindless_cube(f.slots.x)
        .SampleLevel(bindless_sampler(TRILINEAR_CLAMP_SAMPLER), to_environment(f, d),
                     roughness * (SPECULAR_LEVELS - 1.0))
        .xyz;
}

// The same along the reflection of the eye, at unit `v`, about unit `n`.
float3 environment_reflection(Frame f, float3 v, float3 n, float roughness)
{
    return environment_along(f, reflect(-v, n), roughness);
}

// The same through the surface's stretched lobe.
float3 stretched_reflection(Frame f, Surface s)
{
    Arc arc = arc_of(s.stretch, s.n, s.v);
    float3 sum = float3(0.0, 0.0, 0.0);
    float total = 0.0;
    const uint count = uint(arc.count);
    for (uint i = 0; i < count; ++i)
    {
        const float3 h = arc_half(arc, s.stretch, s.n);
        const float3 l = arc_light(arc, h);
        const float weight = arc_weight(arc, s.stretch, s.n, h, l);
        sum += environment_along(f, l, arc.roughness) * weight;
        total += weight;
        arc.at = arc_next(arc);
    }
    return sum / total;
}

// The roughness at which image light reads the BRDF table and the specular cube.
float image_roughness(Surface s)
{
    // The least alpha_of takes.
    return is_stretched(s) ? stretched_roughness(s.stretch) : max(s.roughness, 0.03);
}

Sh9 sh_of(float4 c[9])
{
    Sh9 sh;
    sh.c0 = c[0].xyz;
    sh.c1 = c[1].xyz;
    sh.c2 = c[2].xyz;
    sh.c3 = c[3].xyz;
    sh.c4 = c[4].xyz;
    sh.c5 = c[5].xyz;
    sh.c6 = c[6].xyz;
    sh.c7 = c[7].xyz;
    sh.c8 = c[8].xyz;
    return sh;
}

// A punctual light at a camera-relative point: the unit direction toward it and the radiance
// arriving with its falloff and cone.
struct Incident
{
    float3 l;
    float3 radiance;
};

// `fallback` is the direction at the light's own position.
Incident incident(Light light, float3 p, float3 fallback)
{
    Incident out;
    out.l = -light.direction.xyz;
    out.radiance = light.radiance.xyz;
    const uint type = light.kind.x;
    if (type != LIGHT_DIRECTIONAL)
    {
        const float3 to_light = light.position.xyz - p;
        const float distance = length(to_light);
        out.l = distance > 0.0 ? to_light / distance : fallback;
        const float falloff = light.kind.z != 0 ? attenuation_falloff(distance, light.attenuation.xyz)
                                                : decay_falloff(distance, light.kind.y);
        float weight = falloff * range_window(distance, light.position.w);
        if (type == LIGHT_SPOT)
        {
            weight *= spot_cone(dot(-out.l, light.direction.xyz), light.direction.w, light.attenuation.w);
        }
        out.radiance *= weight;
    }
    return out;
}

// The face, in +X -X +Y -Y +Z -Z order, holding direction `d` from the light: the axis of the
// largest magnitude, x before y before z on ties, + for a component of 0.
uint cube_face(float3 d)
{
    const float3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z)
    {
        return d.x >= 0.0 ? 0 : 1;
    }
    if (a.y >= a.z)
    {
        return d.y >= 0.0 ? 2 : 3;
    }
    return d.z >= 0.0 ? 4 : 5;
}

// The clip position of anchor-relative `q` under the map face's view-projection.
float4 map_clip(ShadowMapRecord m, uint face, float3 q)
{
    const float4 h = float4(q, 1.0);
    const uint first = face * 4;
    return float4(dot(m.rows[first], h), dot(m.rows[first + 1], h), dot(m.rows[first + 2], h), dot(m.rows[first + 3], h));
}

// Reverse-Z map depth clamped to [0, 1]: beyond the far plane compares as behind every caster,
// nearer than the near plane as in front of every one.
float map_depth(float4 c)
{
    return saturate(c.z / c.w);
}

// The comparison results of a gathered 2x2 block, 1 where the receiver is at least as near the
// light as the texel.
float4 lit_in(float4 texels, float receiver)
{
    return select(float4(receiver) >= texels, float4(1.0), float4(0.0));
}

// The filtered visibility of map `m` at anchor-relative `q`: `n` the unit normal before normal
// mapping, `n_dot_l` its cosine to the light, `lifted` whether its draw is DRAW_LIFTED. Texels outside the
// map read the cleared depth 0, which compares lit.
float shadow_visibility(ShadowMapRecord m, float3 q, float3 n, float n_dot_l, bool lifted)
{
    const bool orthographic = m.info.x == MAP_ORTHOGRAPHIC;
    const bool cube = m.info.x == MAP_CUBE;
    const float size = float(m.info.y);
    uint face = cube ? cube_face(q - m.light.xyz) : 0;
    const float texel_world = orthographic ? m.light.w : map_clip(m, face, q).w * m.light.w;
    const float3 shifted = q + (n * shadow_normal_offset(texel_world));
    if (cube)
    {
        face = cube_face(shifted - m.light.xyz);
    }
    const float4 c = map_clip(m, face, shifted);
    const float u = ((c.x / c.w) * 0.5 + 0.5) * size;
    const float v = (0.5 - ((c.y / c.w) * 0.5)) * size;
    // A footprint this far out holds no texel of the map; NaN coordinates land here too.
    if (!(u > -2.0 && u < size + 2.0 && v > -2.0 && v < size + 2.0))
    {
        return 1.0;
    }
    const float z = map_depth(c);
    const float3 away = orthographic ? m.light.xyz : normalize(shifted - m.light.xyz);
    const float texel_depth = abs(z - map_depth(map_clip(m, face, shifted + (away * texel_world))));
    float receiver = z + shadow_depth_bias(n_dot_l, texel_depth);
    if (lifted)
    {
        receiver += m.lift.x / c.w;
    }

    // The 4x4 footprint from texel (x0, y0), read as four 2x2 blocks by gathers at the blocks'
    // centers. A gather returns the block's texels (0, 1), (1, 1), (1, 0), (0, 0), i right and j
    // down.
    const float x0 = floor(u - 0.5) - 1.0;
    const float y0 = floor(v - 0.5) - 1.0;
    const float fx = (u - 0.5) - floor(u - 0.5);
    const float fy = (v - 0.5) - floor(v - 0.5);
    const float layer = float(face);
    const uint slot = m.info.z;
    const SamplerState nearest = bindless_sampler(SHADOW_MAP_SAMPLER);
    const float4 top_left = lit_in(bindless_map(slot).GatherRed(nearest, float3((x0 + 1.0) / size, (y0 + 1.0) / size, layer)), receiver);
    const float4 top_right = lit_in(bindless_map(slot).GatherRed(nearest, float3((x0 + 3.0) / size, (y0 + 1.0) / size, layer)), receiver);
    const float4 bottom_left = lit_in(bindless_map(slot).GatherRed(nearest, float3((x0 + 1.0) / size, (y0 + 3.0) / size, layer)), receiver);
    const float4 bottom_right = lit_in(bindless_map(slot).GatherRed(nearest, float3((x0 + 3.0) / size, (y0 + 3.0) / size, layer)), receiver);
    // A footprint lit everywhere is exactly lit, as without the map: the filter's weights can
    // round a last bit away from 1.
    if (all((top_left + top_right + bottom_left + bottom_right) == float4(4.0)))
    {
        return 1.0;
    }
    const float r0 = shadow_row(top_left.w, top_left.z, top_right.w, top_right.z, fx);
    const float r1 = shadow_row(top_left.x, top_left.y, top_right.x, top_right.y, fx);
    const float r2 = shadow_row(bottom_left.w, bottom_left.z, bottom_right.w, bottom_right.z, fx);
    const float r3 = shadow_row(bottom_left.x, bottom_left.y, bottom_right.x, bottom_right.y, fx);
    return shadow_filter(r0, r1, r2, r3, fy);
}

// The ground catcher's shadow amount s at its triangle `triangle` under the pixel: every light and
// the environment weigh in with the luminance of their irradiance on the plane, the indirect part
// times the pixel's ambient visibility `ao`.
float ground_shadow_at(Frame f, Clip clip, uint2 pixel, uint triangle, float ao)
{
    const float4 plane = ground[0];
    const float3 p0 = ground_corner(plane, 0);
    const float3 p1 = ground_corner(plane, triangle == 0 ? 1 : 2);
    const float3 p2 = ground_corner(plane, triangle == 0 ? 2 : 3);
    const Corners c = corners_of(clip, p0, p1, p2, pixel);
    const float3 p = (p0 * c.b.x) + (p1 * c.b.y) + (p2 * c.b.z);
    const float3 q = p + f.eye_from_anchor.xyz;
    const float3 up = float3(0.0, 1.0, 0.0);
    float indirect = 0.0;
    float direct = 0.0;
    float total = 0.0;
    if (f.counts.w != 0)
    {
        const float3 turned = to_environment(f, up);
        const float full = ground_weight(sh_irradiance(sh_of(f.irradiance), turned)) * f.scales.x;
        indirect = full;
        total = full;
        if (FRAME_SHADOWS && f.shadows.y != NONE)
        {
            const ShadowMapRecord m = shadow_maps[f.shadows.y];
            const float ambient = ground_weight(sh_irradiance(sh_of(f.ambient), turned)) * f.scales.x;
            indirect = ambient + ((full - ambient) * shadow_visibility(m, q, up, -m.light.y, false));
        }
    }
    for (uint i = 0; i < f.counts.z; ++i)
    {
        const Light light = lights[i];
        if (light.kind.x == LIGHT_AMBIENT)
        {
            // Shading lights the diffuse albedo by an ambient light's radiance itself, as a
            // Lambertian surface is lit by PI times that irradiance.
            const float weight = ground_weight(light.radiance.xyz * PI);
            indirect += weight;
            total += weight;
            continue;
        }
        const Incident in = incident(light, p, up);
        const float facing = in.l.y;
        const float weight = ground_weight(in.radiance * max(facing, 0.0));
        if (weight == 0.0)
        {
            continue;
        }
        float visibility = 1.0;
        const uint map = light.kind.w;
        if (FRAME_SHADOWS && map != NONE)
        {
            visibility = shadow_visibility(shadow_maps[map], q, up, facing, false);
        }
        direct += weight * visibility;
        total += weight;
    }
    return ground_shadow(ao, indirect, direct, total);
}

// The vertex normals of a triangle's pixel: interpolated in the mesh, carried through the
// instance's cofactor, and the triangle's geometric normal by its winding. The cofactor of the
// instance's 3x3 carries normals through non-uniform scale. Like the geometric normal, it follows
// the transformed winding, so the screen-space facing alone turns both toward the eye; a mirrored
// instance's flip_winding needs no second flip.
struct VertexNormal
{
    float3 interpolated;
    float3 carried;
    float3 geometric;
    bool smooth; // carried is the shading normal: flat shading is off and it does not vanish
};

// `normal` indexes the corners' normals: the primitive-local corners plus Primitive::first_normal.
VertexNormal vertex_normal(Instance instance, uint3 normal, Corners c, float3 p0, float3 p1, float3 p2)
{
    VertexNormal out;
    out.interpolated = (asfloat(normals.Load3(normal.x * 12)) * c.b.x) +
                       (asfloat(normals.Load3(normal.y * 12)) * c.b.y) +
                       (asfloat(normals.Load3(normal.z * 12)) * c.b.z);
    out.carried = carried_normal(cofactors_of(instance), out.interpolated);
    out.geometric = cross(p1 - p0, p2 - p0);
    out.smooth = !FLAT_SHADING && normal_usable(dot(out.carried, out.carried));
    return out;
}

// The unit shading normal before normal mapping, on the eye's side.
float3 facing_normal(VertexNormal normal, Corners c)
{
    return normalize(normal.smooth ? normal.carried : normal.geometric) * c.facing;
}

// The Solid style's radiance at unit normal `n` on the eye's side, at camera-relative `p`, with
// ambient visibility `ao`.
float3 solid_radiance(Frame f, Material m, uint instance_index, float3 n, float3 p, float ao)
{
    float3 albedo = f.neutral.xyz;
    if (SOLID_COLOR == COLOR_MATERIAL)
    {
        albedo = m.base_color.xyz;
    }
    else if (SOLID_COLOR == COLOR_RANDOM)
    {
        albedo = node_colors[instance_index].xyz;
    }
    float2 terms;
    if (SOLID_MATCAP)
    {
        const float3 n_view = float3(dot(f.view[0].xyz, n), dot(f.view[1].xyz, n), dot(f.view[2].xyz, n));
        terms = bindless_texture(f.slots.w).SampleLevel(bindless_sampler(TRILINEAR_CLAMP_SAMPLER), matcap_uv(n_view), 0.0).xy;
    }
    else
    {
        const float3 v = f.eye_direction.w > 0.5 ? f.eye_direction.xyz : normalize(-p);
        terms = studio_terms(n, v, f.studio[0].xyz, f.studio[1].xyz, f.studio[2].xyz, f.studio[3].xyz, ao);
    }
    return (albedo * terms.x) + terms.y;
}

// What shading leaves at a pixel of a triangle.
struct Shaded
{
    float3 color;  // radiance, or the base color when unlit; unclamped
    float opacity; // the resolved opacity when asked for, else 1
    // Transmissive surfaces only: the weight of the background seen through them, its offset in
    // render pixels where they refract, and the roughness that blurs it.
    float3 weight;
    float2 offset;
    float blur;
    // Where dispersion splits it, the offsets of red and blue light from that one, which is green's.
    float2 red;
    float2 blue;
};

Clip clip_of_frame(Frame f)
{
    Clip clip;
    clip.rows = f.clip;
    clip.size = float2(f.counts.xy);
    return clip;
}

// Triangle `index` of a draw-instance reconstructed at a pixel, or a point or segment in the same
// form (impostor_at).
struct Triangle
{
    uint index;
    Draw draw;
    Primitive primitive;
    Instance instance;
    uint3 local; // the corners within the primitive
    float3 p0;   // the camera-relative corners
    float3 p1;
    float3 p2;
    Corners c;
    float3 p; // the camera-relative point at the pixel
    bool impostor; // a point or segment, whose shading normal is n
    float3 n;
};

Triangle triangle_at(Frame f, uint instance_index, uint triangle, uint2 pixel)
{
    Triangle t;
    t.index = triangle;
    t.draw = draws[instance_draws[instance_index]];
    t.primitive = primitives[t.draw.primitive];
    t.instance = instances[instance_index];
    t.local = indices.Load3((t.primitive.first_index + (triangle * 3)) * 4);
    const uint3 vertices = t.local + t.primitive.first_vertex;
    t.p0 = transformed(t.instance, position_of(vertices.x));
    t.p1 = transformed(t.instance, position_of(vertices.y));
    t.p2 = transformed(t.instance, position_of(vertices.z));
    t.c = corners_of(clip_of_frame(f), t.p0, t.p1, t.p2, pixel);
    t.c.vertex = vertices;
    t.p = (t.p0 * t.c.b.x) + (t.p1 * t.c.b.y) + (t.p2 * t.c.b.z);
    t.impostor = false;
    t.n = float3(0.0, 0.0, 0.0);
    return t;
}

// Point or segment `element` of a draw-instance at a pixel, as a triangle whose corners are its
// ends: barycentrics (1 - s, s, 0) at the parameter s along a segment, (1, 0, 0) on a point, and
// zero derivatives, so textures read level 0. Its normal is the impostor's: toward the eye for
// circles and segments, and for spheres rho.x right + rho.y up + sqrt(1 - |rho|^2) toward the eye,
// from the view's axes. Points and segments have no vertex normals to read.
Triangle impostor_at(Frame f, uint instance_index, uint element, uint2 pixel)
{
    Triangle t;
    t.index = element;
    t.draw = draws[instance_draws[instance_index]];
    t.primitive = primitives[t.draw.primitive];
    t.instance = instances[instance_index];
    const uint kind = kind_of(t.draw);
    const bool segment = kind == DRAW_LINES;
    t.local = segment ? indices.Load2((t.primitive.first_index + (element * 2)) * 4).xyy : uint3(element, element, element);
    const uint3 vertices = t.local + t.primitive.first_vertex;
    t.p0 = transformed(t.instance, position_of(vertices.x));
    t.p1 = segment ? transformed(t.instance, position_of(vertices.y)) : t.p0;
    t.p2 = t.p1;
    const Clip clip = clip_of_frame(f);
    const float along = segment ? segment_param(clip, f.clip_depth, t.p0, t.p1, pixel) : 0.0;
    t.c.vertex = vertices;
    t.c.b = float3(1.0 - along, along, 0.0);
    t.c.dbdx = float3(0.0, 0.0, 0.0);
    t.c.dbdy = float3(0.0, 0.0, 0.0);
    t.c.facing = 1.0;
    t.p = lerp(t.p0, t.p1, along);
    const float3 toward = f.view[2].xyz;
    t.n = toward;
    if (kind == DRAW_SPHERES)
    {
        const float2 rho = sphere_offset(pixel_of(clip_of(clip, t.p0), clip.size), t.draw.size * 0.5, pixel);
        const float lift = sqrt(1.0 - min(dot(rho, rho), 1.0));
        t.n = normalize((f.view[0].xyz * rho.x) + (f.view[1].xyz * rho.y) + (toward * lift));
    }
    t.impostor = true;
    return t;
}

// The surface under a covered pixel: a triangle, or a point or segment in frames that draw them.
Triangle surface_at(Frame f, uint instance_index, uint primitive, uint2 pixel)
{
    if (FRAME_IMPOSTORS && kind_of(draws[instance_draws[instance_index]]) != DRAW_TRIANGLES)
    {
        return impostor_at(f, instance_index, primitive, pixel);
    }
    return triangle_at(f, instance_index, primitive, pixel);
}

// The base color factor times its texture times the vertex color.
float4 base_color_at(Triangle t, Material m)
{
    float4 base_color = m.base_color * sample_slot(t.primitive, t.c, m.base_color_texture);
    if (t.primitive.first_color != NONE)
    {
        base_color *= (color_of(t.primitive.first_color + t.local.x) * t.c.b.x) +
                      (color_of(t.primitive.first_color + t.local.y) * t.c.b.y) +
                      (color_of(t.primitive.first_color + t.local.z) * t.c.b.z);
    }
    return base_color;
}

// The tangent frame at a triangle's pixel. `plain` is the facing normal.
TangentFrame tangent_frame(Triangle t, Material m, VertexNormal normal, float3 plain)
{
    TangentFrame frame = unmapped(plain);
    if (SCENE_TANGENTS && (m.flags.x & MATERIAL_TANGENTS) != 0 && t.primitive.first_tangent != NONE)
    {
        const uint3 at = (t.c.vertex - t.primitive.first_vertex + t.primitive.first_tangent) * 16;
        const float4 tangent = (asfloat(tangents.Load4(at.x)) * t.c.b.x) + (asfloat(tangents.Load4(at.y)) * t.c.b.y) +
                               (asfloat(tangents.Load4(at.z)) * t.c.b.z);
        // Under a mirror the cofactor normal points inward and the facing turns it back out. The
        // rows do not flip the tangent, so it takes the determinant's sign here for the facing to
        // undo. w cross(n, t) is unchanged by flipping both n and t and then takes the facing's
        // flip, which is the sign the mirror gives the mesh's bitangent turned by the rows: the
        // stored w stays.
        const float3 r0 = t.instance.rows[0].xyz;
        const float3 r1 = t.instance.rows[1].xyz;
        const float3 r2 = t.instance.rows[2].xyz;
        const Cofactors cofactors = cofactors_of(t.instance);
        // Scaled as the normals are, so its length stays in range.
        const float handed = dot(r0, cofactors.rows[0]) < 0.0 ? -cofactors.scale : cofactors.scale;
        const float3 turned = float3(dot(r0, tangent.xyz), dot(r1, tangent.xyz), dot(r2, tangent.xyz)) * handed;
        // MikkTSpace's per-pixel form reads the interpolated normal and tangent at their lengths in
        // the mesh, so the instance's matrices may turn them but not scale them. Flat shading's
        // tangent frame takes the geometric normal.
        const float length_ratio = dot(normal.interpolated, normal.interpolated) / dot(normal.carried, normal.carried);
        frame.n = normal.smooth ? normal.carried * sqrt(length_ratio) : normalize(normal.geometric);
        frame.t = turned * sqrt(dot(tangent.xyz, tangent.xyz) / max(dot(turned, turned), 1e-30));
        frame.w = tangent.w < 0.0 ? -1.0 : 1.0;
        frame.facing = t.c.facing;
        frame.usable = true;
    }
    return frame;
}

LayerInputs layer_inputs(Frame f, Triangle t, Material m, TangentFrame frame)
{
    LayerInputs layers;
    layers.frame = frame;
    layers.primitive = t.primitive;
    layers.c = t.c;
    layers.mask = m.flags.y & SCENE_LAYERS;
    layers.blocks = m.flags.y;
    layers.offset = m.flags.z;
    layers.texture_count = f.slots.z;
    return layers;
}

// The transmission factor at the surface, 0 without the layer.
float transmission_at(Frame f, Triangle t, Material m)
{
    const LayerInputs layers = layer_inputs(f, t, m, unmapped(float3(0.0, 0.0, 0.0)));
    if (!has_layer(layers.mask, LAYER_TRANSMISSION))
    {
        return 0.0;
    }
    return transmission_fetch(layers, layer_block(layers, LAYER_TRANSMISSION));
}

// A ray refracted through the volume: camera-relative from the surface to the volume's far side, and the
// share of light the volume lets through along it.
struct Crossing
{
    float3 ray;
    float3 attenuation;
};

Crossing crossing_at(Surface s, float ior, Cofactors cofactors, float determinant)
{
    const float3 d = refraction_direction(s.n, s.v, ior);
    const float path =
        world_thickness(s.thickness, cofactors.rows[0], cofactors.rows[1], cofactors.rows[2], determinant, d);
    Crossing out;
    out.ray = d * path;
    out.attenuation = volume_attenuation(s.attenuation_color, s.attenuation_distance, path);
    return out;
}

// How far a refracted ray moves what lies behind the surface.
struct Refraction
{
    float2 offset;
    bool ahead; // whether the ray ends in front of the eye
};

// The render-pixel offset from camera-relative point `p` to `p + ray` on screen: 0 when the ray's
// end is behind the eye's plane or within a thousandth of `p`'s distance to it, and kept within twice the render's larger side.
Refraction refraction_offset(Frame f, float3 p, float3 ray)
{
    Refraction out;
    out.offset = float2(0.0, 0.0);
    const Clip clip = clip_of_frame(f);
    const float3 entry = clip_of(clip, p);
    const float3 exit = clip_of(clip, p + ray);
    out.ahead = exit.z > entry.z * 1e-3;
    if (out.ahead)
    {
        const float limit = 2.0 * max(clip.size.x, clip.size.y);
        out.offset = clamp(pixel_of(exit, clip.size) - pixel_of(entry, clip.size), -limit, limit);
    }
    return out;
}

// The reconstructed surface shaded as its material, the frame's lights and the frame's style say.
// Without `lit` it stops at the base color, as multiply-mode fragments store it in every style.
// `ao` is the pixel's ambient visibility, read with FRAME_AO only.
Shaded shade_surface(Frame f, Triangle t, uint instance_index, bool lit, bool opacity, float ao)
{
    const Primitive primitive = t.primitive;
    const Instance instance = t.instance;
    const uint3 local = t.local;
    const float3 p0 = t.p0;
    const float3 p1 = t.p1;
    const float3 p2 = t.p2;
    const Corners c = t.c;
    const float3 p = t.p;

    const Material m = materials[t.draw.material];
    Shaded out;
    out.weight = float3(0.0, 0.0, 0.0);
    out.offset = float2(0.0, 0.0);
    out.blur = 0.0;
    out.red = float2(0.0, 0.0);
    out.blue = float2(0.0, 0.0);
    // The Solid and Unlit styles show transmission as the style's color over the background tinted
    // by the albedo they show, unrefracted.
    if (lit && FRAME_STYLE == STYLE_SOLID)
    {
        out.opacity = opacity ? opacity_at(m, primitive, c, local) : 1.0;
        const float3 n =
            t.impostor ? t.n : facing_normal(vertex_normal(instance, local + primitive.first_normal, c, p0, p1, p2), c);
        out.color = solid_radiance(f, m, instance_index, n, p, ao);
        const float transmission = transmission_at(f, t, m);
        out.weight = transmission * (SOLID_COLOR == COLOR_MATERIAL ? m.base_color.xyz : float3(1.0, 1.0, 1.0));
        out.color *= 1.0 - transmission;
        return out;
    }
    const float4 base_color = base_color_at(t, m);
    out.color = base_color.xyz;
    out.opacity = opacity ? opacity_at(m, primitive, c, local) : 1.0;
    if (lit && FRAME_STYLE == STYLE_UNLIT)
    {
        const float transmission = transmission_at(f, t, m);
        out.weight = transmission * base_color.xyz;
        out.color *= 1.0 - transmission;
        return out;
    }
    if (!lit || (SCENE_UNLIT && (m.flags.x & MATERIAL_UNLIT) != 0))
    {
        return out;
    }

    Surface s;
    TangentFrame frame = unmapped(t.n);
    if (!t.impostor)
    {
        const VertexNormal normal = vertex_normal(instance, local + primitive.first_normal, c, p0, p1, p2);
        frame = tangent_frame(t, m, normal, facing_normal(normal, c));
    }
    s.n = mapped_normal(frame, primitive, c, m.normal_texture, m.metallic_roughness.z);
    // Shadow lookups offset the receiver along the normal before normal mapping.
    const float3 surface_normal = frame.plain;
    const float3 q = p + f.eye_from_anchor.xyz;
    s.v = f.eye_direction.w > 0.5 ? f.eye_direction.xyz : normalize(-p);

    s.albedo = base_color.xyz;
    s.ior = m.emissive_ior.w;
    s.metallic = 0.0;
    const float f0 = f0_from_ior(s.ior);
    s.f0 = float3(f0, f0, f0);
    s.specular_weight = 1.0;
    s.metal_f0 = f0_from_color(s.albedo);
    s.stretched = false;
    s.stretch = {};
    s.rough = false;
    s.diffuse = {};
    s.specular_glossiness = SCENE_SPECULAR_GLOSSINESS && (m.flags.x & MATERIAL_SPECULAR_GLOSSINESS) != 0;
    if (s.specular_glossiness)
    {
        const float4 specular = sample_slot(primitive, c, m.specular_texture);
        s.f0 = f0_from_color(m.specular.xyz * specular.xyz);
        float glossiness = 1.0;
        if ((m.flags.x & MATERIAL_GLOSSINESS_IN_SPECULAR) != 0)
        {
            glossiness = specular.w;
        }
        else if (m.glossiness_texture.info.x != NONE)
        {
            glossiness =
                channel_of(sample_slot(primitive, c, m.glossiness_texture), m.glossiness_texture.info.w);
        }
        // Prep stores 1 - the glossiness factor as the roughness.
        s.roughness = 1.0 - ((1.0 - m.metallic_roughness.y) * glossiness);
    }
    else
    {
        s.metallic = m.metallic_roughness.x;
        if (m.metallic_texture.info.x != NONE)
        {
            s.metallic *= channel_of(sample_slot(primitive, c, m.metallic_texture), m.metallic_texture.info.w);
        }
        s.roughness = m.metallic_roughness.y;
        if (m.roughness_texture.info.x != NONE)
        {
            s.roughness *= channel_of(sample_slot(primitive, c, m.roughness_texture), m.roughness_texture.info.w);
        }
    }
    s.occlusion = 1.0;
    if (SCENE_OCCLUSION && m.occlusion_texture.info.x != NONE)
    {
        s.occlusion = occlusion_weight(
            channel_of(sample_slot(primitive, c, m.occlusion_texture), m.occlusion_texture.info.w),
            m.metallic_roughness.w);
    }
    const float3 emissive = m.emissive_ior.xyz * sample_slot(primitive, c, m.emissive_texture).xyz;

    const LayerValues fetched = fetch_layers(layer_inputs(f, t, m, frame));
    s.diffuse_weight = 1.0;
    s.transmission = 0.0;
    s.thickness = 0.0;
    s.attenuation_distance = 0.0;
    s.attenuation_color = float3(1.0, 1.0, 1.0);
    s.attenuation = float3(1.0, 1.0, 1.0);
    s.spread = 0.0;
    s.through = float3(0.0, 0.0, 0.0);
    s.remainder = 1.0;
    s.sheen_color = float3(0.0, 0.0, 0.0);
    s.sheen_lobe = {};
    s.sheen_albedo = 0.0;
    s.coat_n = float3(0.0, 0.0, 0.0);
    s.coat_roughness = 0.0;
    s.coat_weight = 0.0;
    s.coat_transmittance = float3(1.0, 1.0, 1.0);
    surface_hooks(fetched, s);
    const bool transmissive = has_layer(fetched.mask, LAYER_TRANSMISSION);
    const bool diffuses = has_layer(fetched.mask, LAYER_DIFFUSE_TRANSMISSION);
    // Only draws of such materials are, so other pipelines drop the test.
    const bool lifted = diffuses && (t.draw.flags & DRAW_LIFTED) != 0;
    const bool disperses = has_layer(fetched.mask, LAYER_DISPERSION);
    // The refracted ray through the volume to its far side, camera-relative; 0 on thin surfaces. Where the
    // volume disperses, red and blue light have their own.
    float3 ray = float3(0.0, 0.0, 0.0);
    float3 red_ray = float3(0.0, 0.0, 0.0);
    float3 blue_ray = float3(0.0, 0.0, 0.0);
    if ((transmissive || diffuses) && has_layer(fetched.mask, LAYER_VOLUME))
    {
        const Cofactors cofactors = cofactors_of(instance);
        // The power of two in the cofactors divides out.
        const float determinant = dot(instance.rows[0].xyz, cofactors.rows[0]);
        if (transmissive)
        {
            const Crossing green = crossing_at(s, s.ior, cofactors, determinant);
            ray = green.ray;
            s.attenuation = green.attenuation;
            if (disperses)
            {
                // From a strength of 40 on red stops at the ior of a vacuum. What lies beyond red in the spectrum
                // passes it from 20 on, which no real material reaches.
                const Crossing red = crossing_at(s, max(s.ior - s.spread, 1.0), cofactors, determinant);
                const Crossing blue = crossing_at(s, s.ior + s.spread, cofactors, determinant);
                red_ray = red.ray;
                blue_ray = blue.ray;
                s.attenuation.x = red.attenuation.x;
                s.attenuation.z = blue.attenuation.z;
            }
        }
        if (diffuses)
        {
            // Scattered light crosses the volume in every direction; straight through stands for all of them.
            const float depth = world_thickness(
                s.thickness, cofactors.rows[0], cofactors.rows[1], cofactors.rows[2], determinant, s.n);
            s.through *= volume_attenuation(s.attenuation_color, s.attenuation_distance, depth);
        }
    }

    Sent sent;
    sent.color = float3(0.0, 0.0, 0.0);
    sent.behind = float3(0.0, 0.0, 0.0);
    sent.sheen = float3(0.0, 0.0, 0.0);
    sent.arriving = float3(0.0, 0.0, 0.0);
    sent.coat = float3(0.0, 0.0, 0.0);
    sent.background = float3(0.0, 0.0, 0.0);
    float3 ambient = float3(0.0, 0.0, 0.0);
    for (uint i = 0; i < f.counts.z; ++i)
    {
        const Light light = lights[i];
        if (light.kind.x == LIGHT_AMBIENT)
        {
            ambient += light.radiance.xyz;
            continue;
        }
        Incident in = incident(light, p, s.n);
        // The light both kinds of transmission let through: it may arrive from behind the surface.
        float3 either = in.radiance;
        const uint map = light.kind.w;
        if (FRAME_SHADOWS && map != NONE)
        {
            // A receiver facing away from the light is in its own shadow, and one the light does
            // not reach takes nothing from it either way.
            const float facing = dot(surface_normal, in.l);
            if (transmissive || diffuses)
            {
                // Transmission's receiver faces the light, from whichever side it is on.
                const float3 toward = facing < 0.0 ? -surface_normal : surface_normal;
                const float vis = any(in.radiance > 0.0)
                                      ? shadow_visibility(shadow_maps[map], q, toward, abs(facing), lifted)
                                      : 0.0;
                either = in.radiance * vis;
                in.radiance *= facing > 0.0 ? vis : 0.0;
            }
            else
            {
                const bool reached = facing > 0.0 && any(in.radiance > 0.0);
                in.radiance *= reached ? shadow_visibility(shadow_maps[map], q, surface_normal, facing, false) : 0.0;
                either = in.radiance;
            }
        }
        sent.color += reflected(s, in.l, in.radiance);
        if ((fetched.mask & LOBE_LAYERS) != 0)
        {
            LayerLight arriving;
            arriving.l = in.l;
            arriving.shifted = in.l;
            arriving.front = in.radiance;
            arriving.either = either;
            // Point and spot lights shine through from the volume's far side; directional ones
            // are at infinity, where the shift is nothing.
            if (transmissive && light.kind.x != LIGHT_DIRECTIONAL)
            {
                const float3 to_light = light.position.xyz - (p + ray);
                const float length2 = dot(to_light, to_light);
                arriving.shifted = length2 > 0.0 ? to_light * rsqrt(length2) : in.l;
            }
            lobe_hooks(fetched, s, arriving, sent);
        }
    }

    // Ambient lights are indirect light: the occlusion weight applies to them as to the image light.
    // Ambient occlusion and an occlusion texture find the same creases, so the smaller one wins
    // rather than their product.
    const float occlusion = FRAME_AO ? min(s.occlusion, ao) : s.occlusion;
    const float3 even = is_rough(s) ? s.diffuse.even : s.albedo;
    const float3 diffuse =
        s.specular_glossiness ? specular_glossiness_diffuse(s.albedo, s.f0) : even * (1.0 - s.metallic);
    sent.color += ambient * diffuse * (s.diffuse_weight * occlusion);
    if (diffuses)
    {
        // Occlusion measures the near side, but stands for the far one too, as in Khronos' renderer.
        sent.color += ambient * s.through * occlusion;
    }
    sent.color += emissive;
    const bool sheen = (SCENE_LAYERS & (1u << LAYER_SHEEN)) != 0;
    if (sheen)
    {
        sent.arriving = ambient * occlusion;
    }

    if (f.counts.w != 0)
    {
        const float roughness = image_roughness(s);
        const float n_dot_v = clamp(dot(s.n, s.v), 1e-4, 1.0);
        float3 prefiltered = float3(0.0, 0.0, 0.0);
        if (is_stretched(s))
        {
            prefiltered = stretched_reflection(f, s);
        }
        else
        {
            prefiltered = environment_reflection(f, s.v, s.n, roughness);
        }
        const float2 table = bindless_texture(f.slots.y)
                                 .SampleLevel(bindless_sampler(TRILINEAR_CLAMP_SAMPLER), float2(n_dot_v, roughness), 0.0)
                                 .xy;
        const float3 turned = to_environment(f, s.n);
        const float3 turned_v = to_environment(f, s.v);
        float3 irradiance = sh_irradiance(sh_of(f.irradiance), turned);
        float3 leaning = float3(0.0, 0.0, 0.0);
        if (is_rough(s))
        {
            leaning = rough_sh_irradiance(sh_of(f.irradiance), turned, turned_v);
        }
        float3 rear = float3(0.0, 0.0, 0.0);
        if (diffuses)
        {
            rear = sh_irradiance(sh_of(f.irradiance), -turned);
        }
        if (FRAME_SHADOWS && f.shadows.y != NONE)
        {
            // The derived light's part of the diffuse environment term, shadowed.
            const ShadowMapRecord m = shadow_maps[f.shadows.y];
            const float vis = shadow_visibility(m, q, surface_normal, dot(surface_normal, -m.light.xyz), lifted);
            irradiance = split_irradiance(irradiance, sh_irradiance(sh_of(f.ambient), turned), vis);
            if (is_rough(s))
            {
                leaning = split_irradiance(leaning, rough_sh_irradiance(sh_of(f.ambient), turned, turned_v), vis);
            }
            if (diffuses)
            {
                const float behind = shadow_visibility(m, q, -surface_normal, dot(surface_normal, m.light.xyz), lifted);
                rear = split_irradiance(rear, sh_irradiance(sh_of(f.ambient), -turned), behind);
            }
        }
        float3 image = float3(0.0, 0.0, 0.0);
        if (s.specular_glossiness)
        {
            image = ibl_radiance_specular(s.albedo, s.f0, roughness, n_dot_v, table.x, table.y, prefiltered, irradiance);
        }
        else
        {
            const float3 diffused = is_rough(s) ? rough_diffuse_radiance(s.diffuse, irradiance, leaning)
                                                : s.albedo * (irradiance * (1.0 / PI));
            image = ibl_radiance(diffused, s.metal_f0, s.metallic, roughness, s.f0, s.specular_weight, n_dot_v,
                                 table.x, table.y, prefiltered, irradiance, s.diffuse_weight);
        }
        sent.color += image * f.scales.x * occlusion;
        if (diffuses)
        {
            sent.behind += rear * (f.scales.x * occlusion / PI);
        }
        if (sheen)
        {
            sent.arriving += irradiance * (f.scales.x * occlusion / PI);
        }
        image_hooks(fetched, f, s, occlusion, sent);
    }

    if (transmissive || diffuses)
    {
        // The share of the light from behind that the specular lobe leaves, read from the BRDF table with or
        // without image light.
        const float roughness = image_roughness(s);
        const float n_dot_v = clamp(dot(s.n, s.v), 1e-4, 1.0);
        const float2 table = bindless_texture(f.slots.y)
                                 .SampleLevel(bindless_sampler(TRILINEAR_CLAMP_SAMPLER), float2(n_dot_v, roughness), 0.0)
                                 .xy;
        s.remainder = dielectric_remainder(roughness, s.f0, s.specular_weight, n_dot_v, table.x, table.y);
    }
    if (transmissive)
    {
        const float3 tint = s.albedo * s.attenuation;
        sent.background = saturate(tint * ((1.0 - s.metallic) * s.transmission * s.remainder * occlusion));
        const Refraction green = refraction_offset(f, p, ray);
        out.offset = green.offset;
        if (disperses)
        {
            const Refraction red = refraction_offset(f, p, red_ray);
            const Refraction blue = refraction_offset(f, p, blue_ray);
            if (red.ahead && green.ahead && blue.ahead)
            {
                out.red = red.offset - green.offset;
                out.blue = blue.offset - green.offset;
            }
        }
        out.blur = apply_ior_to_roughness(s.roughness, s.ior);
    }
    result_hooks(fetched, s, sent);
    out.color = sent.color;
    out.weight = sent.background;
    return out;
}

// The surface of triangle `triangle` of draw-instance `instance_index` at `pixel`, reconstructed
// and shaded: the opaque pass and transparent fragments both run this.
Shaded shade_triangle(Frame f, uint instance_index, uint triangle, uint2 pixel, bool lit, bool opacity, float ao = 1.0)
{
    return shade_surface(f, triangle_at(f, instance_index, triangle, pixel), instance_index, lit, opacity, ao);
}

bool writes_overlay()
{
    return FRAME_INSPECT != 0 || FRAME_EDGES || FRAME_BACK_FACES;
}

// The inspection view's color at the reconstructed surface, a linear display value. Each view of
// frame::Inspect has its case here.
float3 inspect_color(Triangle t)
{
    const Material m = materials[t.draw.material];
    if (FRAME_INSPECT == INSPECT_BASE_COLOR)
    {
        return base_color_at(t, m).xyz;
    }
    if (FRAME_INSPECT == INSPECT_NORMALS && t.impostor)
    {
        return normal_view_color(t.n);
    }
    if (FRAME_INSPECT == INSPECT_NORMALS)
    {
        const VertexNormal normal =
            vertex_normal(t.instance, t.local + t.primitive.first_normal, t.c, t.p0, t.p1, t.p2);
        const TangentFrame frame = tangent_frame(t, m, normal, facing_normal(normal, t.c));
        return normal_view_color(
            mapped_normal(frame, t.primitive, t.c, m.normal_texture, m.metallic_roughness.z));
    }
    // The UV checker shows a UV set without the slots' transforms.
    const uint first = uv_sets[t.primitive.first_uv_set + t.primitive.uv_set_count];
    if (first == NONE)
    {
        return float3(UV_CHECKER_GRAY, UV_CHECKER_GRAY, UV_CHECKER_GRAY);
    }
    const float2 t0 = asfloat(uvs.Load2((first + t.local.x) * 8));
    const float2 t1 = asfloat(uvs.Load2((first + t.local.y) * 8));
    const float2 t2 = asfloat(uvs.Load2((first + t.local.z) * 8));
    const float2 uv = (t0 * t.c.b.x) + (t1 * t.c.b.y) + (t2 * t.c.b.z);
    const float2 ddx = (t0 * t.c.dbdx.x) + (t1 * t.c.dbdx.y) + (t2 * t.c.dbdx.z);
    const float2 ddy = (t0 * t.c.dbdy.x) + (t1 * t.c.dbdy.y) + (t2 * t.c.dbdy.z);
    return uv_checker_color(uv.x, uv.y, max(abs(ddx.x), abs(ddy.x)), max(abs(ddx.y), abs(ddy.y)));
}

// The eye sees the triangle's back as authored: the screen winding, undone for a mirroring draw.
bool back_facing(Triangle t)
{
    return (mirrored(t.draw) ? -t.c.facing : t.c.facing) < 0.0;
}

// The coverage of the triangle's real edges at the pixel: bit i of its edge mask marks the edge
// from corner i to corner (i + 1) % 3, where corner (i + 2) % 3's barycentric is 0.
float edge_coverage(Frame f, Triangle t)
{
    const uint at = t.primitive.first_edge + t.index;
    const uint mask = (edge_masks.Load(at & ~3u) >> ((at & 3u) * 8u)) & 0xFFu;
    const float half_width = f.edge.w * 0.5;
    float e = 0.0;
    if ((mask & 1u) != 0)
    {
        e = max(e, line_coverage(edge_distance(t.c.b.z, t.c.dbdx.z, t.c.dbdy.z), half_width));
    }
    if ((mask & 2u) != 0)
    {
        e = max(e, line_coverage(edge_distance(t.c.b.x, t.c.dbdx.x, t.c.dbdy.x), half_width));
    }
    if ((mask & 4u) != 0)
    {
        e = max(e, line_coverage(edge_distance(t.c.b.y, t.c.dbdx.y, t.c.dbdy.y), half_width));
    }
    return e;
}

// Premultiplied `src` over `dst`.
float4 over(float4 dst, float4 src)
{
    return src + (dst * (1.0 - src.w));
}

// Covered pixels carry the overlay in the radiance target's alpha, which only post.slang reads.
// Under an inspection view the pixel stores the composited overlay's display color with T = 0, in
// place of radiance. Otherwise a covered pixel with overlay coverage stores its radiance with alpha
// -(1 + q + 1024 b): q is the edge coverage times 1023, rounded, and b is 1 on a back face with the
// highlight on. Every such value is an integer of at most 2048, exact in half precision. Points and
// segments take no edges and no highlight.
[shader("compute")]
[numthreads(8, 8, 1)]
void shade(uint3 id: SV_DispatchThreadID)
{
    const Frame f = frames[0];
    if (id.x >= f.counts.x || id.y >= f.counts.y)
    {
        return;
    }
    const uint2 hit = ids[id.xy];
    if (hit.x == NO_GEOMETRY)
    {
        radiance[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    const float ao = FRAME_AO ? float(ao_codes[id.xy]) / 255.0 : 1.0;
    if (FRAME_GROUND && hit.x == GROUND)
    {
        radiance[id.xy] = float4(0.0, 0.0, 0.0, 1.0 - ground_shadow_at(f, clip_of_frame(f), id.xy, hit.y, ao));
        return;
    }
    const Triangle t = surface_at(f, hit.x, hit.y, id.xy);
    if (!writes_overlay())
    {
        const Shaded shaded = shade_surface(f, t, hit.x, true, false, ao);
        radiance[id.xy] = float4(stored(shaded.color), 0.0);
        return;
    }
    const bool tinted = FRAME_BACK_FACES && !t.impostor && back_facing(t);
    const float e = FRAME_EDGES && !t.impostor ? edge_coverage(f, t) : 0.0;
    if (FRAME_INSPECT != 0)
    {
        // The view, the highlight and the edges composite in that order.
        float4 o = float4(inspect_color(t), 1.0);
        if (tinted)
        {
            const float3 tint = float3(BACK_FACE_TINT_R, BACK_FACE_TINT_G, BACK_FACE_TINT_B);
            o = over(o, float4(tint * BACK_FACE_COVERAGE, BACK_FACE_COVERAGE));
        }
        if (FRAME_EDGES)
        {
            o = over(o, float4(f.edge.xyz * e, e));
        }
        radiance[id.xy] = float4(o.xyz, 0.0);
        return;
    }
    const Shaded shaded = shade_surface(f, t, hit.x, true, false, ao);
    const float q = floor((e * 1023.0) + 0.5);
    const float b = tinted ? 1.0 : 0.0;
    const float code = q + b > 0.0 ? -(1.0 + q + (1024.0 * b)) : 0.0;
    radiance[id.xy] = float4(stored(shaded.color), code);
}
