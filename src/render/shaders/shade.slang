// Opaque shading (PLAN 5.4), one thread per render pixel: the visibility buffer's surface is
// reconstructed from its id, its material evaluated, its radiance lit by the frame's punctual
// lights and the environment and passed through the material's shading layers, and written with
// transmittance 0 (PLAN 5.9). Empty pixels get L = 0 and T = 1; the post pass draws the background
// there. Bindings and layouts match src/render/gpu/shading.h, shading.cpp, scene_geometry.h and
// scene_materials.h.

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
#include "shared/sh.slang"
#include "shared/lights.slang"
#include "shared/material.slang"
#include "shared/lightmap.slang"
#include "shared/shadow.slang"

// gpu::NO_GEOMETRY and SceneGeometry::NONE.
static const uint NO_GEOMETRY = 0xFFFFFFFF;
static const uint NONE = 0xFFFFFFFF;
// frame::LightType and prep::Channel.
static const uint LIGHT_DIRECTIONAL = 0;
static const uint LIGHT_SPOT = 2;
static const uint LIGHT_AMBIENT = 3;
static const uint CHANNEL_R = 0;
static const uint CHANNEL_G = 1;
static const uint CHANNEL_B = 2;
static const uint CHANNEL_A = 3;
// gpu::MATERIAL_UNLIT, MATERIAL_SPECULAR_GLOSSINESS and MATERIAL_GLOSSINESS_IN_SPECULAR.
static const uint MATERIAL_UNLIT = 1;
static const uint MATERIAL_SPECULAR_GLOSSINESS = 2;
static const uint MATERIAL_GLOSSINESS_IN_SPECULAR = 4;
// The scene's material features (gpu::ShadeFeatures), set per pipeline variant: code for a
// feature no material uses compiles out.
[vk::constant_id(0)] const bool SCENE_UNLIT = true;
[vk::constant_id(1)] const bool SCENE_SPECULAR_GLOSSINESS = true;
[vk::constant_id(2)] const bool SCENE_NORMAL_MAPS = true;
[vk::constant_id(3)] const bool SCENE_OCCLUSION = true;
[vk::constant_id(4)] const uint SCENE_LAYERS = 0xFFFFFFFF;
// prep::SPECULAR_LEVELS: level k of the specular cube holds roughness k / 5.
static const float SPECULAR_LEVELS = 6.0;
// gpu::TRILINEAR_CLAMP_SAMPLER: the specular cube's levels and the BRDF table.
static const uint TRILINEAR_CLAMP_SAMPLER = 2;
// The largest half float: HDR values are clamped to it before any store (PLAN 5.1).
static const float HALF_MAX = 65504.0;

struct Frame
{
    float4 clip[3];        // rows x, y and w of projection times view
    float4 eye_direction;  // toward the eye; w 1 when orthographic
    float4 environment[3]; // camera-relative to environment rotation, by rows
    float4 irradiance[9];  // radiance SH of the environment
    uint4 counts;          // width, height, lights, image-based light on
    uint4 slots;           // specular cube, BRDF table, texture table size
    float4 scales;         // environment intensity
};

struct Primitive
{
    uint first_vertex;
    uint first_index;
    uint first_color;
    uint first_uv_set;
    uint uv_set_count;
    uint first_tangent;
    uint unused0;
    uint unused1;
};

struct Draw
{
    uint primitive;
    uint material;
    uint unused0;
    uint unused1;
};

struct Slot
{
    uint4 info; // bindless image (NONE without a texture), sampler slot, UV set, channel
    float4 u_row;
    float4 v_row;
};

struct Material
{
    float4 base_color;
    float4 emissive_ior;
    float4 metallic_roughness; // metallic, roughness, normal scale, occlusion strength
    float4 specular;           // specular-glossiness F0
    uint4 flags;               // MATERIAL_ bits, layer mask, layer offset
    Slot base_color_texture;
    Slot metallic_texture;
    Slot roughness_texture;
    Slot emissive_texture;
    Slot normal_texture;
    Slot occlusion_texture;
    Slot specular_texture;
    Slot glossiness_texture;
};

struct Light
{
    float4 radiance;
    float4 position;    // w: range, 0 when unbounded
    float4 direction;   // the way the light travels; w: cosine of the outer cone
    float4 attenuation; // w: cosine of the inner cone
    uint4 kind;         // type, decay, has attenuation
};

// frame::InstanceTransform: a row-major 3x4 transform to camera-relative space.
struct Instance
{
    float4 rows[3];
};

[[vk::binding(0, 0)]] ByteAddressBuffer positions;
[[vk::binding(1, 0)]] StructuredBuffer<Instance> instances;
[[vk::binding(3, 0)]] ByteAddressBuffer indices;
[[vk::binding(4, 0)]] ByteAddressBuffer normals;
[[vk::binding(5, 0)]] ByteAddressBuffer colors;
[[vk::binding(6, 0)]] ByteAddressBuffer uvs;
[[vk::binding(7, 0)]] StructuredBuffer<Primitive> primitives;
[[vk::binding(8, 0)]] StructuredBuffer<uint> uv_sets;
[[vk::binding(9, 0)]] StructuredBuffer<Draw> draws;
[[vk::binding(10, 0)]] StructuredBuffer<uint> instance_draws;
[[vk::binding(11, 0)]] StructuredBuffer<Material> materials;
[[vk::binding(12, 0)]] StructuredBuffer<Light> lights;
[[vk::binding(13, 0)]] StructuredBuffer<Frame> frames;
[[vk::binding(14, 0)]] ByteAddressBuffer tangents;
// Per prepared texture: its sRGB view, linear view and sampler slots (gpu::TextureRecord).
[[vk::binding(15, 0)]] StructuredBuffer<uint4> texture_table;
[[vk::binding(16, 0)]] StructuredBuffer<uint> layer_table;
// gpu::ID_BINDING and gpu::RADIANCE_BINDING.
[[vk::binding(33, 0)]] [format("rg32ui")] RWTexture2D<uint2> ids;
[[vk::binding(34, 0)]] [format("rgba16f")] RWTexture2D<float4> radiance;
// The bindless table holds flat and cube textures in one array of sampled images, so it is
// declared once per kind; the build allows the overlap (CMakeLists.txt).
[[vk::binding(0, 1)]] Texture2D<float4> textures[];
[[vk::binding(0, 1)]] TextureCube<float4> cubes[];
[[vk::binding(1, 1)]] SamplerState samplers[];

// A triangle's corners and the pixel's perspective-correct barycentrics with their derivatives
// along the pixel x and y axes (PLAN 5.4.1).
struct Corners
{
    uint3 vertex; // indices into the vertex streams
    float3 b;
    float3 dbdx;
    float3 dbdy;
    float facing; // 1 when the corners wind counterclockwise on screen, else -1
};

float3 position_of(uint vertex)
{
    return asfloat(positions.Load3(vertex * 12));
}

float3 transformed(Instance t, float3 p)
{
    const float4 local = float4(p, 1.0);
    return float3(dot(t.rows[0], local), dot(t.rows[1], local), dot(t.rows[2], local));
}

// The homogeneous 2D clip position (x, y, w) of a camera-relative point.
float3 clip_of(Frame f, float3 p)
{
    const float4 h = float4(p, 1.0);
    return float3(dot(f.clip[0], h), dot(f.clip[1], h), dot(f.clip[2], h));
}

// Barycentrics from the homogeneous edge functions (Olano and Greer 1997): with clip corners c,
// lambda_i = (c_j x c_k) . (ndc x, ndc y, 1), and b = lambda / sum(lambda) is perspective-correct
// without dividing by w. The determinant c_0 . (c_1 x c_2) has the sign of the screen-space area
// for corners in front of the eye and for orthographic views alike.
Corners corners_of(Frame f, float3 p0, float3 p1, float3 p2, uint2 pixel)
{
    const float3 c0 = clip_of(f, p0);
    const float3 c1 = clip_of(f, p1);
    const float3 c2 = clip_of(f, p2);
    const float3 e0 = cross(c1, c2);
    const float3 e1 = cross(c2, c0);
    const float3 e2 = cross(c0, c1);
    const float2 size = float2(f.counts.xy);
    const float2 center = float2(pixel) + 0.5;
    const float3 ndc = float3((2.0 * center.x / size.x) - 1.0, 1.0 - (2.0 * center.y / size.y), 1.0);
    const float3 lambda = float3(dot(e0, ndc), dot(e1, ndc), dot(e2, ndc));
    const float sum = lambda.x + lambda.y + lambda.z;
    const float3 dlambda_du = float3(e0.x, e1.x, e2.x);
    const float3 dlambda_dv = float3(e0.y, e1.y, e2.y);
    Corners out;
    out.b = lambda / sum;
    const float3 db_du = (dlambda_du - (out.b * (dlambda_du.x + dlambda_du.y + dlambda_du.z))) / sum;
    const float3 db_dv = (dlambda_dv - (out.b * (dlambda_dv.x + dlambda_dv.y + dlambda_dv.z))) / sum;
    // NDC x grows 2 / width per pixel to the right, NDC y shrinks 2 / height per pixel down.
    out.dbdx = db_du * (2.0 / size.x);
    out.dbdy = db_dv * (-2.0 / size.y);
    out.facing = dot(c0, e0) >= 0.0 ? 1.0 : -1.0;
    return out;
}

// A texture coordinate with its pixel derivatives.
struct Uv
{
    float2 uv;
    float2 ddx;
    float2 ddy;
};

// The slot's UV set at the pixel through the slot's transform, as sampling coordinates: the
// scene's UVs are v-up and image rows run top to bottom. A set the primitive lacks reads (0, 0).
Uv uv_of(Primitive primitive, Corners c, Slot slot)
{
    Uv out;
    out.uv = float2(0.0, 0.0);
    out.ddx = float2(0.0, 0.0);
    out.ddy = float2(0.0, 0.0);
    const uint set = slot.info.z;
    const uint first = set < primitive.uv_set_count ? uv_sets[primitive.first_uv_set + set] : NONE;
    if (first != NONE)
    {
        const float2 t0 = asfloat(uvs.Load2((first + c.vertex.x - primitive.first_vertex) * 8));
        const float2 t1 = asfloat(uvs.Load2((first + c.vertex.y - primitive.first_vertex) * 8));
        const float2 t2 = asfloat(uvs.Load2((first + c.vertex.z - primitive.first_vertex) * 8));
        out.uv = (t0 * c.b.x) + (t1 * c.b.y) + (t2 * c.b.z);
        out.ddx = (t0 * c.dbdx.x) + (t1 * c.dbdx.y) + (t2 * c.dbdx.z);
        out.ddy = (t0 * c.dbdy.x) + (t1 * c.dbdy.y) + (t2 * c.dbdy.z);
    }
    const float u = dot(slot.u_row.xyz, float3(out.uv, 1.0));
    const float v = dot(slot.v_row.xyz, float3(out.uv, 1.0));
    Uv mapped;
    mapped.uv = float2(u, 1.0 - v);
    mapped.ddx = float2(dot(slot.u_row.xy, out.ddx), -dot(slot.v_row.xy, out.ddx));
    mapped.ddy = float2(dot(slot.u_row.xy, out.ddy), -dot(slot.v_row.xy, out.ddy));
    return mapped;
}

// The slot's texel at the pixel, with the gradients of the analytic UV derivatives; 1 without a
// texture.
float4 sample_slot(Primitive primitive, Corners c, Slot slot)
{
    if (slot.info.x == NONE)
    {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    const Uv t = uv_of(primitive, c, slot);
    return textures[NonUniformResourceIndex(slot.info.x)].SampleGrad(
        samplers[NonUniformResourceIndex(slot.info.y)], t.uv, t.ddx, t.ddy);
}

float channel_of(float4 texel, uint channel)
{
    switch (channel)
    {
    case CHANNEL_R:
        return texel.x;
    case CHANNEL_G:
        return texel.y;
    case CHANNEL_B:
        return texel.z;
    case CHANNEL_A:
        return texel.w;
    default:
        return dot(texel.xyz, float3(0.2126, 0.7152, 0.0722)); // Rec. 709 luminance
    }
}

float4 color_of(uint index)
{
    const uint2 packed = colors.Load2(index * 8);
    const uint4 unorm = uint4(packed.x & 0xFFFF, packed.x >> 16, packed.y & 0xFFFF, packed.y >> 16);
    return float4(unorm) / 65535.0;
}

// The material at the pixel, as lighting and the layer hooks read it.
struct Surface
{
    float3 albedo; // the base color, or specular-glossiness's diffuse color
    float metallic;
    float roughness;
    float ior;
    float3 f0; // specular-glossiness only
    bool specular_glossiness;
    float occlusion; // the weight of indirect light
    float3 n;        // unit, on the eye's side
    float3 v;        // unit, toward the eye
};

// What a layer hook reads besides the surface: the pixel's triangle for its texture slots, the
// material's layer mask and first block, and the texture table's size.
struct LayerInputs
{
    Primitive primitive;
    Corners c;
    uint mask;
    uint offset;
    uint texture_count;
};

#include "layers/layers.slang"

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
    return brdf_direct(s.albedo, s.metallic, s.roughness, s.ior, n_dot_l, n_dot_v, n_dot_h, v_dot_h) * incoming;
}

float3 to_environment(Frame f, float3 d)
{
    return float3(dot(f.environment[0].xyz, d), dot(f.environment[1].xyz, d), dot(f.environment[2].xyz, d));
}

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
    // TODO(5.1a, 5.3a): the Solid and Unlit styles and the inspection views replace this shading.
    const Draw draw = draws[instance_draws[hit.x]];
    const Primitive primitive = primitives[draw.primitive];
    const Instance instance = instances[hit.x];
    const uint3 local = indices.Load3((primitive.first_index + (hit.y * 3)) * 4);
    const uint3 vertex = local + primitive.first_vertex;
    const float3 p0 = transformed(instance, position_of(vertex.x));
    const float3 p1 = transformed(instance, position_of(vertex.y));
    const float3 p2 = transformed(instance, position_of(vertex.z));
    Corners c = corners_of(f, p0, p1, p2, id.xy);
    c.vertex = vertex;
    const float3 p = (p0 * c.b.x) + (p1 * c.b.y) + (p2 * c.b.z);

    const Material m = materials[draw.material];
    float4 base_color = m.base_color * sample_slot(primitive, c, m.base_color_texture);
    if (primitive.first_color != NONE)
    {
        base_color *= (color_of(primitive.first_color + local.x) * c.b.x) +
                      (color_of(primitive.first_color + local.y) * c.b.y) +
                      (color_of(primitive.first_color + local.z) * c.b.z);
    }
    if (SCENE_UNLIT && (m.flags.x & MATERIAL_UNLIT) != 0)
    {
        radiance[id.xy] = float4(min(base_color.xyz, HALF_MAX), 0.0);
        return;
    }

    // The cofactor of the instance's 3x3 carries normals through non-uniform scale. Like the
    // geometric normal, it follows the transformed winding, so the screen-space facing alone turns
    // both toward the eye; a mirrored instance's flip_winding needs no second flip.
    const float3 r0 = instance.rows[0].xyz;
    const float3 r1 = instance.rows[1].xyz;
    const float3 r2 = instance.rows[2].xyz;
    const float3 interpolated = (asfloat(normals.Load3(vertex.x * 12)) * c.b.x) +
                                (asfloat(normals.Load3(vertex.y * 12)) * c.b.y) +
                                (asfloat(normals.Load3(vertex.z * 12)) * c.b.z);
    const float3 carried =
        float3(dot(cross(r1, r2), interpolated), dot(cross(r2, r0), interpolated), dot(cross(r0, r1), interpolated));
    const float3 geometric = cross(p1 - p0, p2 - p0);
    const bool has_normal = dot(carried, carried) > 1e-30;
    // TODO(5.2): look.flat_shading takes the geometric normal.
    Surface s;
    s.n = normalize(has_normal ? carried : geometric) * c.facing;
    if (SCENE_NORMAL_MAPS && m.normal_texture.info.x != NONE && primitive.first_tangent != NONE)
    {
        const uint3 at = (vertex - primitive.first_vertex + primitive.first_tangent) * 16;
        const float4 tangent = (asfloat(tangents.Load4(at.x)) * c.b.x) + (asfloat(tangents.Load4(at.y)) * c.b.y) +
                               (asfloat(tangents.Load4(at.z)) * c.b.z);
        // Under a mirror the cofactor normal points inward and the facing turns it back out. The
        // rows do not flip the tangent, so it takes the determinant's sign here for the facing to
        // undo. w cross(n, t) is unchanged by flipping both n and t and then takes the facing's
        // flip, which is the sign the mirror gives the mesh's bitangent turned by the rows: the
        // stored w stays.
        const float handed = dot(r0, cross(r1, r2)) < 0.0 ? -1.0 : 1.0;
        const float3 turned = float3(dot(r0, tangent.xyz), dot(r1, tangent.xyz), dot(r2, tangent.xyz)) * handed;
        // MikkTSpace's per-pixel form reads the interpolated normal and tangent at their lengths in
        // the mesh, so the instance's matrices may turn them but not scale them.
        const float3 n_mesh = has_normal ? carried * sqrt(dot(interpolated, interpolated) / dot(carried, carried))
                                         : normalize(geometric);
        const float3 t_mesh = turned * sqrt(dot(tangent.xyz, tangent.xyz) / max(dot(turned, turned), 1e-30));
        const float3 texel = sample_slot(primitive, c, m.normal_texture).xyz;
        s.n = normal_mapped(n_mesh, t_mesh, tangent.w < 0.0 ? -1.0 : 1.0, texel, m.metallic_roughness.z) * c.facing;
    }
    s.v = f.eye_direction.w > 0.5 ? f.eye_direction.xyz : normalize(-p);

    s.albedo = base_color.xyz;
    s.ior = m.emissive_ior.w;
    s.metallic = 0.0;
    s.f0 = float3(0.0, 0.0, 0.0);
    s.specular_glossiness = SCENE_SPECULAR_GLOSSINESS && (m.flags.x & MATERIAL_SPECULAR_GLOSSINESS) != 0;
    if (s.specular_glossiness)
    {
        const float4 specular = sample_slot(primitive, c, m.specular_texture);
        s.f0 = m.specular.xyz * specular.xyz;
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

    LayerInputs layers;
    layers.primitive = primitive;
    layers.c = c;
    layers.mask = m.flags.y & SCENE_LAYERS;
    layers.offset = m.flags.z;
    layers.texture_count = f.slots.z;
    const LayerValues fetched = fetch_layers(layers);

    // TODO(4.4a): shadows.
    float3 direct = float3(0.0, 0.0, 0.0);
    float3 ambient = float3(0.0, 0.0, 0.0);
    for (uint i = 0; i < f.counts.z; ++i)
    {
        const Light light = lights[i];
        const uint type = light.kind.x;
        if (type == LIGHT_AMBIENT)
        {
            ambient += light.radiance.xyz;
            continue;
        }
        float3 l = -light.direction.xyz;
        float3 incoming = light.radiance.xyz;
        if (type != LIGHT_DIRECTIONAL)
        {
            const float3 to_light = light.position.xyz - p;
            const float distance = length(to_light);
            l = distance > 0.0 ? to_light / distance : s.n;
            const float falloff = light.kind.z != 0 ? attenuation_falloff(distance, light.attenuation.xyz)
                                                    : decay_falloff(distance, light.kind.y);
            float weight = falloff * range_window(distance, light.position.w);
            if (type == LIGHT_SPOT)
            {
                weight *= spot_cone(dot(-l, light.direction.xyz), light.direction.w, light.attenuation.w);
            }
            incoming *= weight;
        }
        direct += reflected(s, l, incoming);
    }

    // Ambient lights are indirect light: the occlusion weight applies to them as to the image light.
    const float3 diffuse =
        s.specular_glossiness ? specular_glossiness_diffuse(s.albedo, s.f0) : s.albedo * (1.0 - s.metallic);
    direct += ambient * diffuse * s.occlusion;

    float3 indirect = float3(0.0, 0.0, 0.0);
    if (f.counts.w != 0)
    {
        // The roughness alpha_of clamps to, which the table and the cube are read at as well.
        const float clamped = max(s.roughness, 0.03);
        const float n_dot_v = clamp(dot(s.n, s.v), 1e-4, 1.0);
        const float3 reflection = to_environment(f, reflect(-s.v, s.n));
        const float3 prefiltered = cubes[f.slots.x]
                                       .SampleLevel(samplers[TRILINEAR_CLAMP_SAMPLER], reflection,
                                                    clamped * (SPECULAR_LEVELS - 1.0))
                                       .xyz;
        const float2 table = textures[f.slots.y].SampleLevel(samplers[TRILINEAR_CLAMP_SAMPLER], float2(n_dot_v, clamped), 0.0).xy;
        Sh9 sh;
        sh.c0 = f.irradiance[0].xyz;
        sh.c1 = f.irradiance[1].xyz;
        sh.c2 = f.irradiance[2].xyz;
        sh.c3 = f.irradiance[3].xyz;
        sh.c4 = f.irradiance[4].xyz;
        sh.c5 = f.irradiance[5].xyz;
        sh.c6 = f.irradiance[6].xyz;
        sh.c7 = f.irradiance[7].xyz;
        sh.c8 = f.irradiance[8].xyz;
        const float3 irradiance = sh_irradiance(sh, to_environment(f, s.n));
        float3 image = float3(0.0, 0.0, 0.0);
        if (s.specular_glossiness)
        {
            image = ibl_radiance_specular(s.albedo, s.f0, clamped, n_dot_v, table.x, table.y, prefiltered, irradiance);
        }
        else
        {
            image = ibl_radiance(s.albedo, s.metallic, clamped, s.ior, n_dot_v, table.x, table.y, prefiltered, irradiance);
        }
        indirect = image * f.scales.x * s.occlusion;
    }

    const float3 lit = result_hooks(fetched, emissive + direct + indirect);
    radiance[id.xy] = float4(min(lit, HALF_MAX), 0.0);
}
