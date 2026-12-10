// Opaque shading (PLAN 5.4), one thread per render pixel: the visibility buffer's surface is
// reconstructed from its id, its material evaluated, and its radiance lit by the frame's punctual
// lights and the environment, written with transmittance 0 (PLAN 5.9). Empty pixels get L = 0 and
// T = 1; the post pass draws the background there. Bindings and layouts match
// src/render/gpu/shading.h, shading.cpp, scene_geometry.h and scene_materials.h.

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
    uint4 slots;           // specular cube, BRDF table
    float4 scales;         // environment intensity
};

struct Primitive
{
    uint first_vertex;
    uint first_index;
    uint first_color;
    uint first_uv_set;
    uint uv_set_count;
    uint unused0;
    uint unused1;
    uint unused2;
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
    float4 metallic_roughness;
    Slot base_color_texture;
    Slot metallic_texture;
    Slot roughness_texture;
    Slot emissive_texture;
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

// The radiance reflected toward `v` from light arriving along unit `l` with radiance `incoming`.
float3 reflected(float3 base_color, float metallic, float roughness, float ior, float3 n, float3 v, float3 l,
                 float3 incoming)
{
    const float3 h = normalize(l + v);
    const float n_dot_l = saturate(dot(n, l));
    const float n_dot_v = clamp(dot(n, v), 1e-4, 1.0);
    const float n_dot_h = saturate(dot(n, h));
    const float v_dot_h = saturate(dot(v, h));
    return brdf_direct(base_color, metallic, roughness, ior, n_dot_l, n_dot_v, n_dot_h, v_dot_h) * incoming;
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
    // TODO(4.2a): flat shading's geometric normal and the tangent-space normal map hook in here.
    const float3 n = normalize(dot(carried, carried) > 1e-30 ? carried : geometric) * c.facing;
    const float3 v = f.eye_direction.w > 0.5 ? f.eye_direction.xyz : normalize(-p);

    const Material m = materials[draw.material];
    // TODO(4.2a): unlit and specular-glossiness materials, and the occlusion map on indirect light.
    float4 base_color = m.base_color * sample_slot(primitive, c, m.base_color_texture);
    if (primitive.first_color != NONE)
    {
        base_color *= (color_of(primitive.first_color + local.x) * c.b.x) +
                      (color_of(primitive.first_color + local.y) * c.b.y) +
                      (color_of(primitive.first_color + local.z) * c.b.z);
    }
    float metallic = m.metallic_roughness.x;
    if (m.metallic_texture.info.x != NONE)
    {
        metallic *= channel_of(sample_slot(primitive, c, m.metallic_texture), m.metallic_texture.info.w);
    }
    float roughness = m.metallic_roughness.y;
    if (m.roughness_texture.info.x != NONE)
    {
        roughness *= channel_of(sample_slot(primitive, c, m.roughness_texture), m.roughness_texture.info.w);
    }
    const float3 emissive = m.emissive_ior.xyz * sample_slot(primitive, c, m.emissive_texture).xyz;
    const float ior = m.emissive_ior.w;
    const float3 albedo = base_color.xyz;

    // TODO(4.4a): shadows.
    float3 direct = float3(0.0, 0.0, 0.0);
    for (uint i = 0; i < f.counts.z; ++i)
    {
        const Light light = lights[i];
        const uint type = light.kind.x;
        if (type == LIGHT_AMBIENT)
        {
            direct += light.radiance.xyz * albedo * (1.0 - metallic);
            continue;
        }
        if (type == LIGHT_DIRECTIONAL)
        {
            direct += reflected(albedo, metallic, roughness, ior, n, v, -light.direction.xyz, light.radiance.xyz);
            continue;
        }
        const float3 to_light = light.position.xyz - p;
        const float distance = length(to_light);
        const float3 l = distance > 0.0 ? to_light / distance : n;
        const float falloff = light.kind.z != 0 ? attenuation_falloff(distance, light.attenuation.xyz)
                                                : decay_falloff(distance, light.kind.y);
        float weight = falloff * range_window(distance, light.position.w);
        if (type == LIGHT_SPOT)
        {
            weight *= spot_cone(dot(-l, light.direction.xyz), light.direction.w, light.attenuation.w);
        }
        direct += reflected(albedo, metallic, roughness, ior, n, v, l, light.radiance.xyz * weight);
    }

    float3 indirect = float3(0.0, 0.0, 0.0);
    if (f.counts.w != 0)
    {
        // The roughness alpha_of clamps to, which the table and the cube are read at as well.
        const float clamped = max(roughness, 0.03);
        const float n_dot_v = clamp(dot(n, v), 1e-4, 1.0);
        const float3 reflection = to_environment(f, reflect(-v, n));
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
        const float3 irradiance = sh_irradiance(sh, to_environment(f, n));
        indirect = ibl_radiance(albedo, metallic, clamped, ior, n_dot_v, table.x, table.y, prefiltered, irradiance) *
                   f.scales.x;
    }

    // TODO(4.2a): the lightmap layer's result hook applies here.
    const float3 lit = emissive + direct + indirect;
    radiance[id.xy] = float4(min(lit, HALF_MAX), 0.0);
}
