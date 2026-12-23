// Ambient occlusion on the GPU: the normal prepass, the GTAO main pass and the depth-aware denoise,
// one thread per render pixel each, evaluating shared/ao.slang's formulas in the order the CPU
// backend does. Pixels without a stored depth have no surface: they hold no position, take no AO
// and are written 255. Every fetch is a texel load at an integer coordinate, and every stored
// integer is rounded here, never by a format conversion. Bindings and layouts match
// src/render/gpu/ao.h and ao.cpp.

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
#include "shared/material.slang"
#include "shared/ao.slang"
#include "surface.slang"

// gpu::NO_GEOMETRY and gpu::DEPTH_SLOT.
static const uint NO_GEOMETRY = 0xFFFFFFFF;
static const uint DEPTH_SLOT = 0;
// The table's word offsets (gpu::Ao): the 4x4 noise indices, the sample noise per index, then
// the slice directions.
static const uint TABLE_SAMPLE_NOISE = 16;
static const uint TABLE_DIRECTIONS = 32;
// The main pass's counts (gpu::AoCounts).
[vk::constant_id(0)] const uint AO_SLICES = 2;
[vk::constant_id(1)] const uint AO_STEPS = 4;
// The prepass's frame::Look::flat_shading.
[vk::constant_id(2)] const bool FLAT_SHADING = false;

struct AoFrame
{
    float4 clip[3];               // rows x, y and w of projection times view
    float4 view[3];               // rows of the rotation from camera-relative to view space
    float4 inverse_projection[4]; // rows
    float4 values;                // projection[0][0], world radius, orthographic
    uint4 size;                   // render width, height
};

[[vk::binding(4, 0)]] ByteAddressBuffer normals;
[[vk::binding(23, 0)]] StructuredBuffer<AoFrame> ao_frames;
[[vk::binding(24, 0)]] ByteAddressBuffer ao_table;
// gpu::ID_BINDING, AO_NORMAL_BINDING, AO_RAW_BINDING and AO_BINDING.
#ifdef RASTERMINAL_METAL
// Metal has no read-write rg32ui texture, and Slang no read-only storage image type (Slang #8768),
// so on Metal the shader reads the ids as a sampled texture.
[[vk::binding(33, 0)]] Texture2D<uint2> ids;
#else
[[vk::binding(33, 0)]] [format("rg32ui")] RWTexture2D<uint2> ids;
#endif
[[vk::binding(35, 0)]] [format("r32ui")] RWTexture2D<uint> ao_normals;
[[vk::binding(36, 0)]] [format("r8ui")] RWTexture2D<uint> ao_raw;
[[vk::binding(37, 0)]] [format("r8ui")] RWTexture2D<uint> ao_final;

float stored_depth(int2 q)
{
    return bindless_texture(DEPTH_SLOT).Load(int3(q, 0)).x;
}

// The view-space position of pixel `q` with stored depth `depth`, at its center.
float3 position_at(AoFrame f, int2 q, float depth)
{
    const float2 size = float2(f.size.xy);
    const float2 center = float2(q) + 0.5;
    const float4 h = float4((2.0 * center.x / size.x) - 1.0, 1.0 - (2.0 * center.y / size.y), depth, 1.0);
    const float4 p = float4(dot(f.inverse_projection[0], h), dot(f.inverse_projection[1], h),
                            dot(f.inverse_projection[2], h), dot(f.inverse_projection[3], h));
    return p.xyz / p.w;
}

// The prepass's normal at pixel `q`: two int16 octahedral coordinates, x in the low half.
float3 normal_at(int2 q)
{
    const uint word = ao_normals[q];
    const int x = asint(word << 16) >> 16;
    const int y = asint(word) >> 16;
    return ao_oct_decode(float2(float(x) / 32767.0, float(y) / 32767.0));
}

bool inside(int2 q, int2 size)
{
    return all(q >= int2(0, 0)) && all(q < size);
}

// 8-bit codes, rounded half up.
uint code_of(float value)
{
    return uint(floor((value * 255.0) + 0.5));
}

// The view-space normal of the covered pixel's surface before normal mapping, facing the eye as
// shading turns it: the triangle's geometric normal with flat shading, and a point or segment's
// impostor normal.
[shader("compute")]
[numthreads(8, 8, 1)]
void ao_prepass(uint3 id: SV_DispatchThreadID)
{
    const AoFrame f = ao_frames[0];
    if (id.x >= f.size.x || id.y >= f.size.y)
    {
        return;
    }
    const uint2 hit = ids[id.xy];
    if (hit.x == NO_GEOMETRY)
    {
        ao_normals[id.xy] = 0;
        return;
    }
    float3 n = float3(f.view[0].y, f.view[1].y, f.view[2].y); // the up axis
    Clip clip;
    clip.rows = f.clip;
    clip.size = float2(f.size.xy);
    const bool ground_pixel = hit.x == GROUND;
    Draw draw = {};
    uint kind = DRAW_TRIANGLES;
    if (!ground_pixel)
    {
        draw = draws[instance_draws[hit.x]];
        kind = kind_of(draw);
    }
    if (kind == DRAW_SPHERES)
    {
        const Primitive primitive = primitives[draw.primitive];
        const float3 center = transformed(instances[hit.x], position_of(primitive.first_vertex + hit.y));
        const float2 rho = sphere_offset(pixel_of(clip_of(clip, center), clip.size), draw.size * 0.5, id.xy);
        n = normalize(float3(rho, sqrt(1.0 - min(dot(rho, rho), 1.0))));
    }
    else if (kind != DRAW_TRIANGLES)
    {
        n = float3(0.0, 0.0, 1.0);
    }
    else if (!ground_pixel)
    {
        const Primitive primitive = primitives[draw.primitive];
        const Instance instance = instances[hit.x];
        const uint3 local = indices.Load3((primitive.first_index + (hit.y * 3)) * 4);
        const uint3 vertices = local + primitive.first_vertex;
        const uint3 normal = local + primitive.first_normal;
        const float3 p0 = transformed(instance, position_of(vertices.x));
        const float3 p1 = transformed(instance, position_of(vertices.y));
        const float3 p2 = transformed(instance, position_of(vertices.z));
        const Corners c = corners_of(clip, p0, p1, p2, id.xy);
        const float3 r0 = instance.rows[0].xyz;
        const float3 r1 = instance.rows[1].xyz;
        const float3 r2 = instance.rows[2].xyz;
        const float3 interpolated = (asfloat(normals.Load3(normal.x * 12)) * c.b.x) +
                                    (asfloat(normals.Load3(normal.y * 12)) * c.b.y) +
                                    (asfloat(normals.Load3(normal.z * 12)) * c.b.z);
        const float3 carried = float3(dot(cross(r1, r2), interpolated), dot(cross(r2, r0), interpolated),
                                      dot(cross(r0, r1), interpolated));
        const float3 surface = !FLAT_SHADING && dot(carried, carried) > MIN_NORMAL_SQUARED ? carried : cross(p1 - p0, p2 - p0);
        const float3 turned = float3(dot(f.view[0].xyz, surface), dot(f.view[1].xyz, surface), dot(f.view[2].xyz, surface));
        n = normalize(turned) * c.facing;
    }
    const float2 o = ao_oct_encode(n);
    const int x = int(floor((o.x * 32767.0) + 0.5));
    const int y = int(floor((o.y * 32767.0) + 0.5));
    ao_normals[id.xy] = (asuint(x) & 0xFFFF) | (asuint(y) << 16);
}

// The pixel's raw visibility from AO_SLICES slices of AO_STEPS steps per side, stored as a share of
// AO_TERM_SCALE. Samples off the image are unknown and skipped.
[shader("compute")]
[numthreads(8, 8, 1)]
void ao_main(uint3 id: SV_DispatchThreadID)
{
    const AoFrame f = ao_frames[0];
    if (id.x >= f.size.x || id.y >= f.size.y)
    {
        return;
    }
    const int2 pixel = int2(id.xy);
    const float depth = stored_depth(pixel);
    if (depth == 0.0)
    {
        ao_raw[pixel] = 255;
        return;
    }
    const bool orthographic = f.values.z != 0.0;
    float3 p = position_at(f, pixel, depth);
    const float3 v = orthographic ? float3(0.0, 0.0, 1.0) : normalize(-p);
    p = orthographic ? float3(p.x, p.y, p.z * 0.99999) : p * 0.99999;
    const float distance = orthographic ? 1.0 : -p.z;
    const float pixel_size = 2.0 * distance / (f.values.x * float(f.size.x));
    const float effect = f.values.y * AO_RADIUS_MULTIPLIER;
    const float r = min(effect / pixel_size, AO_MAX_RADIUS_PIXELS);
    const float min_share = AO_MIN_STEP_PIXELS / r;
    const float3 n = normal_at(pixel);
    const uint index = ao_table.Load(((uint(pixel.y) % 4) * 4 + (uint(pixel.x) % 4)) * 4);
    const float sample_noise = asfloat(ao_table.Load((TABLE_SAMPLE_NOISE + index) * 4));
    const int2 size = int2(f.size.xy);

    float sum = 0.0;
    for (uint slice = 0; slice < AO_SLICES; ++slice)
    {
        const float2 cs = asfloat(ao_table.Load2((TABLE_DIRECTIONS + ((index * AO_SLICES) + slice) * 2) * 4));
        const float3 dir = float3(cs.x, cs.y, 0.0);
        const float3 ortho = dir - (dot(dir, v) * v);
        const float3 axis = normalize(cross(ortho, v));
        const float3 pn = n - (axis * dot(n, axis));
        const float len = length(pn);
        float cos_n = 1.0;
        float sin_n = 0.0;
        if (len != 0.0)
        {
            cos_n = saturate(dot(pn, v) / len);
            sin_n = sign(dot(ortho, pn)) * sqrt(max(1.0 - (cos_n * cos_n), 0.0));
        }
        const float low0 = -sin_n;
        const float low1 = sin_n;
        float h0 = low0;
        float h1 = low1;
        for (uint step = 0; step < AO_STEPS; ++step)
        {
            const float share = ao_step_share(float(step), float(AO_STEPS), float(slice), sample_noise, min_share);
            const int2 o = int2(floor(((share * r) * float2(cs.x, -cs.y)) + 0.5));
            const int2 q0 = pixel + o;
            if (inside(q0, size))
            {
                const float d0 = stored_depth(q0);
                if (d0 != 0.0)
                {
                    const float3 delta = position_at(f, q0, d0) - p;
                    const float dist = length(delta);
                    h0 = ao_horizon(h0, low0, dot(delta / dist, v), ao_falloff(dist, effect));
                }
            }
            const int2 q1 = pixel - o;
            if (inside(q1, size))
            {
                const float d1 = stored_depth(q1);
                if (d1 != 0.0)
                {
                    const float3 delta = position_at(f, q1, d1) - p;
                    const float dist = length(delta);
                    h1 = ao_horizon(h1, low1, dot(delta / dist, v), ao_falloff(dist, effect));
                }
            }
        }
        sum += ao_slice(cos_n, sin_n, len, h0, h1);
    }
    ao_raw[pixel] = code_of(saturate(ao_visibility(sum, float(AO_SLICES), r) / AO_TERM_SCALE));
}

// The 5x5 depth-aware average of the raw visibility, whose kernel cancels the 4x4 noise.
[shader("compute")]
[numthreads(8, 8, 1)]
void ao_denoise(uint3 id: SV_DispatchThreadID)
{
    const AoFrame f = ao_frames[0];
    if (id.x >= f.size.x || id.y >= f.size.y)
    {
        return;
    }
    const int2 pixel = int2(id.xy);
    const float depth = stored_depth(pixel);
    if (depth == 0.0)
    {
        ao_final[pixel] = 255;
        return;
    }
    const float3 p = position_at(f, pixel, depth);
    const float3 n = normal_at(pixel);
    const float z = -p.z;
    const float k[5] = { 0.5, 1.0, 1.0, 1.0, 0.5 };
    const int2 size = int2(f.size.xy);
    float total = 0.0;
    float weight_sum = 0.0;
    for (int dy = -2; dy <= 2; ++dy)
    {
        for (int dx = -2; dx <= 2; ++dx)
        {
            const int2 q = pixel + int2(dx, dy);
            if (!inside(q, size))
            {
                continue;
            }
            const float d = stored_depth(q);
            if (d == 0.0)
            {
                continue;
            }
            const float w = k[dx + 2] * k[dy + 2] * ao_edge_weight(dot(n, position_at(f, q, d) - p), z);
            total += w * float(ao_raw[q]) * AO_TERM_SCALE / 255.0;
            weight_sum += w;
        }
    }
    ao_final[pixel] = code_of(saturate(total / weight_sum));
}
