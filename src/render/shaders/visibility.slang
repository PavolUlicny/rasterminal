// The visibility raster of PLAN 5.3 for opaque and masked triangles and the ground catcher, the
// depth-only shadow map raster of PLAN 5.6.2, and the one-texel probe behind Backend::id_at and
// depth_at. Bindings and push constants match src/render/gpu/visibility.h, visibility.cpp and
// shadows.cpp.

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
#include "surface.slang"

// RasterPush: camera-space rotation, then the projection the backend fitted to its targets.
struct RasterPush
{
    float4x4 view;
    float4x4 projection;
};

// MapPush: a shadow map face's view-projection, which takes anchor-relative points, then the
// camera-relative to anchor-relative offset (FrameDesc::eye_from_anchor) and the map's size.
struct MapPush
{
    float4x4 view_projection;
    float4 offset_size;
};

struct ProbePush
{
    uint x;
    uint y;
    uint depth_slot;
    uint unused;
};

[[vk::push_constant]] ConstantBuffer<RasterPush> raster_push;
[[vk::push_constant]] ConstantBuffer<MapPush> map_push;
[[vk::push_constant]] ConstantBuffer<ProbePush> probe_push;

[[vk::binding(2, 0)]] RWStructuredBuffer<uint> probe_out;
// gpu::CLIP_BINDING: the masked fragments' clip space.
[[vk::binding(17, 0)]] StructuredBuffer<Clip> clips;
// gpu::ID_BINDING
[[vk::binding(33, 0)]] [format("rg32ui")] RWTexture2D<uint2> ids;

struct Varyings
{
    float4 position : SV_Position;
    nointerpolation uint instance : INSTANCE;
};

// The vertex and instance ids include the indirect command's vertex offset and first instance.
[shader("vertex")]
Varyings visibility_vertex(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID)
{
    const float4 local = float4(asfloat(positions.Load3(vertex * 12)), 1.0);
    const Instance t = instances[instance];
    const float3 relative = float3(dot(t.rows[0], local), dot(t.rows[1], local), dot(t.rows[2], local));
    Varyings out;
    out.position = mul(raster_push.projection, mul(raster_push.view, float4(relative, 1.0)));
    out.instance = instance;
    return out;
}

[shader("fragment")]
uint2 visibility_fragment(nointerpolation uint instance: INSTANCE, uint primitive: SV_PrimitiveID) : SV_Target
{
    return uint2(instance, primitive);
}

// Whether a masked material covers the pixel center (PLAN 5.3): the resolved opacity there, from
// the barycentrics and derivatives shading reconstructs, against the material's cutoff. NaN
// opacity does not cover. `offset` moves the instance's camera-relative points into the space
// `clip` takes.
bool masked_covers(Clip clip, float3 offset, uint instance, uint primitive, uint2 pixel)
{
    const Draw draw = draws[instance_draws[instance]];
    const Primitive record = primitives[draw.primitive];
    const uint3 local = indices.Load3((record.first_index + (primitive * 3)) * 4);
    const uint3 vertex = local + record.first_vertex;
    const Instance t = instances[instance];
    Corners c = corners_of(clip, transformed(t, position_of(vertex.x)) + offset,
                           transformed(t, position_of(vertex.y)) + offset,
                           transformed(t, position_of(vertex.z)) + offset, pixel);
    c.vertex = vertex;

    const Slot slot = materials[draw.material].opacity_texture;
    float source = 1.0;
    if (slot.info.x != NONE)
    {
        source = channel_of(sample_slot(record, c, slot), slot.info.w);
    }
    float vertex_alpha = 1.0;
    if (record.first_color != NONE)
    {
        vertex_alpha = (color_of(record.first_color + local.x).w * c.b.x) +
                       (color_of(record.first_color + local.y).w * c.b.y) +
                       (color_of(record.first_color + local.z).w * c.b.z);
    }
    const float2 opacity = materials[draw.material].opacity.xy;
    return resolved_opacity(opacity.x, source, vertex_alpha) >= opacity.y;
}

[shader("fragment")]
uint2 visibility_masked(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, uint primitive: SV_PrimitiveID) : SV_Target
{
    if (!masked_covers(clips[0], float3(0.0, 0.0, 0.0), instance, primitive, uint2(position.xy)))
    {
        discard;
    }
    return uint2(instance, primitive);
}

// The ground catcher's corners, wound counterclockwise seen from +Y; its index buffer draws them
// as two triangles.
[shader("vertex")]
Varyings visibility_ground(uint vertex: SV_VulkanVertexID)
{
    Varyings out;
    out.position = mul(raster_push.projection, mul(raster_push.view, float4(ground_corner(ground[0], vertex), 1.0)));
    out.instance = GROUND;
    return out;
}

// A shadow map face's depth: every opaque and masked draw, from the map's view-projection.
[shader("vertex")]
Varyings shadow_map_vertex(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID)
{
    const float3 relative = transformed(instances[instance], position_of(vertex));
    Varyings out;
    out.position = mul(map_push.view_projection, float4(relative + map_push.offset_size.xyz, 1.0));
    out.instance = instance;
    return out;
}

// A masked draw's coverage in the map's own pixel grid, with derivatives from the map's matrix and
// size in place of the view's.
[shader("fragment")]
void shadow_map_masked(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, uint primitive: SV_PrimitiveID)
{
    Clip clip;
    clip.rows[0] = map_push.view_projection[0];
    clip.rows[1] = map_push.view_projection[1];
    clip.rows[2] = map_push.view_projection[3];
    clip.size = map_push.offset_size.ww;
    if (!masked_covers(clip, map_push.offset_size.xyz, instance, primitive, uint2(position.xy)))
    {
        discard;
    }
}

// Writes the id and the stored depth of one texel: id x, id y, depth bits.
[shader("compute")]
[numthreads(1, 1, 1)]
void visibility_probe([[vk::binding(0, 1)]] uniform Texture2D<float> textures[])
{
    const uint2 pixel = uint2(probe_push.x, probe_push.y);
    const uint2 id = ids[pixel];
    probe_out[0] = id.x;
    probe_out[1] = id.y;
    probe_out[2] = asuint(textures[probe_push.depth_slot].Load(int3(int2(pixel), 0)));
}
