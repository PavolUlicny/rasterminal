// The visibility raster for opaque and masked triangles, points, line segments and the ground
// catcher, the depth-only shadow map raster, and the one-texel probe behind Backend::id_at and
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
#ifdef RASTERMINAL_METAL
// Metal has no read-write rg32ui texture, and Slang no read-only storage image type (Slang #8768),
// so on Metal the shader reads the ids as a sampled texture.
[[vk::binding(33, 0)]] Texture2D<uint2> ids;
#else
[[vk::binding(33, 0)]] [format("rg32ui")] RWTexture2D<uint2> ids;
#endif

struct Varyings
{
    float4 position : SV_Position;
    nointerpolation uint instance : INSTANCE;
};

// Triangles on a device with gpu::DeviceInfo::pulled_triangles: the *_pulled entries draw them
// non-indexed, three vertices per triangle from vertex 0, and pass the triangle that the other
// entries read as SV_PrimitiveID.
struct PulledVaryings
{
    float4 position : SV_Position;
    nointerpolation uint instance : INSTANCE;
    nointerpolation uint primitive : PRIMITIVE;
};

// A pulled vertex's camera-relative position, through its draw's primitive record and indices.
float3 pulled_position(uint vertex, uint instance)
{
    const Primitive record = primitives[draws[instance_draws[instance]].primitive];
    const uint index = indices.Load((record.first_index + vertex) * 4);
    return transformed(instances[instance], position_of(record.first_vertex + index));
}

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

[shader("vertex")]
PulledVaryings visibility_vertex_pulled(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID)
{
    PulledVaryings out;
    out.position = mul(raster_push.projection, mul(raster_push.view, float4(pulled_position(vertex, instance), 1.0)));
    out.instance = instance;
    out.primitive = vertex / 3;
    return out;
}

[shader("fragment")]
uint2 visibility_fragment(nointerpolation uint instance: INSTANCE, uint primitive: SV_PrimitiveID) : SV_Target
{
    return uint2(instance, primitive);
}

[shader("fragment")]
uint2 visibility_fragment_pulled(nointerpolation uint instance: INSTANCE, nointerpolation uint primitive: PRIMITIVE) : SV_Target
{
    return uint2(instance, primitive);
}

// A point or segment's quad. Points carry the projected center in render pixels and half the side
// for the coverage test, and spheres the center's clip z and w and the world size of half the side
// for their depth.
struct ImpostorVaryings
{
    float4 position : SV_Position;
    nointerpolation uint instance : INSTANCE;
    nointerpolation uint element : ELEMENT;
    nointerpolation float3 center : CENTER;
    nointerpolation float3 sphere : SPHERE;
};

// Non-indexed draws of six vertices per point: a square of side draw.size around the projected
// center, whose depth every corner carries. A center behind the eye or with depth outside [0, 1]
// draws nothing.
[shader("vertex")]
ImpostorVaryings visibility_points(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID)
{
    const uint element = vertex / 6;
    const Draw draw = draws[instance_draws[instance]];
    const Primitive record = primitives[draw.primitive];
    const float3 relative = transformed(instances[instance], position_of(record.first_vertex + element));
    const float4 c = mul(raster_push.projection, mul(raster_push.view, float4(relative, 1.0)));
    const float half_side = draw.size * 0.5;
    ImpostorVaryings out;
    out.position = NOWHERE;
    out.instance = instance;
    out.element = element;
    out.center = float3(0.0, 0.0, 0.0);
    out.sphere = float3(0.0, 0.0, 0.0);
    const float depth = c.z / c.w;
    if (!(c.w > 0.0 && depth >= 0.0 && depth <= 1.0 && half_side > 0.0))
    {
        return out;
    }
    const float2 size = clips[0].size;
    const float2 center = pixel_of(c.xyw, size);
    const float2 q = quad_corner(vertex % 6);
    out.position = clip_at(center + (float2((2.0 * q.x) - 1.0, q.y) * half_side), size, c.z, c.w);
    out.center = float3(center, half_side);
    // A render pixel spans 2 w / (projection[0][0] width) world units at clip w.
    out.sphere = float3(c.z, c.w, (2.0 * half_side * c.w) / (raster_push.projection[0][0] * size.x));
    return out;
}

// Non-indexed draws of six vertices per segment: its quad clipped to the near plane.
[shader("vertex")]
ImpostorVaryings visibility_lines(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID)
{
    const uint element = vertex / 6;
    const Draw draw = draws[instance_draws[instance]];
    const Primitive record = primitives[draw.primitive];
    const uint2 ends = indices.Load2((record.first_index + (element * 2)) * 4) + record.first_vertex;
    const Instance t = instances[instance];
    const float4 a = mul(raster_push.projection, mul(raster_push.view, float4(transformed(t, position_of(ends.x)), 1.0)));
    const float4 b = mul(raster_push.projection, mul(raster_push.view, float4(transformed(t, position_of(ends.y)), 1.0)));
    ImpostorVaryings out;
    out.position = segment_corner(a, b, draw.size * 0.5, vertex % 6, clips[0].size).position;
    out.instance = instance;
    out.element = element;
    out.center = float3(0.0, 0.0, 0.0);
    out.sphere = float3(0.0, 0.0, 0.0);
    return out;
}

[shader("fragment")]
uint2 visibility_impostor(nointerpolation uint instance: INSTANCE, nointerpolation uint element: ELEMENT) : SV_Target
{
    return uint2(instance, element);
}

// A circle point covers the pixel centers within half its side of its center. Round points build
// their output before they discard: after a discard, AMD's Windows driver 23.20 on RDNA 3 reads flat
// inputs wrong in every 2x2 quad whose first pixel is gone.
[shader("fragment")]
uint2 visibility_circle(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, nointerpolation uint element: ELEMENT,
    nointerpolation float3 center: CENTER) : SV_Target
{
    const uint2 id = uint2(instance, element);
    const float2 d = position.xy - center.xy;
    if (dot(d, d) > center.z * center.z)
    {
        discard;
    }
    return id;
}

struct SphereTarget
{
    uint2 id : SV_Target;
    float depth : SV_Depth;
};

// A sphere point covers what a circle does and writes the depth of the sphere's front: the center
// moved toward the eye along the view axis by its world radius times sqrt(1 - |rho|^2). Writing
// depth turns off early depth testing for this pipeline only.
[shader("fragment")]
SphereTarget visibility_sphere(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, nointerpolation uint element: ELEMENT,
    nointerpolation float3 center: CENTER, nointerpolation float3 sphere: SPHERE)
{
    const float2 rho = (position.xy - center.xy) / center.z;
    const float r2 = dot(rho, rho);
    const float lift = sphere.z * sqrt(max(1.0 - r2, 0.0));
    const float z = sphere.x + (raster_push.projection[2][2] * lift);
    const float w = sphere.y + (raster_push.projection[3][2] * lift);
    SphereTarget out;
    out.id = uint2(instance, element);
    // The front can cross the near plane, past which depth would leave the target's range.
    out.depth = min(z / w, 1.0);
    if (r2 > 1.0)
    {
        discard;
    }
    return out;
}

// Whether a masked material covers the pixel center: the resolved opacity there, from the
// barycentrics and derivatives shading reconstructs, against the material's cutoff. NaN opacity
// does not cover. `offset` moves the instance's camera-relative points into the space `clip` takes.
bool masked_covers(Clip clip, float3 offset, uint instance, uint primitive, uint2 pixel)
{
    const Draw draw = draws[instance_draws[instance]];
    const Primitive record = primitives[draw.primitive];
    const uint3 local = indices.Load3((record.first_index + (primitive * 3)) * 4);
    const uint3 vertices = local + record.first_vertex;
    const Instance t = instances[instance];
    Corners c = corners_of(clip, transformed(t, position_of(vertices.x)) + offset,
                           transformed(t, position_of(vertices.y)) + offset,
                           transformed(t, position_of(vertices.z)) + offset, pixel);
    c.vertex = vertices;

    const Material m = materials[draw.material];
    return opacity_at(m, record, c, local) >= m.opacity.y;
}

uint2 visibility_masked_id(float4 position, uint instance, uint primitive)
{
    if (!masked_covers(clips[0], float3(0.0, 0.0, 0.0), instance, primitive, uint2(position.xy)))
    {
        discard;
    }
    return uint2(instance, primitive);
}

[shader("fragment")]
uint2 visibility_masked(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, uint primitive: SV_PrimitiveID) : SV_Target
{
    return visibility_masked_id(position, instance, primitive);
}

[shader("fragment")]
uint2 visibility_masked_pulled(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, nointerpolation uint primitive: PRIMITIVE) : SV_Target
{
    return visibility_masked_id(position, instance, primitive);
}

// The ground catcher: a non-indexed draw of two triangles over ground_corner's corners, wound
// counterclockwise seen from +Y.
static const uint GROUND_CORNERS[6] = { 0, 1, 2, 0, 2, 3 };

float4 ground_position(uint vertex)
{
    return mul(raster_push.projection, mul(raster_push.view, float4(ground_corner(ground[0], GROUND_CORNERS[vertex]), 1.0)));
}

[shader("vertex")]
Varyings visibility_ground(uint vertex: SV_VulkanVertexID)
{
    Varyings out;
    out.position = ground_position(vertex);
    out.instance = GROUND;
    return out;
}

[shader("vertex")]
PulledVaryings visibility_ground_pulled(uint vertex: SV_VulkanVertexID)
{
    PulledVaryings out;
    out.position = ground_position(vertex);
    out.instance = GROUND;
    out.primitive = vertex / 3;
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

[shader("vertex")]
PulledVaryings shadow_map_vertex_pulled(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID)
{
    PulledVaryings out;
    out.position = mul(map_push.view_projection, float4(pulled_position(vertex, instance) + map_push.offset_size.xyz, 1.0));
    out.instance = instance;
    out.primitive = vertex / 3;
    return out;
}

// A masked draw's coverage in the map's own pixel grid, with derivatives from the map's matrix and
// size in place of the view's.
void shadow_map_cover(float4 position, uint instance, uint primitive)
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

[shader("fragment")]
void shadow_map_masked(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, uint primitive: SV_PrimitiveID)
{
    shadow_map_cover(position, instance, primitive);
}

[shader("fragment")]
void shadow_map_masked_pulled(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, nointerpolation uint primitive: PRIMITIVE)
{
    shadow_map_cover(position, instance, primitive);
}

// Writes the id and the stored depth of one texel: id x, id y, depth bits.
[shader("compute")]
[numthreads(1, 1, 1)]
void visibility_probe()
{
    const uint2 pixel = uint2(probe_push.x, probe_push.y);
    const uint2 id = ids[pixel];
    probe_out[0] = id.x;
    probe_out[1] = id.y;
    probe_out[2] = asuint(bindless_depth(probe_push.depth_slot).Load(int3(int2(pixel), 0)));
}
