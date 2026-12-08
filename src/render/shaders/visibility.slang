// The visibility raster of PLAN 5.3 for opaque triangles, and the one-texel probe behind
// Backend::id_at and depth_at. Bindings and push constants match src/render/gpu/visibility.h and
// visibility.cpp.

// RasterPush: camera-space rotation, then the projection the backend fitted to its targets.
struct RasterPush
{
    float4x4 view;
    float4x4 projection;
};

struct ProbePush
{
    uint x;
    uint y;
    uint depth_slot;
    uint unused;
};

// frame::InstanceTransform: a row-major 3x4 affine transform to camera-relative space, which
// already includes the mesh origin.
struct Instance
{
    float4 rows[3];
};

[[vk::push_constant]] ConstantBuffer<RasterPush> raster_push;
[[vk::push_constant]] ConstantBuffer<ProbePush> probe_push;

[[vk::binding(0, 0)]] ByteAddressBuffer positions; // float3 per vertex, relative to the mesh origin
[[vk::binding(1, 0)]] StructuredBuffer<Instance> instances;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> probe_out;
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
