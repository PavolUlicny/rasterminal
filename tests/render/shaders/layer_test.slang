// Entry points for the GPU layer tests: just enough to see bindings, the bindless table, push
// constants, specialization constants and raster state reach the device as the layer declares
// them.

struct Push
{
    float4 color;
    uint count;
    uint multiplier;
};

[[vk::push_constant]] ConstantBuffer<Push> push;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> values;
[[vk::constant_id(0)]] const uint added = 0;

[shader("compute")]
[numthreads(64, 1, 1)]
void fill(uint3 id: SV_DispatchThreadID)
{
    if (id.x < push.count)
    {
        values[id.x] = id.x * push.multiplier + added;
    }
}

// Covers y >= 0 in NDC: the top half of the target when +y points up.
[shader("vertex")]
float4 upper_half(uint vertex: SV_VertexID) : SV_Position
{
    const float2 corners[3] = { float2(-1.0, 0.0), float2(3.0, 0.0), float2(-1.0, 2.0) };
    return float4(corners[vertex], 0.5, 1.0);
}

[shader("fragment")]
float4 solid() : SV_Target
{
    return push.color;
}

struct Cell
{
    float4 position : SV_Position;
    nointerpolation uint id : ID;
};

static const uint QUAD_CORNERS[6] = { 0, 1, 2, 0, 2, 3 };

// Covers pixel (vertex / push.count, instance) of an 8x8 target and gives it the id
// instance * 256 + column. Non-indexed draws take six vertices a quad (push.count 6) and indexed
// ones four (push.count 4) through indices of two triangles, so ids show which vertex and
// instance ids each indirect record produced.
[shader("vertex")]
Cell cell(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID)
{
    const uint corner = push.count == 6 ? QUAD_CORNERS[vertex % 6] : vertex % 4;
    const uint column = vertex / push.count;
    const float2 offset = float2(corner == 1 || corner == 2 ? 1.0 : 0.0, corner >= 2 ? 1.0 : 0.0);
    const float2 p = ((float2(column, instance) + offset) / 4.0) - 1.0;
    Cell out;
    out.position = float4(p.x, -p.y, 0.5, 1.0);
    out.id = (instance * 256) + column;
    return out;
}

[shader("fragment")]
uint cell_id(nointerpolation uint id: ID) : SV_Target
{
    return id;
}

#include "bindless.slang"

// Samples texture slot 0 through sampler slot 0 at the centers of a one-row texture's `count`
// texels, four words of float bits per texel.
[shader("compute")]
[numthreads(64, 1, 1)]
void sample_row(uint3 id: SV_DispatchThreadID)
{
    if (id.x < push.count)
    {
        const float4 texel = bindless_texture(0).SampleLevel(bindless_sampler(0), float2((id.x + 0.5) / push.count, 0.5), 0.0);
        values[(id.x * 4) + 0] = asuint(texel.x);
        values[(id.x * 4) + 1] = asuint(texel.y);
        values[(id.x * 4) + 2] = asuint(texel.z);
        values[(id.x * 4) + 3] = asuint(texel.w);
    }
}

// Copies the depth texture in texture slot 0, `push.count` texels wide and `push.multiplier` rows
// high, into values as float bits, row by row from the top.
[shader("compute")]
[numthreads(64, 1, 1)]
void read_depth(uint3 id: SV_DispatchThreadID)
{
    if (id.x < push.count * push.multiplier)
    {
        values[id.x] = asuint(bindless_depth(0).Load(int3(id.x % push.count, id.x / push.count, 0)));
    }
}
