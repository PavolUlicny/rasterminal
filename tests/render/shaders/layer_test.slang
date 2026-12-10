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
[[vk::constant_id(0)]] const uint bias = 0;

[shader("compute")]
[numthreads(64, 1, 1)]
void fill(uint3 id: SV_DispatchThreadID)
{
    if (id.x < push.count)
    {
        values[id.x] = id.x * push.multiplier + bias;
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

[[vk::binding(0, 1)]] Texture2D<float4> textures[];
[[vk::binding(1, 1)]] SamplerState samplers[];

// Samples texture slot 0 through sampler slot 0 at the centers of a one-row texture's `count`
// texels, four words of float bits per texel.
[shader("compute")]
[numthreads(64, 1, 1)]
void sample_row(uint3 id: SV_DispatchThreadID)
{
    if (id.x < push.count)
    {
        const float4 texel = textures[0].SampleLevel(samplers[0], float2((id.x + 0.5) / push.count, 0.5), 0.0);
        values[(id.x * 4) + 0] = asuint(texel.x);
        values[(id.x * 4) + 1] = asuint(texel.y);
        values[(id.x * 4) + 2] = asuint(texel.z);
        values[(id.x * 4) + 3] = asuint(texel.w);
    }
}
