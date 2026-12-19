// Natural alignment lays Clip out in 56 bytes on Metal, and std430 in 64 for SPIR-V.

struct Clip
{
    float4 rows[3];
    float2 size;
};

[[vk::binding(1, 0)]] StructuredBuffer<Clip> clips;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> result;

[shader("compute")]
[numthreads(1, 1, 1)]
void stride_differs(uint3 id: SV_DispatchThreadID)
{
    result[id.x] = clips[id.x].rows[0];
}
