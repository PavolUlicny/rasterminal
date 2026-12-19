// Every role the Metal tables know: push constants, a storage buffer of structs, a storage image,
// both set 1 tables and a specialization constant.

#include "bindless.slang"

struct Push
{
    float4 color;
    uint slot;
};

struct Clip
{
    float4 rows[3];
    float2 size;
    float2 pad;
};

[[vk::push_constant]] ConstantBuffer<Push> push;
[[vk::binding(1, 0)]] StructuredBuffer<Clip> clips;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> result;
[[vk::binding(32, 0)]] RWTexture2D<float4> image;
[[vk::constant_id(3)]] const bool FLIP = false;

[shader("compute")]
[numthreads(4, 2, 1)]
void accepted(uint3 id: SV_DispatchThreadID)
{
    const float4 texel = bindless_texture(push.slot).SampleLevel(bindless_sampler(0), float2(0.5, 0.5), 0.0);
    const float4 value = texel + (clips[id.x].rows[0] * (FLIP ? -1.0 : 1.0)) + push.color;
    result[id.x] = value;
    image[id.xy] = value;
}
