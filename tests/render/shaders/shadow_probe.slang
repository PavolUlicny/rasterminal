// shade.slang's shadow lookup for the GPU shadow tests: shadow map record 0 at each receiver.

#include "shade.slang"

struct Receiver
{
    float4 q; // anchor-relative
    float4 n; // unit normal; w: its cosine to the light
};

[[vk::binding(20, 0)]] StructuredBuffer<Receiver> receivers;
[[vk::binding(21, 0)]] RWStructuredBuffer<float> visibilities;

[shader("compute")]
[numthreads(1, 1, 1)]
void probe(uint3 id: SV_DispatchThreadID)
{
    const Receiver r = receivers[id.x];
    visibilities[id.x] = shadow_visibility(shadow_maps[0], r.q.xyz, r.n.xyz, r.n.w, false);
}
