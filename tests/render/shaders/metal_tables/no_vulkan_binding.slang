// The layer has no set 2.

[[vk::binding(0, 2)]] RWStructuredBuffer<uint> elsewhere;

[shader("compute")]
[numthreads(1, 1, 1)]
void no_vulkan_binding(uint3 id: SV_DispatchThreadID)
{
    elsewhere[id.x] = 1;
}
