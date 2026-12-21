// The GPU's backdrop accesses (src/render/shaders/backdrop.slang) for the GPU backdrop tests: one
// level of a chain downsampled from the level below, and samples of a built chain.

typealias real = float;
typealias real2 = float2;
typealias real3 = float3;
typealias real4 = float4;
typealias mask = bool;
typealias ivec = int;
typealias uvec = uint;
typealias sint = int;
typealias sreal = float;

#include "shared/backdrop.slang"

struct Push
{
    uint level; // downsample: the level to fill
    uint count; // sample: the queries
    uint top;   // sample: the chain's last level
};

[[vk::push_constant]] ConstantBuffer<Push> push;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint2> backdrop_texels;
// render::BackdropLevel per level: offset, width, height, stride.
[[vk::binding(1, 0)]] StructuredBuffer<uint4> levels;
// Level-0 position in x and y, lod in z.
[[vk::binding(2, 0)]] StructuredBuffer<float4> queries;
// Radiance then transmittance, two entries per query.
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> samples;

uint2 backdrop_texel_words(uint index)
{
    return backdrop_texels[index];
}

#include "backdrop.slang"

BackdropLevel backdrop_level(uint k)
{
    const uint4 l = levels[k];
    BackdropLevel level;
    level.offset = l.x;
    level.width = l.y;
    level.height = l.z;
    level.stride = l.w;
    return level;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void downsample_level(uint3 id: SV_DispatchThreadID)
{
    const BackdropLevel target = backdrop_level(push.level);
    if (id.x < target.width * target.height)
    {
        const uint x = id.x % target.width;
        const uint y = id.x / target.width;
        backdrop_texels[target.offset + (y * target.stride) + x] =
            tent_downsample(backdrop_level(push.level - 1), x, y);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sample_chain(uint3 id: SV_DispatchThreadID)
{
    if (id.x < push.count)
    {
        const float4 q = queries[id.x];
        const BackdropTexel t = backdrop_sample(q.xy, q.z, push.top);
        samples[2 * id.x] = float4(t.radiance, 0.0f);
        samples[(2 * id.x) + 1] = float4(t.transmittance, 0.0f);
    }
}
