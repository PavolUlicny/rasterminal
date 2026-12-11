// Transparency on the GPU (PLAN 5.5): blend-class fragments, shaded by shade.slang's
// shade_triangle, append nodes to per-pixel linked lists, and a compute resolve sorts each
// pixel's list and composites it front to back over the opaque result with per-channel
// transmittance (PLAN 5.9). Bindings and layouts match src/render/gpu/transparency.h and
// transparency.cpp; the raster's vertex shader is visibility.slang's.

#include "shade.slang"

// prep::BlendMode.
static const uint MODE_BLEND = 0;
static const uint MODE_ADDITIVE = 1;
static const uint MODE_MULTIPLY = 2;
static const uint MODE_SHIFT = 30;
static const uint TRIANGLE_BITS = (1u << MODE_SHIFT) - 1;
// Fragments sorted at once; deeper lists composite in successive batches of the nearest.
static const uint BATCH = 32;

// gpu::Node: 24 bytes.
struct Node
{
    // The fragment's depth bits. Depth is reverse-Z and positive, so a larger value, as float or
    // as bits, is nearer.
    uint depth;
    uint next;     // the pixel's next node, NONE at the end
    uint color_rg; // straight color and alpha as halves: red and green
    uint color_ba; // blue and alpha
    uint instance;
    uint primitive; // the triangle, with prep::BlendMode in the top two bits
};

// gpu::TransparencyState: the node counter, which keeps counting past the pool, the pool's
// capacity in nodes and the row stride of the head pointers.
struct State
{
    uint count;
    uint capacity;
    uint stride;
    uint unused;
};

struct ResolvePush
{
    uint width;
    uint first_row;
    uint rows;
    uint unused;
};

[[vk::push_constant]] ConstantBuffer<ResolvePush> resolve_push;

// gpu::NODES_BINDING, HEADS_BINDING, STATE_BINDING and TRANSMITTANCE_BINDING.
[[vk::binding(20, 0)]] RWStructuredBuffer<Node> nodes;
[[vk::binding(21, 0)]] RWStructuredBuffer<uint> heads;
[[vk::binding(22, 0)]] RWStructuredBuffer<State> states;
// Red and green transmittance as halves; blue stays in the radiance target's alpha.
[[vk::binding(35, 0)]] [format("r32ui")] RWTexture2D<uint> transmittance;

// Early tests reject fragments behind the opaque depth before they append a node.
[shader("fragment")]
[earlydepthstencil]
void transparent_fragment(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, uint primitive: SV_PrimitiveID)
{
    const Frame f = frames[0];
    const uint2 pixel = uint2(position.xy);
    const uint mode = materials[draws[instance_draws[instance]].material].flags.w;
    const Shaded shaded = shade_triangle(f, instance, primitive, pixel, mode != MODE_MULTIPLY, true);
    uint index = 0;
    InterlockedAdd(states[0].count, 1, index);
    if (index >= states[0].capacity)
    {
        return;
    }
    uint next = NONE;
    InterlockedExchange(heads[(pixel.y * states[0].stride) + pixel.x], index, next);
    const float3 color = min(shaded.color, HALF_MAX);
    Node node;
    node.depth = asuint(position.z);
    node.next = next;
    node.color_rg = packHalf2x16(color.xy);
    node.color_ba = packHalf2x16(float2(color.z, shaded.opacity));
    node.instance = instance;
    node.primitive = primitive | (mode << MODE_SHIFT);
    nodes[index] = node;
}

// The sort order of PLAN 5.5: nearer first, then the lower draw-instance index, then the lower
// primitive. Node indices name distinct fragments, so the order is total.
bool precedes(uint depth_a, uint a, uint depth_b, uint b)
{
    if (depth_a != depth_b)
    {
        return depth_a > depth_b;
    }
    const Node na = nodes[a];
    const Node nb = nodes[b];
    if (na.instance != nb.instance)
    {
        return na.instance < nb.instance;
    }
    return (na.primitive & TRIANGLE_BITS) < (nb.primitive & TRIANGLE_BITS);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void transparent_resolve(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= resolve_push.width || id.y >= resolve_push.rows)
    {
        return;
    }
    const uint2 pixel = uint2(id.x, resolve_push.first_row + id.y);
    const uint head = heads[(pixel.y * states[0].stride) + pixel.x];
    const float4 lt = radiance[pixel];
    if (head == NONE)
    {
        transmittance[pixel] = packHalf2x16(lt.ww);
        return;
    }

    float3 lf = float3(0.0, 0.0, 0.0);
    float3 tf = float3(1.0, 1.0, 1.0);
    // The last fragment composited; a batch takes the nearest ones after it.
    bool resumed = false;
    uint last_depth = 0;
    uint last = NONE;
    uint depths[BATCH] = {};
    uint batch[BATCH] = {};
    for (;;)
    {
        uint count = 0;
        for (uint n = head; n != NONE; n = nodes[n].next)
        {
            const uint depth = nodes[n].depth;
            if (resumed && !precedes(last_depth, last, depth, n))
            {
                continue;
            }
            if (count == BATCH && !precedes(depth, n, depths[BATCH - 1], batch[BATCH - 1]))
            {
                continue;
            }
            // Insertion into the sorted batch; a full batch drops its farthest.
            uint at = min(count, BATCH - 1);
            while (at > 0 && precedes(depth, n, depths[at - 1], batch[at - 1]))
            {
                depths[at] = depths[at - 1];
                batch[at] = batch[at - 1];
                --at;
            }
            depths[at] = depth;
            batch[at] = n;
            count = min(count + 1, BATCH);
        }
        for (uint k = 0; k < count; ++k)
        {
            const Node node = nodes[batch[k]];
            const float2 ba = unpackHalf2x16ToFloat(node.color_ba);
            const float3 c = float3(unpackHalf2x16ToFloat(node.color_rg), ba.x);
            const float a = ba.y;
            const uint mode = node.primitive >> MODE_SHIFT;
            if (mode == MODE_MULTIPLY)
            {
                tf *= lerp(float3(1.0, 1.0, 1.0), c, a);
            }
            else
            {
                lf += tf * a * c;
                if (mode == MODE_BLEND)
                {
                    tf *= 1.0 - a;
                }
            }
        }
        // No early exit on opacity: every fragment composites, so deep pixels stay exact.
        if (count < BATCH)
        {
            break;
        }
        resumed = true;
        last_depth = depths[BATCH - 1];
        last = batch[BATCH - 1];
    }
    // TODO(5.2a): multiply the opaque pass's overlay coverage by mean(tf).
    const float3 l = lf + (tf * lt.xyz);
    const float3 t = tf * lt.w;
    radiance[pixel] = float4(min(l, HALF_MAX), t.z);
    transmittance[pixel] = packHalf2x16(t.xy);
}
