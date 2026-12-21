// Transparency on the GPU: blend-class fragments, shaded by shade.slang's shade_triangle, append
// nodes to per-pixel linked lists, which post.slang's post_transparent sorts and composites.
// Bindings and layouts match src/render/gpu/transparency.h and transparency.cpp; the raster's
// vertex shader is visibility.slang's.

#include "shade.slang"
#include "transparent_lists.slang"

// gpu::COUNT_LIMIT. The counter stops near it, so it cannot wrap to the index of a live node:
// invocations that read it below the limit race past it by at most their own number.
static const uint COUNT_LIMIT = 1u << 31;

void append_node(float4 position, uint instance, uint primitive)
{
    if (states[0].count >= COUNT_LIMIT)
    {
        return;
    }
    uint index = 0;
    InterlockedAdd(states[0].count, 1, index);
    if (index >= states[0].capacity)
    {
        return;
    }
    const Frame f = frames[0];
    const uint2 pixel = uint2(position.xy);
    const uint mode = materials[draws[instance_draws[instance]].material].flags.w;
    const Shaded shaded = shade_triangle(f, instance, primitive, pixel, mode != MODE_MULTIPLY, true);
    uint next = LIST_END;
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

// Early tests reject fragments behind the opaque depth before they append a node.
[shader("fragment")]
[earlydepthstencil]
void transparent_fragment(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, uint primitive: SV_PrimitiveID)
{
    append_node(position, instance, primitive);
}

// The same for visibility_vertex_pulled's triangles.
[shader("fragment")]
[earlydepthstencil]
void transparent_fragment_pulled(
    float4 position: SV_Position, nointerpolation uint instance: INSTANCE, nointerpolation uint primitive: PRIMITIVE)
{
    append_node(position, instance, primitive);
}
