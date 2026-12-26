// Transparency on the GPU: blend-class fragments, shaded by shade.slang's shade_triangle, append
// nodes to per-pixel linked lists, which post.slang's post_transparent sorts and composites.
// Bindings and layouts match src/render/gpu/transparency.h and transparency.cpp; the raster's
// vertex shader is visibility.slang's.

#include "shade.slang"
#include "shared/backdrop.slang"
#include "transparent_lists.slang"

// gpu::COUNT_LIMIT. The counter stops near it, so it cannot wrap to the index of a live node:
// invocations that read it below the limit race past it by at most their own number.
static const uint COUNT_LIMIT = 1u << 31;
// gpu::MATERIAL_COVERAGE_MASK and MATERIAL_COVERAGE_BLEND: a transmissive material's coverage mode.
static const uint MATERIAL_COVERAGE_MASK = 8;
static const uint MATERIAL_COVERAGE_BLEND = 16;

// A unorm8 code of `x` in [0, 1].
uint unorm8_of(float x)
{
    return uint(floor((saturate(x) * 255.0) + 0.5));
}

// A transmissive fragment's node and its extras. A masked one below the cutoff appends nothing, so
// its coverage is read before the pool's counter takes a node.
void append_transmission(Frame f, Material m, float4 position, uint instance, uint primitive)
{
    const uint2 pixel = uint2(position.xy);
    const Triangle t = triangle_at(f, instance, primitive, pixel);
    float a = 1.0;
    if ((m.flags.x & (MATERIAL_COVERAGE_MASK | MATERIAL_COVERAGE_BLEND)) != 0)
    {
        const float opacity = opacity_at(m, t.primitive, t.c, t.local);
        // NaN opacity does not cover, as in the visibility pass.
        if ((m.flags.x & MATERIAL_COVERAGE_MASK) != 0 && !(opacity >= m.opacity.y))
        {
            return;
        }
        a = (m.flags.x & MATERIAL_COVERAGE_MASK) != 0 ? 1.0 : opacity;
    }
    uint index = 0;
    InterlockedAdd(states[0].count, 1, index);
    if (index >= states[0].capacity)
    {
        return;
    }
    const Shaded shaded = shade_surface(f, t, instance, true, false, 1.0);
    uint next = LIST_END;
    InterlockedExchange(heads[(pixel.y * states[0].stride) + pixel.x], index, next);
    Node node;
    node.depth = asuint(position.z);
    node.next = next;
    node.color_rg = rgb9e5_pack(shaded.color);
    node.color_ba = packHalf2x16(shaded.weight.xy);
    node.instance = instance;
    node.primitive = primitive | (MODE_TRANSMISSION << MODE_SHIFT);
    nodes[index] = node;
    // packHalf2x16 rather than f32tof16, which needs the Float16 capability.
    const uint weight_b = packHalf2x16(float2(shaded.weight.z, 0.0));
    node_extras[index] =
        uint2(weight_b | (unorm8_of(shaded.blur) << 16) | (unorm8_of(a) << 24), packHalf2x16(shaded.offset));
    if ((SCENE_LAYERS & (1u << LAYER_DISPERSION)) != 0)
    {
        node_extras[states[0].capacity + index] = uint2(packHalf2x16(shaded.red), packHalf2x16(shaded.blue));
    }
}

void append_node(float4 position, uint instance, uint primitive)
{
    if (states[0].count >= COUNT_LIMIT)
    {
        return;
    }
    const Frame f = frames[0];
    const Material m = materials[draws[instance_draws[instance]].material];
    const uint mode = m.flags.w;
    if ((SCENE_LAYERS & (1u << LAYER_TRANSMISSION)) != 0 && mode == MODE_TRANSMISSION)
    {
        append_transmission(f, m, position, instance, primitive);
        return;
    }
    uint index = 0;
    InterlockedAdd(states[0].count, 1, index);
    if (index >= states[0].capacity)
    {
        return;
    }
    const uint2 pixel = uint2(position.xy);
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
