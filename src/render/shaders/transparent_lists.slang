// The per-pixel fragment lists: transparent.slang's append fills them and post.slang sorts and
// composites them. Bindings and layouts match src/render/gpu/transparency.h and transparency.cpp.
// Needs shared/backdrop.slang before it, for transmission nodes' packed radiance.

// prep::BlendMode.
static const uint MODE_BLEND = 0;
static const uint MODE_ADDITIVE = 1;
static const uint MODE_MULTIPLY = 2;
static const uint MODE_TRANSMISSION = 3;
static const uint MODE_SHIFT = 30;
static const uint TRIANGLE_BITS = (1u << MODE_SHIFT) - 1;
static const uint LIST_END = 0xFFFFFFFF;
// Fragments sorted at once; deeper lists composite in successive batches of the nearest.
static const uint BATCH = 32;

// gpu::Node: 24 bytes.
struct Node
{
    // The fragment's depth bits. Depth is reverse-Z and positive, so a larger value, as float or
    // as bits, is nearer.
    uint depth;
    uint next;     // the pixel's next node, LIST_END at the end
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

// gpu::NODES_BINDING, HEADS_BINDING and STATE_BINDING.
[[vk::binding(20, 0)]] RWStructuredBuffer<Node> nodes;
[[vk::binding(21, 0)]] RWStructuredBuffer<uint> heads;
[[vk::binding(22, 0)]] RWStructuredBuffer<State> states;
// gpu::NODE_EXTRAS_BINDING, in scenes with transmission: per node, what a transmission node keeps
// beyond the node. Its color_rg holds the surface radiance S as RGB9E5 and color_ba the
// background weight's red and green as halves; x here holds the weight's blue as a half in the low
// bits, the blur's unorm8 code in bits 16 to 23 and the coverage's in bits 24 to 31, and y the
// screen offset in render pixels as halves.
[[vk::binding(28, 0)]] RWStructuredBuffer<uint2> node_extras;

// A transmission node's radiance, background weight and coverage.
struct TransmissionLayer
{
    float3 s;
    float3 w;
    float a;
};

TransmissionLayer transmission_layer(Node node, uint2 extras)
{
    TransmissionLayer layer;
    layer.s = rgb9e5_unpack(node.color_rg);
    layer.w = float3(unpackHalf2x16ToFloat(node.color_ba), unpackHalf2x16ToFloat(extras.x & 0xFFFF).x);
    layer.a = float(extras.x >> 24) * (1.0 / 255.0);
    return layer;
}

// The sort order: nearer first, then the lower draw-instance index, then the lower primitive. Node
// indices name distinct fragments, so the order is total.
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

// The list from `head` composited front to back: lf and tf of the fragments alone. `transmission`
// is whether the scene has transmission nodes, whose extras exist only then.
void composite_list(uint head, bool transmission, out float3 lf, out float3 tf)
{
    lf = float3(0.0, 0.0, 0.0);
    tf = float3(1.0, 1.0, 1.0);
    // The last fragment composited; a batch takes the nearest ones after it.
    bool resumed = false;
    uint last_depth = 0;
    uint last = LIST_END;
    // Depth and node side by side, one array access per entry: as two arrays, the composite took
    // 1.8 times as long on NVIDIA.
    uint2 entries[BATCH] = {};
    for (;;)
    {
        uint count = 0;
        for (uint n = head; n != LIST_END; n = nodes[n].next)
        {
            const uint depth = nodes[n].depth;
            if (resumed && !precedes(last_depth, last, depth, n))
            {
                continue;
            }
            if (count == BATCH && !precedes(depth, n, entries[BATCH - 1].x, entries[BATCH - 1].y))
            {
                continue;
            }
            // Insertion into the sorted batch; a full batch drops its farthest.
            uint at = min(count, BATCH - 1);
            while (at > 0)
            {
                const uint2 other = entries[at - 1];
                if (!precedes(depth, n, other.x, other.y))
                {
                    break;
                }
                entries[at] = other;
                --at;
            }
            entries[at] = uint2(depth, n);
            count = min(count + 1, BATCH);
        }
        for (uint k = 0; k < count; ++k)
        {
            const Node node = nodes[entries[k].y];
            if (transmission && (node.primitive >> MODE_SHIFT) == MODE_TRANSMISSION)
            {
                const TransmissionLayer layer = transmission_layer(node, node_extras[entries[k].y]);
                lf += tf * layer.a * layer.s;
                tf *= (1.0 - layer.a) + (layer.a * layer.w);
                continue;
            }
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
        last_depth = entries[BATCH - 1].x;
        last = entries[BATCH - 1].y;
    }
}
