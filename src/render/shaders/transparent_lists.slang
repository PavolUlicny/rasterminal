// The per-pixel fragment lists: transparent.slang's append fills them and post.slang sorts and
// composites them. Bindings and layouts match src/render/gpu/transparency.h and transparency.cpp.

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
// beyond the node. The node's two color words and the low half of x here hold the surface radiance S
// and the background weight as six small floats (pack_transmission); x holds the blur's unorm8 code
// in bits 16 to 23 and the coverage's in bits 24 to 31, and y the screen offset in render pixels as
// halves. In scenes with dispersion as many entries again follow the pool's, which hold how far red
// light's offset (x) and blue light's (y) lie from that one, as halves too: whole offsets of red and
// blue would round away most of their distance.
[[vk::binding(28, 0)]] RWStructuredBuffer<uint2> node_extras;

// A transmission node's radiance, background weight and coverage.
struct TransmissionLayer
{
    float3 s;
    float3 w;
    float a;
};

// Values that `stored` clamped as 13-bit floats, two in the low bits of the result: halves without
// the sign and, rounded, the last two bits. Each channel keeps its own exponent, since a dim channel
// beside a bright one would show the steps of a shared one.
uint small_floats(float2 v)
{
    const uint halves = packHalf2x16(v);
    // The largest half would round up to infinity.
    const uint x = min((halves & 0xFFFF) + 2, 0x7BFF) >> 2;
    const uint y = min((halves >> 16) + 2, 0x7BFF) >> 2;
    return x | (y << 13);
}

float2 small_floats_of(uint codes)
{
    return unpackHalf2x16ToFloat(((codes & 0x1FFF) << 2) | (((codes >> 13) & 0x1FFF) << 18));
}

// The radiance and the weight in two words and the low half of a third. The weight's blue lies in the
// bits the other five leave.
uint3 pack_transmission(float3 s, float3 w)
{
    const uint blue = small_floats(float2(w.z, 0.0));
    return uint3(
        small_floats(s.xy) | (blue << 26), small_floats(float2(s.z, w.x)) | ((blue >> 6) << 26),
        small_floats(float2(w.y, 0.0)) | ((blue >> 12) << 13));
}

TransmissionLayer transmission_layer(Node node, uint2 extras)
{
    TransmissionLayer layer;
    const float2 mixed = small_floats_of(node.color_ba);
    const uint blue = (node.color_rg >> 26) | ((node.color_ba >> 26) << 6) | (((extras.x >> 13) & 1) << 12);
    layer.s = float3(small_floats_of(node.color_rg), mixed.x);
    layer.w = float3(mixed.y, small_floats_of((extras.x & 0x1FFF) | (blue << 13)));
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

// Whether a transmission node with `extras` refracts, so the backdrop stands behind it: it covers
// something and shifts the background by a sixteenth of a pixel or more, or blurs it at least as
// much as roughness code `r_min` does. Integer and exact half comparisons, so every pass agrees.
bool refracts(uint2 extras, uint r_min)
{
    const uint a_code = extras.x >> 24;
    const uint r_code = (extras.x >> 16) & 0xFF;
    const float2 offset = unpackHalf2x16ToFloat(extras.y);
    return a_code > 0 && (max(abs(offset.x), abs(offset.y)) >= 1.0 / 16.0 || r_code >= r_min);
}

// How composite_list walks a list: every node; the nodes in front of the first refracting one,
// which it returns; or the nodes behind that one, or every node when none refracts.
static const uint WALK_ALL = 0;
static const uint WALK_FRONT = 1;
static const uint WALK_BEHIND = 2;

struct ListComposite
{
    float3 lf; // what the walked fragments add
    float3 tf; // and let through
    uint refracting; // the first refracting node, LIST_END without one or under WALK_ALL
    // The depth bits of the first node lf and tf hold, and whether there is one.
    uint first_depth;
    bool has_first;
};

// The list from `head` composited front to back, the fragments alone, as `walk` says.
// `transmission` is whether the scene has transmission nodes, whose extras exist only then.
ListComposite composite_list(uint head, bool transmission, uint walk, uint r_min)
{
    ListComposite out;
    out.lf = float3(0.0, 0.0, 0.0);
    out.tf = float3(1.0, 1.0, 1.0);
    out.refracting = LIST_END;
    out.first_depth = 0;
    out.has_first = false;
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
            const uint index = entries[k].y;
            const Node node = nodes[index];
            const uint mode = node.primitive >> MODE_SHIFT;
            if (transmission && mode == MODE_TRANSMISSION)
            {
                const uint2 extras = node_extras[index];
                if (walk != WALK_ALL && out.refracting == LIST_END && refracts(extras, r_min))
                {
                    out.refracting = index;
                    if (walk == WALK_FRONT)
                    {
                        return out;
                    }
                    // What lies behind starts over.
                    out.lf = float3(0.0, 0.0, 0.0);
                    out.tf = float3(1.0, 1.0, 1.0);
                    out.has_first = false;
                    continue;
                }
                if (!out.has_first)
                {
                    out.first_depth = node.depth;
                    out.has_first = true;
                }
                const TransmissionLayer layer = transmission_layer(node, extras);
                out.lf += out.tf * layer.a * layer.s;
                out.tf *= (1.0 - layer.a) + (layer.a * layer.w);
                continue;
            }
            if (!out.has_first)
            {
                out.first_depth = node.depth;
                out.has_first = true;
            }
            const float2 ba = unpackHalf2x16ToFloat(node.color_ba);
            const float3 c = float3(unpackHalf2x16ToFloat(node.color_rg), ba.x);
            const float a = ba.y;
            if (mode == MODE_MULTIPLY)
            {
                out.tf *= lerp(float3(1.0, 1.0, 1.0), c, a);
            }
            else
            {
                out.lf += out.tf * a * c;
                if (mode == MODE_BLEND)
                {
                    out.tf *= 1.0 - a;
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
    return out;
}
