// The Wireframe style's lines (PLAN 5.8.3): every corner of a triangle whose edge mask has bit
// corner + 3 set draws the edge to the next corner as a screen-aligned quad with flat ends, with no
// depth test, and each covered pixel center blends the line's coverage into the coverage target
// with premultiplied over. Every line shares one color, which the post pass applies, so the target
// holds coverage alone. Bindings and layouts match src/render/gpu/wire_lines.h and wire_lines.cpp.

typealias real = float;
typealias real2 = float2;
typealias real3 = float3;
typealias real4 = float4;
typealias mask = bool;
typealias ivec = int;
typealias uvec = uint;
typealias sint = int;
typealias sreal = float;

#include "shared/brdf.slang"
#include "shared/ibl.slang"
#include "shared/material.slang"
#include "shared/srgb.slang"
#include "shared/styles.slang"
#include "surface.slang"

// gpu::WireLines' frame record.
struct WireFrame
{
    float4 clip[4]; // rows x, y, z and w of projection times view
    float4 size;    // render width and height, the quad's half width, and half the line width
};

// gpu::EDGE_MASKS_BINDING: a byte per triangle, read as the word holding it.
[[vk::binding(26, 0)]] ByteAddressBuffer edge_masks;
// gpu::WIRE_FRAME_BINDING, WIRE_DRAWS_BINDING and DEFORMED_POSITIONS_BINDING.
[[vk::binding(27, 0)]] StructuredBuffer<WireFrame> wire_frames;
// Per draw: its first position in deformed_positions, or NONE for the primitive's own.
[[vk::binding(28, 0)]] StructuredBuffer<uint> wire_draws;
[[vk::binding(29, 0)]] ByteAddressBuffer deformed_positions;

struct WireVaryings
{
    float4 position : SV_Position;
    nointerpolation float4 ends : ENDS; // the clipped segment's ends in render pixels
};

// Eighteen vertices per triangle (gpu::WIRE_VERTICES): six for the quad of each corner's edge. A
// corner without its bit draws nothing.
[shader("vertex")]
WireVaryings wire_vertex(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID)
{
    WireVaryings out;
    out.position = NOWHERE;
    out.ends = float4(0.0, 0.0, 0.0, 0.0);
    const uint triangle = vertex / 18;
    const uint corner = (vertex / 6) % 3;
    const uint d = instance_draws[instance];
    const Primitive record = primitives[draws[d].primitive];
    const uint at = record.first_edge + triangle;
    const uint edges = edge_masks.Load(at & ~3u) >> ((at & 3u) * 8u);
    if ((edges & (8u << corner)) == 0)
    {
        return out;
    }
    const uint first = record.first_index + (triangle * 3);
    const uint a = indices.Load((first + corner) * 4);
    const uint b = indices.Load((first + ((corner + 1) % 3)) * 4);
    const uint deformed = wire_draws[d];
    const float3 pa = deformed != NONE ? asfloat(deformed_positions.Load3((deformed + a) * 12))
                                       : position_of(record.first_vertex + a);
    const float3 pb = deformed != NONE ? asfloat(deformed_positions.Load3((deformed + b) * 12))
                                       : position_of(record.first_vertex + b);
    const Instance t = instances[instance];
    const WireFrame f = wire_frames[0];
    const float4 ha = float4(transformed(t, pa), 1.0);
    const float4 hb = float4(transformed(t, pb), 1.0);
    const float4 ca = float4(dot(f.clip[0], ha), dot(f.clip[1], ha), dot(f.clip[2], ha), dot(f.clip[3], ha));
    const float4 cb = float4(dot(f.clip[0], hb), dot(f.clip[1], hb), dot(f.clip[2], hb), dot(f.clip[3], hb));
    const SegmentCorner s = segment_corner(ca, cb, f.size.z, vertex % 6, f.size.xy);
    out.position = s.position;
    out.ends = s.ends;
    return out;
}

// The coverage of the line at the pixel center, from its distance to the segment's line; the quad
// reaches half a pixel past the line so its antialiased border is drawn.
[shader("fragment")]
float4 wire_fragment(float4 position: SV_Position, nointerpolation float4 ends: ENDS) : SV_Target
{
    const float2 along = ends.zw - ends.xy;
    const float2 p = position.xy - ends.xy;
    const float distance = abs((along.x * p.y) - (along.y * p.x)) * rsqrt(dot(along, along));
    const float coverage = line_coverage(distance, wire_frames[0].size.w);
    return float4(coverage, 0.0, 0.0, coverage);
}
