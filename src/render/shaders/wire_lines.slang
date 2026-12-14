// The Wireframe style's lines (PLAN 5.8.3): every corner of a triangle whose edge mask has bit
// corner + 3 set draws the edge to the next corner as a screen-aligned quad with flat ends, with no
// depth test, and each covered pixel center blends the line's coverage into the coverage target
// with premultiplied over. Every line shares one color, which the post pass applies, so the target
// holds coverage alone. The drawn corners are first compacted into a segment list, in triangle and
// corner order, so each segment costs four vertices. Bindings and layouts match
// src/render/gpu/wire_lines.h and wire_lines.cpp.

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
// gpu::WIRE_SEGMENTS_BINDING: per drawn corner, its primitive-local triangle times 3 plus the
// corner. The build passes bind their output there instead, and their jobs at WIRE_JOBS_BINDING.
[[vk::binding(30, 0)]] StructuredBuffer<uint> segments;
[[vk::binding(30, 0)]] RWStructuredBuffer<uint> build_out;
// gpu::WireLines' build job: a block of up to WIRE_BLOCK triangles of one primitive.
struct BuildJob
{
    uint record;   // the primitive's record
    uint first;    // its first triangle in the block
    uint count;    // triangles in the block
    uint offset;   // the write pass: the block's first segment
};
[[vk::binding(31, 0)]] StructuredBuffer<BuildJob> build_jobs;

struct BuildPush
{
    uint blocks;
};
[[vk::push_constant]] ConstantBuffer<BuildPush> build_push;

struct WireVaryings
{
    float4 position : SV_Position;
    nointerpolation float4 ends : ENDS; // the clipped segment's ends in render pixels
};

// Indexed draws of four vertices per segment (gpu::WireLines): the command's vertex offset makes
// the vertex id count from the draw's first segment times 4. Vertex q is the quad corner
// segment_corner numbers 0, 1, 5 and 2, and the index pattern 0 1 3 0 3 2 rebuilds its two
// triangles in their order.
[shader("vertex")]
WireVaryings wire_vertex(uint vertex: SV_VulkanVertexID, uint instance: SV_VulkanInstanceID)
{
    const uint word = segments[vertex / 4];
    const uint triangle = word / 3;
    const uint corner = word % 3;
    const uint d = instance_draws[instance];
    const Primitive record = primitives[draws[d].primitive];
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
    const uint q = vertex % 4;
    const uint quad = q == 0 ? 0 : q == 1 ? 1 : q == 2 ? 5 : 2;
    const SegmentCorner s = segment_corner(ca, cb, f.size.z, quad, f.size.xy);
    WireVaryings out;
    out.position = s.position;
    out.ends = s.ends;
    return out;
}

// Each build thread takes four consecutive triangles of its job's block (gpu::WIRE_BLOCK is 1024).
static const uint BUILD_THREADS = 256;
static const uint TRIANGLES_PER_THREAD = 4;

// Groups past 65535 in x continue in y.
uint build_block(uint3 group)
{
    return group.x + (group.y * 65535);
}

// The wire bits (3 to 5) of triangle `k` of this thread in `job`, shifted down to bits 0 to 2.
uint wire_bits(BuildJob job, uint thread, uint k)
{
    const uint local = (thread * TRIANGLES_PER_THREAD) + k;
    if (local >= job.count)
    {
        return 0;
    }
    const uint at = primitives[job.record].first_edge + job.first + local;
    return (edge_masks.Load(at & ~3u) >> (((at & 3u) * 8u) + 3u)) & 7u;
}

uint thread_segments(BuildJob job, uint thread)
{
    uint n = 0;
    for (uint k = 0; k < TRIANGLES_PER_THREAD; ++k)
    {
        n += countbits(wire_bits(job, thread, k));
    }
    return n;
}

groupshared uint build_scan[BUILD_THREADS];

// Each block's segment count, which the host reads to place the blocks.
[shader("compute")]
[numthreads(256, 1, 1)]
void wire_count(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    const uint block = build_block(group);
    if (block >= build_push.blocks)
    {
        return;
    }
    build_scan[thread] = thread_segments(build_jobs[block], thread);
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = BUILD_THREADS / 2; stride > 0; stride /= 2)
    {
        if (thread < stride)
        {
            build_scan[thread] += build_scan[thread + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread == 0)
    {
        build_out[block] = build_scan[0];
    }
}

// The block's segments from its offset, in triangle and corner order, which keeps the order the
// lines blend in independent of the build.
[shader("compute")]
[numthreads(256, 1, 1)]
void wire_write(uint3 group: SV_GroupID, uint thread: SV_GroupIndex)
{
    const uint block = build_block(group);
    if (block >= build_push.blocks)
    {
        return;
    }
    const BuildJob job = build_jobs[block];
    const uint mine = thread_segments(job, thread);
    build_scan[thread] = mine;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 1; step < BUILD_THREADS; step *= 2)
    {
        const uint sum = build_scan[thread] + (thread >= step ? build_scan[thread - step] : 0);
        GroupMemoryBarrierWithGroupSync();
        build_scan[thread] = sum;
        GroupMemoryBarrierWithGroupSync();
    }
    uint at = job.offset + build_scan[thread] - mine;
    for (uint k = 0; k < TRIANGLES_PER_THREAD; ++k)
    {
        const uint bits = wire_bits(job, thread, k);
        const uint triangle = job.first + (thread * TRIANGLES_PER_THREAD) + k;
        for (uint corner = 0; corner < 3; ++corner)
        {
            if ((bits & (1u << corner)) != 0)
            {
                build_out[at] = (triangle * 3) + corner;
                ++at;
            }
        }
    }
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
