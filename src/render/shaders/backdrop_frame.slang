// The refraction backdrop's buffer (gpu::BACKDROP_BINDING): the per-frame block the host writes
// (gpu::BackdropFrameBlock in src/render/gpu/backdrop.cpp), then every level's texels from byte
// BACKDROP_TEXELS, then one device depth per render pixel at the block's depth_base. The
// including shader declares `backdrop`, a ByteAddressBuffer or RWByteAddressBuffer, and includes
// shared/backdrop.slang first.

static const uint BACKDROP_LEVELS = 64; // byte offset of the levels in the block
static const uint BACKDROP_TEXELS = 320;

struct BackdropFrame
{
    float4 terms; // depth_guard's
    float eps_scale;
    float eps_offset;
    float width_scale; // backdrop_lod's
    uint r_min;        // refracts'
    uint chain_top;    // the full chain's last level, which backdrop_lod clamps to
    uint built_top;    // the last level built this frame, which sampling clamps to
    uint empty_lists;  // the resolve empties each list it walks, as in strips
    uint depth_stride; // render pixels from one depth row to the next
    uint depth_base;   // byte offset of the depths
};

BackdropFrame backdrop_frame()
{
    const uint4 a = backdrop.Load4(0);
    const uint4 b = backdrop.Load4(16);
    const uint4 c = backdrop.Load4(32);
    const uint d = backdrop.Load(48);
    BackdropFrame f;
    f.terms = asfloat(a);
    f.eps_scale = asfloat(b.x);
    f.eps_offset = asfloat(b.y);
    f.width_scale = asfloat(b.z);
    f.r_min = b.w;
    f.chain_top = c.x;
    f.built_top = c.y;
    f.empty_lists = c.z;
    f.depth_stride = c.w;
    f.depth_base = d;
    return f;
}

uint2 backdrop_texel_words(uint index)
{
    return backdrop.Load2(BACKDROP_TEXELS + (index * 8));
}

#include "backdrop.slang"

BackdropLevel backdrop_level(uint k)
{
    const uint4 v = backdrop.Load4(BACKDROP_LEVELS + (k * 16));
    BackdropLevel level;
    level.offset = v.x;
    level.width = v.y;
    level.height = v.z;
    level.stride = v.w;
    return level;
}

uint backdrop_depth_address(BackdropFrame f, uint2 p)
{
    return f.depth_base + (((p.y * f.depth_stride) + p.x) * 4);
}

// The device depth of the nearest content the backdrop holds at render pixel `p`, 0 for far.
float backdrop_depth(BackdropFrame f, uint2 p)
{
    return asfloat(backdrop.Load(backdrop_depth_address(f, p)));
}
