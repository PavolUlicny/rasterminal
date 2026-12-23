// The refraction backdrop's buffer accesses on the GPU, one texel per call, around the shared
// formulas of shared/backdrop.slang, which goes before this file with the type aliases;
// src/render/cpu/transparency/backdrop.h holds the CPU's, which take the same steps in the same order.
//
// The including shader defines `uint2 backdrop_texel_words(uint index)`, which reads texel `index`
// of the buffer holding every level, and `BackdropLevel backdrop_level(uint k)`, which returns
// level k's place in it.

// render::BackdropLevel (src/render/backdrop.h).
struct BackdropLevel
{
    uint offset;
    uint width;
    uint height;
    uint stride;
};

struct BackdropTexel
{
    float3 radiance;
    float3 transmittance;
};

BackdropTexel backdrop_texel(BackdropLevel level, uint x, uint y)
{
    const uint2 words = backdrop_texel_words(level.offset + (y * level.stride) + x);
    BackdropTexel t;
    t.radiance = rgb9e5_unpack(words.x);
    t.transmittance = unorm10x3_unpack(words.y);
    return t;
}

// Tap `i` of 4 of the tent around texel `c` of the level above: 2c - 1 + i, clamped to `size`.
uint backdrop_tap(uint c, uint i, uint size)
{
    return min(max((2 * c) + i, 1u) - 1, size - 1);
}

// Texel (x, y) of the level above `source`, packed: tent_combine along each of the four source
// rows, then down the four results.
uint2 tent_downsample(BackdropLevel source, uint x, uint y)
{
    float3 radiance[4];
    float3 transmittance[4];
    for (uint r = 0; r < 4; ++r)
    {
        const uint sy = backdrop_tap(y, r, source.height);
        BackdropTexel row[4];
        for (uint c = 0; c < 4; ++c)
        {
            row[c] = backdrop_texel(source, backdrop_tap(x, c, source.width), sy);
        }
        radiance[r] = tent_combine(row[0].radiance, row[1].radiance, row[2].radiance, row[3].radiance);
        transmittance[r] =
            tent_combine(row[0].transmittance, row[1].transmittance, row[2].transmittance, row[3].transmittance);
    }
    return uint2(rgb9e5_pack(tent_combine(radiance[0], radiance[1], radiance[2], radiance[3])),
                 unorm10x3_pack(tent_combine(transmittance[0], transmittance[1], transmittance[2], transmittance[3])));
}

// Level `k`, laid out as `level`, read bilinearly at level-0 position `p`.
BackdropTexel backdrop_bilinear_at(BackdropLevel level, uint k, float2 p)
{
    const float scale = backdrop_level_scale(k);
    const float px = backdrop_position(p.x, scale, float(level.width));
    const float py = backdrop_position(p.y, scale, float(level.height));
    const float x0 = floor(px);
    const float y0 = floor(py);
    const uint ix = uint(x0);
    const uint iy = uint(y0);
    const uint ix1 = min(ix + 1, level.width - 1);
    const uint iy1 = min(iy + 1, level.height - 1);
    const BackdropTexel c00 = backdrop_texel(level, ix, iy);
    const BackdropTexel c10 = backdrop_texel(level, ix1, iy);
    const BackdropTexel c01 = backdrop_texel(level, ix, iy1);
    const BackdropTexel c11 = backdrop_texel(level, ix1, iy1);
    const float fx = px - x0;
    const float fy = py - y0;
    BackdropTexel t;
    t.radiance = backdrop_bilinear(c00.radiance, c10.radiance, c01.radiance, c11.radiance, fx, fy);
    t.transmittance =
        backdrop_bilinear(c00.transmittance, c10.transmittance, c01.transmittance, c11.transmittance, fx, fy);
    return t;
}

// The backdrop at level-0 position `p` blurred to level `lod`, mixed from the two levels
// backdrop_level_mix picks among levels 0 to `top`.
BackdropTexel backdrop_sample(float2 p, float lod, uint top)
{
    const float2 mix = backdrop_level_mix(lod, float(top));
    const uint lower = uint(mix.x);
    const uint upper = min(lower + 1, top);
    const BackdropTexel a = backdrop_bilinear_at(backdrop_level(lower), lower, p);
    const BackdropTexel b = backdrop_bilinear_at(backdrop_level(upper), upper, p);
    BackdropTexel t;
    t.radiance = lerp(a.radiance, b.radiance, mix.y);
    t.transmittance = lerp(a.transmittance, b.transmittance, mix.y);
    return t;
}
