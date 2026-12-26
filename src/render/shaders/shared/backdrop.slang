// The refraction backdrop: the packing of its texels, the tent kernel of its mip chain, the
// bilinear lookup between levels, the level a blur reads and the depth guard of an offset sample.
// The backends own the buffers and the fetches; these are the formulas both evaluate.
//
// A texel is two words: radiance as RGB9E5 (the shared-exponent format of
// EXT_texture_shared_exponent: three 9-bit mantissas over one 5-bit exponent biased by 15) and
// transmittance as three 10-bit unorm codes, red in the low bits of each.

// The largest RGB9E5 value, 511/512 of 2^16.
static const sreal RGB9E5_MAX = 65408.0f;
// log2(5/3) / 2: a tent chain's footprint is wider than the box chain's of the Sample Renderer
// (counting the bilinear reconstruction both share, its variance tends to 5/3 of theirs), so a
// blur reads this much less far up it.
static const sreal BACKDROP_TENT_LOD = 0.368482797f;

// The integer value of whole `x` in [0, 2^23): adding 2^23 puts it in the mantissa bits.
inline uvec code_of(real x)
{
    return asuint(x + 8388608.0f) - 0x4b000000u;
}

// A 9-bit code over 512 and a 10-bit code over 1024, exactly: the code in the top mantissa bits of
// a real in [1, 2), less 1. Not 2^23 + code less 2^23, as code_of works: a GPU compiler may move
// that subtraction past a later lerp of the decoded values, whose result then rounds to whole
// codes, where here the move costs at most an ulp of 1.
inline real code9_fraction(uvec code)
{
    return asfloat((code << 14u) | 0x3f800000u) - 1.0f;
}

inline real code10_fraction(uvec code)
{
    return asfloat((code << 13u) | 0x3f800000u) - 1.0f;
}

// `x` >= 0 rounded half up, exactly: floor(x + 0.5) rounds x + 0.5 first, which carries values
// just below a half up. x - floor(x) is exact.
inline real round_half_up(real x)
{
    const real whole = floor(x);
    return whole + select(x - whole >= 0.5f, 1.0f, 0.0f);
}

// A channel within RGB9E5's range: negative values and NaN (whose comparison is false) give 0.
inline real rgb9e5_channel(real c)
{
    return min(select(c > 0.0f, c, 0.0f), RGB9E5_MAX);
}

// Radiance as RGB9E5, each channel rounded half up to the step of the shared exponent, which the
// largest channel sets: floor(log2(largest)) + 16, at least 0, read from the float's exponent bits.
// When the largest channel rounds up to 512 steps the exponent grows by one, which the clamp to
// RGB9E5_MAX keeps within 31.
inline uvec rgb9e5_pack(real3 color)
{
    const real r = rgb9e5_channel(color.x);
    const real g = rgb9e5_channel(color.y);
    const real b = rgb9e5_channel(color.z);
    const real largest = max(max(r, g), b);
    const uvec biased = asuint(largest) >> 23u;
    const uvec e = select(biased > 111u, biased - 111u, 0u);
    // 1 over the step 2^(e - 24): exact, as a power of two.
    const real scale = asfloat((151u - e) << 23u);
    const mask carry = round_half_up(largest * scale) >= 512.0f;
    const uvec exponent = select(carry, e + 1u, e);
    const real s = select(carry, scale * 0.5f, scale);
    return code_of(round_half_up(r * s)) | (code_of(round_half_up(g * s)) << 9u) |
           (code_of(round_half_up(b * s)) << 18u) | (exponent << 27u);
}

inline real3 rgb9e5_unpack(uvec word)
{
    // 512 steps, 2^(e - 15).
    const real range = asfloat(((word >> 27u) + 112u) << 23u);
    const real3 color = real3(
        code9_fraction(word & 511u) * range, code9_fraction((word >> 9u) & 511u) * range,
        code9_fraction((word >> 18u) & 511u) * range);
    return color;
}

// A channel's 10-bit code, rounded half up; values outside [0, 1] clamp and NaN gives 0.
inline uvec unorm10_code(real c)
{
    return code_of(round_half_up(min(select(c > 0.0f, c, 0.0f), 1.0f) * 1023.0f));
}

inline uvec unorm10x3_pack(real3 color)
{
    return unorm10_code(color.x) | (unorm10_code(color.y) << 10u) | (unorm10_code(color.z) << 20u);
}

// Scales by the rounded 1024/1023 rather than dividing, so both backends round alike; codes 0 and
// 1023 still give exactly 0 and 1.
inline real3 unorm10x3_unpack(uvec word)
{
    const real scale = 1024.0f / 1023.0f;
    const real3 color = real3(
        code10_fraction(word & 1023u) * scale, code10_fraction((word >> 10u) & 1023u) * scale,
        code10_fraction((word >> 20u) & 1023u) * scale);
    return color;
}

// One axis of the tent kernel that builds level k + 1 from level k: taps 2x - 1 to 2x + 2 of level
// k weighted 1, 3, 3, 1 over 8, centered on the corner 2x + 1. The callers clamp the taps to the
// level.
inline real3 tent_combine(real3 a, real3 b, real3 c, real3 d)
{
    return ((a + d) + ((b + c) * 3.0f)) * 0.125f;
}

// 2^-k for mip level k <= 127, exactly.
inline real backdrop_level_scale(uvec k)
{
    return asfloat((127u - k) << 23u);
}

// Where a level-0 texel position `p` (texel centers at whole numbers) falls on one axis of a level
// of `size` texels whose backdrop_level_scale is `scale`, clamped to the last texel center rather
// than scaled through the size, which drifts on odd sizes.
inline real backdrop_position(real p, real scale, real size)
{
    return clamp(((p + 0.5f) * scale) - 0.5f, 0.0f, size - 1.0f);
}

// The texels at (x0, y0), (x1, y0), (x0, y1) and (x1, y1) mixed by the position's fractions.
inline real3 backdrop_bilinear(real3 c00, real3 c10, real3 c01, real3 c11, real fx, real fy)
{
    return lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fy);
}

// The pair of levels a sample at level `lod` mixes: x the lower, y the upper one's share. The lod
// clamps to [0, top], the highest level built; the upper level is x + 1 but never past top.
inline real2 backdrop_level_mix(real lod, real top)
{
    const real l = clamp(lod, 0.0f, top);
    const real lower = floor(l);
    const real2 mix = real2(lower, l - lower);
    return mix;
}

// The level a blur of transmission roughness `roughness` (apply_ior_to_roughness of the perceptual
// roughness) reads: the Sample Renderer's footprint, 2^(10 roughness) texels of a 1024-wide image,
// as the same share of the backdrop, whose width over 1024 is `width_scale`, less
// BACKDROP_TENT_LOD, clamped to [0, top]. 0 for smooth glass at every width.
inline real backdrop_lod(real roughness, real width_scale, real top)
{
    const real footprint = 1.0f + (width_scale * (exp2(10.0f * roughness) - 1.0f));
    return clamp(log2(footprint) - BACKDROP_TENT_LOD, 0.0f, top);
}

// Dispersion spreads what lies behind a pixel over a spectrum: position -1 is the offset that red light takes, 0
// green's and 1 blue's. Each color reaches from the one before to the one after, so the spectrum goes from -2 to 2.
// Its samples are summed rather than one read per color, which would split a thin line into three.

// How many samples a distance of `span` pixels from red's offset to blue's takes: multiples of 4, at which the
// weights of every color add up to a quarter of the count.
inline real spectrum_count(real span)
{
    return clamp(floor(span * -0.25f) * -4.0f, 8.0f, 24.0f);
}

// The backdrop level whose texels are half as far apart as those samples, from a pixel on.
inline real spectrum_lod(real span, real count)
{
    return log2(max(span / count, 1.0f));
}

// How much of the spread to show: spans up to a quarter of a pixel read the backdrop once, and those from half a
// pixel on take the samples alone.
inline real spectrum_share(real span)
{
    return saturate((span - 0.25f) * 4.0f);
}

inline real spectrum_position(real i, real count)
{
    return ((i + 0.5f) * (4.0f / count)) - 2.0f;
}

// How much red, green and blue light there is at a position.
inline real3 spectrum_color(real position)
{
    const real3 color = real3(
        saturate(1.0f - abs(position + 1.0f)), saturate(1.0f - abs(position)), saturate(1.0f - abs(position - 1.0f)));
    return color;
}

// The offset at a position along one axis, from green's: through `red` at -1, 0 and `blue` at 1.
inline real spectrum_offset(real red, real blue, real position)
{
    return position * (((blue - red) * 0.5f) + (position * ((red + blue) * 0.5f)));
}

// The view depth along the view axis of device depth `depth` under a projection whose terms
// (a, b, c, e) give it as (a depth + b) / (c depth + e).
inline real backdrop_view_depth(real depth, real4 terms)
{
    return ((terms.x * depth) + terms.y) / ((terms.z * depth) + terms.w);
}

// The weight of an offset backdrop sample whose nearest content has device depth `depth_b`, seen
// through a node of device depth `depth_j`: 1 for content behind the node, falling to 0 over
// `eps_scale` times the node's view depth plus `eps_offset` in front of it, so what lies in front of
// the glass does not show through it. The rest of the weight goes to the unshifted sample. Device
// depth 0 is far content and gets 1 before any division, since the infinite projection's view
// depth there divides by 0.
inline real depth_guard(real depth_j, real depth_b, real4 terms, real eps_scale, real eps_offset)
{
    const mask far = depth_b == 0.0f;
    const real z_j = backdrop_view_depth(depth_j, terms);
    const real z_b = backdrop_view_depth(select(far, depth_j, depth_b), terms);
    const real eps = (eps_scale * z_j) + eps_offset;
    return select(far, 1.0f, saturate(1.0f + ((z_b - z_j) / eps)));
}
