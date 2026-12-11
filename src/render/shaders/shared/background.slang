// Background and display encoding (PLAN 5.9). Needs srgb.slang before it.

// A solid background color: the option's sRGB value decoded to a linear display value.
inline real3 background_color(real3 srgb)
{
    const real3 decoded = real3(srgb_decode(srgb.x), srgb_decode(srgb.y), srgb_decode(srgb.z));
    return decoded;
}

// The vertical gradient at render row `row` of `rows`, sampled at the pixel center: the top and
// bottom sRGB colors mixed in sRGB, then decoded. The mix is written out rather than through
// lerp, whose Slang built-in rounds differently.
inline real3 background_gradient(real3 top, real3 bottom, real row, real rows)
{
    const real t = (row + 0.5f) / rows;
    return background_color(top + ((bottom - top) * t));
}

// D = clamp(tonemap(2^EV L) + T B, 0, 1), from the tone-mapped radiance `mapped`, the
// transmittance T and the display background B.
inline real3 display_color(real3 mapped, real3 transmittance, real3 background)
{
    return saturate(mapped + (transmittance * background));
}

// An encoded value's 8-bit code, held as an integral real in [0, 255].
inline real unorm8_code(real encoded)
{
    return floor((saturate(encoded) * 255.0f) + 0.5f);
}

// An encoded value's 8-bit code dithered by a blue-noise texel's 8-bit value `noise` (PLAN 5.9):
// round(255 encoded + n - 0.5) with n = (noise + 0.5) / 256, written as one floor. n stays inside
// (0, 1), so the code moves at most one step and black and white stay exact; over the 256 texel
// values the mean code is 255 encoded within 1/512.
inline real dither_code(real encoded, real noise)
{
    const real n = (noise + 0.5f) * 0.00390625f;
    return min(floor((saturate(encoded) * 255.0f) + n), 255.0f);
}

// A linear display value to its 8-bit sRGB code.
inline real encode_unorm8(real display)
{
    return unorm8_code(srgb_encode(saturate(display)));
}

// A linear display value to its 8-bit sRGB code, dithered as dither_code.
inline real encode_unorm8_dithered(real display, real noise)
{
    return dither_code(srgb_encode(saturate(display)), noise);
}
