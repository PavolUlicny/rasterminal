// FXAA, one thread per output pixel, over the encoded colors post.slang stores in the plane: the
// decisions and weights of shared/fxaa.slang, then the dither and quantize post.slang does without
// FXAA, into the packed pixel image the backend copies to the readback buffer.
//
// The plane holds an encoded straight color per pixel as 11, 11 and 10 bits from the low end,
// scaled by 2047, 2047 and 1023; both backends store and read it with the same integers, so
// FXAA sees identical values. Every read is a Load: FXAA 3.11's filtered fetches fall on texel
// centers or halfway between texels, so each is the exact mean of one, two or four lumas, with
// texels outside the image clamped to the edge.

typealias real = float;
typealias real2 = float2;
typealias real3 = float3;
typealias real4 = float4;
typealias mask = bool;
typealias ivec = int;
typealias uvec = uint;
typealias sint = int;
typealias sreal = float;

#include "shared/srgb.slang"
#include "shared/background.slang"
#include "shared/fxaa.slang"

// gpu::NOISE_SLOT, and the noise texture's size.
static const uint NOISE_SLOT = 2;
static const uint NOISE_SIZE = 64;

// The layout of FxaaPush in src/render/gpu/post.cpp.
struct Push
{
    uint width; // of the output
    uint height;
    uint dither; // frame::Look::dither
    uint alpha;  // the alpha plane holds each pixel's alpha code; 255 without it
};

[[vk::push_constant]] ConstantBuffer<Push> push;
// gpu::PIXEL_BINDING, FXAA_PLANE_BINDING and FXAA_ALPHA_BINDING.
[[vk::binding(32, 0)]] [format("r32ui")] RWTexture2D<uint> pixels;
[[vk::binding(38, 0)]] [format("r32ui")] RWTexture2D<uint> plane;
[[vk::binding(39, 0)]] [format("r8ui")] RWTexture2D<uint> alpha_plane;
#include "bindless.slang"

float3 color_at(int2 p)
{
    const int2 q = clamp(p, int2(0, 0), int2(int(push.width) - 1, int(push.height) - 1));
    const uint v = plane[q];
    return float3(float(v & 0x7FF) / 2047.0, float((v >> 11) & 0x7FF) / 2047.0, float(v >> 22) / 1023.0);
}

float luma_at(int2 p)
{
    const float3 c = color_at(p);
    return fxaa_luma(c.x, c.y, c.z);
}

// The luma FXAA's filtered fetch reads at `h`, in half texels: an even coordinate is a texel
// center, an odd one halfway between the texels on either side.
float fetch(int2 h)
{
    const int2 low = h >> 1;
    const int2 high = (h + 1) >> 1;
    if (low.y == high.y)
    {
        if (low.x == high.x)
        {
            return luma_at(low);
        }
        return (luma_at(low) + luma_at(int2(high.x, low.y))) * 0.5;
    }
    if (low.x == high.x)
    {
        return (luma_at(low) + luma_at(int2(low.x, high.y))) * 0.5;
    }
    return ((luma_at(low) + luma_at(int2(high.x, low.y))) + (luma_at(int2(low.x, high.y)) + luma_at(high))) * 0.25;
}

// The FXAA result at pixel `p` whose color is `cm`.
float3 filtered(int2 p, float3 cm)
{
    const float m = fxaa_luma(cm.x, cm.y, cm.z);
    const float n = luma_at(p + int2(0, -1));
    const float s = luma_at(p + int2(0, 1));
    const float e = luma_at(p + int2(1, 0));
    const float w = luma_at(p + int2(-1, 0));
    const float range = fxaa_range(m, n, s, e, w);
    if (range == 0.0)
    {
        return cm;
    }
    const float nw = luma_at(p + int2(-1, -1));
    const float ne = luma_at(p + int2(1, -1));
    const float sw = luma_at(p + int2(-1, 1));
    const float se = luma_at(p + int2(1, 1));
    const bool horizontal = fxaa_orientation(m, n, s, e, w, nw, ne, sw, se) >= -FXAA_TIE;
    const float subpixel = fxaa_subpixel(m, n, s, e, w, nw, ne, sw, se, range);
    const float pn = horizontal ? n : w;
    const float ps = horizontal ? s : e;
    const float gradient_n = pn - m;
    const float gradient_s = ps - m;
    const bool pair_n = abs(gradient_n) >= abs(gradient_s) - FXAA_TIE;
    const float gradient = max(abs(gradient_n), abs(gradient_s));
    const float pair = pair_n ? pn : ps;
    const int side = pair_n ? -1 : 1;
    const float half_luma = (m + pair) * 0.5;
    const float threshold = (gradient * 0.25) - FXAA_TIE;
    const float center = m - half_luma;

    // Fetches sit half a texel across the edge toward the pair, at u texels along it.
    const int2 along = horizontal ? int2(1, 0) : int2(0, 1);
    const int2 base = (p * 2) + ((horizontal ? int2(0, 1) : int2(1, 0)) * side);
    float u_n = -FXAA_STEP_0;
    float u_p = FXAA_STEP_0;
    float end_n = fetch(base + (along * int(u_n * 2.0))) - half_luma;
    float end_p = fetch(base + (along * int(u_p * 2.0))) - half_luma;
    bool done_n = abs(end_n) >= threshold;
    bool done_p = abs(end_p) >= threshold;
    const float steps[4] = { FXAA_STEP_1, FXAA_STEP_2, FXAA_STEP_3, FXAA_STEP_4 };
    for (uint k = 0; k < 4; ++k)
    {
        if (!done_n)
        {
            u_n -= steps[k];
        }
        if (!done_p)
        {
            u_p += steps[k];
        }
        // FXAA 3.11 makes the last move without reading its luma.
        if ((done_n && done_p) || k == 3)
        {
            break;
        }
        if (!done_n)
        {
            end_n = fetch(base + (along * int(u_n * 2.0))) - half_luma;
            done_n = abs(end_n) >= threshold;
        }
        if (!done_p)
        {
            end_p = fetch(base + (along * int(u_p * 2.0))) - half_luma;
            done_p = abs(end_p) >= threshold;
        }
    }
    const float offset = fxaa_offset(-u_n, u_p, end_n, end_p, center, subpixel);
    const int2 across = horizontal ? int2(0, side) : int2(side, 0);
    const float3 neighbor = color_at(p + across);
    return cm + ((neighbor - cm) * offset);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void fxaa(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
    {
        return;
    }
    const int2 p = int2(id.xy);
    const float3 c = filtered(p, color_at(p));
    float3 codes;
    if (push.dither == 0)
    {
        codes = float3(unorm8_code(c.x), unorm8_code(c.y), unorm8_code(c.z));
    }
    else
    {
        // As post.slang reads the noise.
        const float4 texel = bindless_texture(NOISE_SLOT).Load(int3(int2(id.xy % NOISE_SIZE), 0));
        const float3 noise = floor((texel.xyz * 255.0) + 0.5);
        codes = float3(dither_code(c.x, noise.x), dither_code(c.y, noise.y), dither_code(c.z, noise.z));
    }
    const uint a = push.alpha != 0 ? alpha_plane[p] : 255;
    pixels[p] = uint(codes.x) | (uint(codes.y) << 8) | (uint(codes.z) << 16) | (a << 24);
}
