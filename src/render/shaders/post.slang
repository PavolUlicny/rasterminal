// The post pass of PLAN 5.9, one thread per output pixel: tone map the exposed radiance of each
// render pixel of its SUPERSAMPLE by SUPERSAMPLE block, composite it over the background, average
// the block, and sRGB encode the mean. Without FXAA the pass quantizes to packed RGBA8 (R in the
// low byte) in an R32 storage image the backend copies to the readback buffer; with it, the pass
// stores the encoded color in fxaa.slang's plane instead. Packing here rather than storing to an
// RGBA8 image keeps the rounding the shared one, which the CPU backend uses too; the hardware's
// float to unorm conversion may round either way. With dithering on, each color channel takes the
// blue-noise texel under the output pixel, from the texture repeated across the image. Frames with
// blend draws run post_transparent, which first composites each render pixel's fragment list over
// the opaque result (PLAN 5.9); frames without keep the plain entry point.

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
#include "shared/tonemap.slang"
#include "shared/background.slang"
#include "transparent_lists.slang"

// Match render::BackgroundMode, frame::ToneMapper and render::EnvironmentSource.
static const uint MODE_COLOR = 0;
static const uint MODE_GRADIENT = 1;
static const uint MODE_ENVIRONMENT = 2;
static const uint MODE_TRANSPARENT = 3;
static const uint TONE_KHRONOS_NEUTRAL = 0;
static const uint TONE_AGX = 1;
static const uint TONE_ACES = 2;
static const uint SOURCE_EQUIRECT = 1;
static const uint SOURCE_CUBE = 2;
// gpu::NOISE_SLOT, and the noise texture's size.
static const uint NOISE_SLOT = 2;
static const uint NOISE_SIZE = 64;
static const float HALF_MAX = 65504.0;
// The variant (gpu::Post): the supersample factor, and whether FXAA follows.
[vk::constant_id(0)] const uint SUPERSAMPLE = 1;
[vk::constant_id(1)] const bool FXAA = false;

// The layout of PostPush in src/render/gpu/post.cpp.
struct Push
{
    float4 top; // sRGB
    float4 bottom;
    float4 ray_origin; // render::Background's ray through render pixel center (px, py)
    float4 ray_x;
    float4 ray_y;
    uint width; // of the render, SUPERSAMPLE times the output's
    uint height;
    uint mode;
    uint tone_mapper;
    uint source;  // of the environment sampled for empty pixels; none when nothing is
    uint texture; // bindless slot of the environment's background, or of its specular cube
    uint sampler;
    float scale;    // render::Background::scale, for the environment's own samples
    float exposure; // 2^EV, for the radiance target
    uint dither;    // frame::Look::dither
    // post_transparent's output rows: [first_row, first_row + rows).
    uint first_row;
    uint rows;
};

[[vk::push_constant]] ConstantBuffer<Push> push;
// gpu::PIXEL_BINDING, RADIANCE_BINDING, FXAA_PLANE_BINDING and FXAA_ALPHA_BINDING.
[[vk::binding(32, 0)]] [format("r32ui")] RWTexture2D<uint> pixels;
[[vk::binding(34, 0)]] [format("rgba16f")] RWTexture2D<float4> radiance;
[[vk::binding(38, 0)]] [format("r32ui")] RWTexture2D<uint> plane;
[[vk::binding(39, 0)]] [format("r8ui")] RWTexture2D<uint> alpha_plane;
// Flat and cube textures share the bindless table (see shade.slang).
[[vk::binding(0, 1)]] Texture2D<float4> textures[];
[[vk::binding(0, 1)]] TextureCube<float4> cubes[];
[[vk::binding(1, 1)]] SamplerState samplers[];

float3 tonemap(float3 c)
{
    switch (push.tone_mapper)
    {
    case TONE_KHRONOS_NEUTRAL:
        return tonemap_khronos_neutral(c);
    case TONE_AGX:
        return tonemap_agx(c);
    case TONE_ACES:
        return tonemap_aces(c);
    default:
        return tonemap_none(c);
    }
}

// The 8-bit codes of encoded color `e` at output pixel `out`, packed with alpha code `a`.
uint pack(uint2 out, float3 e, uint a)
{
    float3 codes;
    if (push.dither == 0)
    {
        codes = float3(unorm8_code(e.x), unorm8_code(e.y), unorm8_code(e.z));
    }
    else
    {
        // The texture is RGBA8 unorm: scaling back by 255 and rounding gives the texel's bytes.
        const float4 texel = textures[NOISE_SLOT].Load(int3(int2(out % NOISE_SIZE), 0));
        const float3 noise = floor((texel.xyz * 255.0) + 0.5);
        codes = float3(dither_code(e.x, noise.x), dither_code(e.y, noise.y), dither_code(e.z, noise.z));
    }
    return uint(codes.x) | (uint(codes.y) << 8) | (uint(codes.z) << 16) | (a << 24);
}

// The environment's radiance along the render pixel's ray, as the background shows it.
float3 environment(uint2 pixel)
{
    const float2 center = float2(pixel) + 0.5;
    const float3 ray = push.ray_origin.xyz + (push.ray_x.xyz * center.x) + (push.ray_y.xyz * center.y);
    if (push.source == SOURCE_CUBE)
    {
        return cubes[push.texture].SampleLevel(samplers[push.sampler], ray, 0.0).xyz;
    }
    if (push.source == SOURCE_EQUIRECT)
    {
        // prep::equirect_uv: +Y on the top row, +X at the horizontal center.
        const float3 d = normalize(ray);
        const float pi = 3.14159265358979;
        const float2 uv = float2(0.5 + (atan2(d.z, d.x) * (0.5 / pi)), acos(clamp(d.y, -1.0, 1.0)) / pi);
        return textures[push.texture].SampleLevel(samplers[push.sampler], uv, 0.0).xyz;
    }
    return float3(0.0, 0.0, 0.0);
}

// Tone maps a render pixel's exposed radiance and composites it over the background through
// transmittance t, whose mean sets coverage over a transparent background. Returns the display
// color D, or over a transparent background the premultiplied color P and the coverage in w.
float4 composite(uint2 pixel, float3 exposed, float3 t, float mean_t)
{
    if (push.mode == MODE_TRANSPARENT)
    {
        const float3 premultiplied = tonemap(exposed);
        const float alpha = max(1.0 - mean_t, max(premultiplied.x, max(premultiplied.y, premultiplied.z)));
        return float4(premultiplied, alpha);
    }
    float3 background = float3(0.0, 0.0, 0.0);
    if (push.mode == MODE_COLOR)
    {
        background = background_color(push.top.xyz);
    }
    else if (push.mode == MODE_GRADIENT)
    {
        background = background_gradient(push.top.xyz, push.bottom.xyz, float(pixel.y), float(push.height));
    }
    else if (any(t > 0.0))
    {
        // The environment is the background: it joins the radiance through T, and the pixel is
        // opaque. Empty pixels show it whole (L = 0, T = 1).
        exposed += environment(pixel) * push.scale * t;
        t = float3(0.0, 0.0, 0.0);
    }
    return float4(display_color(tonemap(exposed), t, background), 1.0);
}

// The block's mean from the sum of its composites, encoded, then quantized or stored for FXAA.
// The output stores straight alpha, and a pixel with alpha below 1/255 stores color 0.
void finish(uint2 out, float4 sum)
{
    const float weight = 1.0 / float(SUPERSAMPLE * SUPERSAMPLE);
    float3 display = sum.xyz * weight;
    float alpha = 1.0;
    if (push.mode == MODE_TRANSPARENT)
    {
        alpha = sum.w * weight;
        display = alpha < (1.0 / 255.0) ? float3(0.0, 0.0, 0.0) : sum.xyz / sum.w;
    }
    const float3 e = float3(srgb_encode(saturate(display.x)), srgb_encode(saturate(display.y)),
                            srgb_encode(saturate(display.z)));
    const uint a = uint(floor((saturate(alpha) * 255.0) + 0.5));
    if (FXAA)
    {
        // fxaa.slang's layout: 11, 11 and 10 bits from the low end.
        const float3 c = saturate(e);
        plane[out] = uint(floor((c.x * 2047.0) + 0.5)) | (uint(floor((c.y * 2047.0) + 0.5)) << 11) |
                     (uint(floor((c.z * 1023.0) + 0.5)) << 22);
        if (push.mode == MODE_TRANSPARENT)
        {
            alpha_plane[out] = a;
        }
        return;
    }
    pixels[out] = pack(out, e, a);
}

// Render pixel k of output pixel `out`'s block. Blocks sum in a fixed order, which the CPU backend
// keeps too: rows top to bottom, each left to right.
uint2 sample_of(uint2 out, uint k)
{
    return (out * SUPERSAMPLE) + uint2(k % SUPERSAMPLE, k / SUPERSAMPLE);
}

// A render pixel's composite without blend draws, where T is gray and held in the radiance
// target's alpha alone.
float4 opaque_sample(uint2 pixel)
{
    const float4 lt = radiance[pixel];
    return composite(pixel, lt.xyz * push.exposure, lt.www, lt.w);
}

// A render pixel's composite with blend draws: its fragment list composites over the opaque L and
// T first, with per-channel transmittance, and is emptied for the next append.
float4 transparent_sample(uint2 pixel)
{
    const float4 lt = radiance[pixel];
    float3 l = lt.xyz;
    float3 t = lt.www;
    const uint at = (pixel.y * states[0].stride) + pixel.x;
    const uint head = heads[at];
    if (head != LIST_END)
    {
        float3 lf;
        float3 tf;
        composite_list(head, lf, tf);
        // TODO(5.2a): multiply the opaque pass's overlay coverage by mean(tf).
        // Additive layers can sum past the half range the stored radiance keeps to.
        l = min(lf + (tf * l), HALF_MAX);
        t = tf * t;
        heads[at] = LIST_END;
    }
    return composite(pixel, l * push.exposure, t, (t.x + t.y + t.z) / 3.0);
}

// The first sample starts the sum, so at SUPERSAMPLE 1 the loop runs no times and the pass is the
// single-sample one. A sum from zero over a one-trip loop made post_transparent 15% slower on RADV,
// which kept the loop around the list sort.
[shader("compute")]
[numthreads(8, 8, 1)]
void post(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= push.width / SUPERSAMPLE || id.y >= push.height / SUPERSAMPLE)
    {
        return;
    }
    float4 sum = opaque_sample(sample_of(id.xy, 0));
    for (uint k = 1; k < SUPERSAMPLE * SUPERSAMPLE; ++k)
    {
        sum += opaque_sample(sample_of(id.xy, k));
    }
    finish(id.xy, sum);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void post_transparent(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= push.width / SUPERSAMPLE || id.y >= push.rows)
    {
        return;
    }
    const uint2 out = uint2(id.x, push.first_row + id.y);
    float4 sum = transparent_sample(sample_of(out, 0));
    for (uint k = 1; k < SUPERSAMPLE * SUPERSAMPLE; ++k)
    {
        sum += transparent_sample(sample_of(out, k));
    }
    finish(out, sum);
}
