// The post pass of PLAN 5.9, one thread per render pixel: tone map the exposed radiance, composite
// it over the background, and encode it as packed RGBA8 (R in the low byte) into an R32 storage
// image the backend copies to the readback buffer. Packing here rather than storing to an RGBA8
// image keeps the rounding the shared encode_unorm8 one, which the CPU backend uses too; the
// hardware's float to unorm conversion may round either way. With dithering on, each color
// channel takes the blue-noise texel under the pixel, from the texture repeated across the image.
// Frames with blend draws run post_transparent, which first composites each pixel's fragment list
// over the opaque result (PLAN 5.9); frames without keep the plain entry point.
// TODO(4.7a): the supersample downsample and FXAA follow the composite.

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

// The layout of PostPush in src/render/gpu/post.cpp.
struct Push
{
    float4 top; // sRGB
    float4 bottom;
    float4 ray_origin; // render::Background's ray through pixel center (px, py)
    float4 ray_x;
    float4 ray_y;
    uint width;
    uint height;
    uint mode;
    uint tone_mapper;
    uint source;  // of the environment sampled for empty pixels; none when nothing is
    uint texture; // bindless slot of the environment's background, or of its specular cube
    uint sampler;
    float scale;    // render::Background::scale, for the environment's own samples
    float exposure; // 2^EV, for the radiance target
    uint dither;    // frame::Look::dither
    // post_transparent's rows of the frame: [first_row, first_row + rows).
    uint first_row;
    uint rows;
};

[[vk::push_constant]] ConstantBuffer<Push> push;
// gpu::PIXEL_BINDING and gpu::RADIANCE_BINDING.
[[vk::binding(32, 0)]] [format("r32ui")] RWTexture2D<uint> pixels;
[[vk::binding(34, 0)]] [format("rgba16f")] RWTexture2D<float4> radiance;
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

uint pack(uint2 pixel, float3 display, float alpha)
{
    float3 codes;
    if (push.dither == 0)
    {
        codes = float3(encode_unorm8(display.x), encode_unorm8(display.y), encode_unorm8(display.z));
    }
    else
    {
        // The texture is RGBA8 unorm: scaling back by 255 and rounding gives the texel's bytes.
        const float4 texel = textures[NOISE_SLOT].Load(int3(int2(pixel % NOISE_SIZE), 0));
        const float3 noise = floor((texel.xyz * 255.0) + 0.5);
        codes = float3(encode_unorm8_dithered(display.x, noise.x), encode_unorm8_dithered(display.y, noise.y),
                       encode_unorm8_dithered(display.z, noise.z));
    }
    const uint a = uint(floor((saturate(alpha) * 255.0) + 0.5));
    return uint(codes.x) | (uint(codes.y) << 8) | (uint(codes.z) << 16) | (a << 24);
}

// The environment's radiance along the pixel's ray, as the background shows it.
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

// Tone maps the exposed radiance and composites it over the background through transmittance t,
// whose mean sets coverage over a transparent background.
void finish(uint2 pixel, float3 exposed, float3 t, float mean_t)
{
    if (push.mode == MODE_TRANSPARENT)
    {
        // Premultiplied display color and coverage; the output stores straight alpha.
        const float3 premultiplied = tonemap(exposed);
        const float alpha = max(1.0 - mean_t, max(premultiplied.x, max(premultiplied.y, premultiplied.z)));
        const float3 straight = alpha < (1.0 / 255.0) ? float3(0.0, 0.0, 0.0) : premultiplied / alpha;
        pixels[pixel] = pack(pixel, straight, alpha);
        return;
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
    pixels[pixel] = pack(pixel, display_color(tonemap(exposed), t, background), 1.0);
}

// Rounded to a half, as the HDR targets hold radiance and transmittance (PLAN 5.13). The packing
// functions need no 16-bit arithmetic feature.
float3 to_half(float3 v)
{
    const float2 xy = unpackHalf2x16ToFloat(packHalf2x16(v.xy));
    return float3(xy, unpackHalf2x16ToFloat(packHalf2x16(v.zz)).x);
}

// Without blend draws T is gray and held in the radiance target's alpha alone.
[shader("compute")]
[numthreads(8, 8, 1)]
void post(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
    {
        return;
    }
    const float4 lt = radiance[id.xy];
    finish(id.xy, lt.xyz * push.exposure, lt.www, lt.w);
}

// With blend draws, each pixel's fragment list composites over the opaque L and T first, with
// per-channel transmittance, and is emptied for the next append.
[shader("compute")]
[numthreads(8, 8, 1)]
void post_transparent(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.rows)
    {
        return;
    }
    const uint2 pixel = uint2(id.x, push.first_row + id.y);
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
        l = to_half(min(lf + (tf * l), HALF_MAX));
        t = to_half(tf * t);
        heads[at] = LIST_END;
    }
    finish(pixel, l * push.exposure, t, (t.x + t.y + t.z) / 3.0);
}
