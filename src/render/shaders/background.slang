// The background of PLAN 5.9 composited with the visibility buffer's coverage, one thread per
// render pixel, written as packed RGBA8 (R in the low byte) into an R32 storage image the backend
// copies to the readback buffer.
// Packing here rather than storing to an RGBA8 image keeps the rounding the shared
// encode_unorm8 one, which the CPU backend uses too; the hardware's float to unorm conversion
// may round either way.
//
// Two entry points, one per environment source: the bindless table's slots are declared as 2D
// textures in one and as cubes in the other, since one declaration cannot be both.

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

// Matches render::BackgroundMode, frame::ToneMapper and render::EnvironmentSource.
static const uint MODE_COLOR = 0;
static const uint MODE_GRADIENT = 1;
static const uint MODE_ENVIRONMENT = 2;
static const uint TONE_KHRONOS_NEUTRAL = 0;
static const uint TONE_AGX = 1;
static const uint TONE_ACES = 2;
static const uint SOURCE_NONE = 0;
// gpu::NO_GEOMETRY
static const uint NO_GEOMETRY = 0xFFFFFFFF;
// The display color of covered pixels, linear.
// TODO(3.2a-2): covered pixels show their shaded radiance instead.
static const float3 STAND_IN = float3(0.5, 0.5, 0.5);

// The layout of BackgroundPush in src/render/gpu/gpu_backend.cpp.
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
    uint source;
    uint texture; // bindless slot of the environment
    uint sampler;
    float scale;
};

[[vk::push_constant]] ConstantBuffer<Push> push;
// gpu::FIRST_STORAGE_IMAGE_BINDING
[[vk::binding(32, 0)]] [format("r32ui")] RWTexture2D<uint> pixels;
// gpu::ID_BINDING: the visibility buffer's ids.
[[vk::binding(33, 0)]] [format("rg32ui")] RWTexture2D<uint2> ids;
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

uint pack(float3 display, uint alpha)
{
    const uint r = uint(encode_unorm8(display.x));
    const uint g = uint(encode_unorm8(display.y));
    const uint b = uint(encode_unorm8(display.z));
    return r | (g << 8) | (b << 16) | (alpha << 24);
}

// The pixel's packed value for every mode but the environment, which needs `radiance`.
uint shade(uint2 pixel, float3 radiance)
{
    if (push.mode == MODE_COLOR)
    {
        return pack(display_color(float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), background_color(push.top.xyz)), 255);
    }
    if (push.mode == MODE_GRADIENT)
    {
        const float3 color = background_gradient(push.top.xyz, push.bottom.xyz, float(pixel.y), float(push.height));
        return pack(display_color(float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), color), 255);
    }
    if (push.mode == MODE_ENVIRONMENT)
    {
        const float3 none = float3(0.0, 0.0, 0.0);
        return pack(display_color(tonemap(radiance * push.scale), none, none), 255);
    }
    return 0; // transparent
}

float3 ray(uint2 pixel)
{
    const float2 center = float2(pixel) + 0.5;
    return push.ray_origin.xyz + (push.ray_x.xyz * center.x) + (push.ray_y.xyz * center.y);
}

bool outside(uint2 pixel)
{
    return pixel.x >= push.width || pixel.y >= push.height;
}

// Writes the stand-in color where geometry covers the pixel.
bool covered(uint2 pixel)
{
    if (ids[pixel].x == NO_GEOMETRY)
    {
        return false;
    }
    pixels[pixel] = pack(display_color(STAND_IN, float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0)), 255);
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void background_equirect(uint3 id: SV_DispatchThreadID, [[vk::binding(0, 1)]] uniform Texture2D<float4> textures[])
{
    if (outside(id.xy) || covered(id.xy))
    {
        return;
    }
    float3 radiance = float3(0.0, 0.0, 0.0);
    if (push.mode == MODE_ENVIRONMENT && push.source != SOURCE_NONE)
    {
        // prep::equirect_uv: +Y on the top row, +X at the horizontal center.
        const float3 d = normalize(ray(id.xy));
        const float pi = 3.14159265358979;
        const float2 uv = float2(0.5 + (atan2(d.z, d.x) * (0.5 / pi)), acos(clamp(d.y, -1.0, 1.0)) / pi);
        radiance = textures[push.texture].SampleLevel(samplers[push.sampler], uv, 0.0).xyz;
    }
    pixels[id.xy] = shade(id.xy, radiance);
}

// Used only for the environment mode with a cube source.
[shader("compute")]
[numthreads(8, 8, 1)]
void background_cube(uint3 id: SV_DispatchThreadID, [[vk::binding(0, 1)]] uniform TextureCube<float4> textures[])
{
    if (outside(id.xy) || covered(id.xy))
    {
        return;
    }
    const float3 radiance = textures[push.texture].SampleLevel(samplers[push.sampler], ray(id.xy), 0.0).xyz;
    pixels[id.xy] = shade(id.xy, radiance);
}
