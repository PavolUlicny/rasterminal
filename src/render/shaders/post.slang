// The post pass, one thread per output pixel: tone map the exposed radiance of each render pixel of
// its SUPERSAMPLE by SUPERSAMPLE block, composite it over the background, average the block, and
// sRGB encode the mean. Without FXAA the pass quantizes to packed RGBA8 (R in the low byte) in an
// R32 storage image the backend copies to the readback buffer; with it, the pass stores the encoded
// color in fxaa.slang's plane instead. Packing here rather than storing to an RGBA8 image keeps the
// rounding the shared one, which the CPU backend uses too; the hardware's float to unorm conversion
// may round either way. With dithering on, each color channel takes the blue-noise texel under the
// output pixel, from the texture repeated across the image. Frames with blend draws run
// post_transparent, which first composites each render pixel's fragment list over the opaque
// result; frames without keep the plain entry point. Frames with an overlay composite it over each
// render pixel's result before the average; exposure and tone mapping never touch it. Shading
// carries the overlay in the radiance target (shade.slang's shade()). Wireframe frames composite
// their lines' coverage in the line color last, and when they shade nothing, every render pixel is
// empty and the radiance target is not read.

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
#include "shared/brdf.slang"
#include "shared/styles.slang"
#include "shared/backdrop.slang"
#include "shared/angles.slang"
#include "shared/equirect.slang"
#include "transparent_lists.slang"

// Match render::BackgroundMode and frame::ToneMapper.
static const uint MODE_COLOR = 0;
static const uint MODE_GRADIENT = 1;
static const uint MODE_ENVIRONMENT = 2;
static const uint MODE_TRANSPARENT = 3;
static const uint TONE_KHRONOS_NEUTRAL = 0;
static const uint TONE_AGX = 1;
static const uint TONE_ACES = 2;
// gpu::NOISE_SLOT, and the noise texture's size.
static const uint NOISE_SLOT = 2;
static const uint NOISE_SIZE = 64;
static const float HALF_MAX = 65504.0;
// The variant (gpu::Post): the supersample factor, whether FXAA follows, and the frame's
// gpu::Overlay.
#ifdef FIXED_SUPERSAMPLE
// MSL cannot size post_transparent's shared memory by a function constant, so Metal builds it once
// per factor. slangc rejects a loop it can see runs no times, so at a factor of 1 the sums over the
// samples after the first are left out.
static const uint SUPERSAMPLE = FIXED_SUPERSAMPLE;
#define LATER_SAMPLES (FIXED_SUPERSAMPLE > 1)
#else
[vk::constant_id(0)] const uint SUPERSAMPLE = 1;
#define LATER_SAMPLES 1
#endif
[vk::constant_id(1)] const bool FXAA = false;
[vk::constant_id(2)] const uint OVERLAY = 0;
// The frame's Wireframe lines (gpu::WireLines), and whether its shading pass ran.
[vk::constant_id(3)] const bool WIRE = false;
[vk::constant_id(4)] const bool SHADED = true;
// Whether the scene has transmission nodes (gpu::Post's transmission), and whether the frame built
// the backdrop that refracting nodes show.
[vk::constant_id(5)] const bool TRANSMISSION = false;
[vk::constant_id(6)] const bool REFRACT = false;
// Whether some of those nodes disperse.
[vk::constant_id(7)] const bool DISPERSE = false;
static const uint OVERLAY_PACKED = 1;
static const uint OVERLAY_VIEW = 2;

// The layout of PostPush in src/render/gpu/post.cpp. It fills the 128 bytes every device offers,
// so the edge color, or the Wireframe line color, a linear display value, takes the w of top,
// bottom and ray_origin.
struct Push
{
    float4 top; // sRGB
    float4 bottom;
    float4 ray_origin; // render::Background's ray through render pixel center (px, py)
    float4 ray_x; // w: render::Background::equirect_level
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
// gpu::WIRE_BINDING: the Wireframe lines' coverage.
[[vk::binding(41, 0)]] [format("r16f")] RWTexture2D<float> wire;
// gpu::BACKDROP_BINDING, in refracting frames.
[[vk::binding(29, 0)]] ByteAddressBuffer backdrop;
#include "bindless.slang"
#include "environment_sample.slang"
#include "backdrop_frame.slang"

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
        const float4 texel = bindless_texture(NOISE_SLOT).Load(int3(int2(out % NOISE_SIZE), 0));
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
    return environment_along(ray, push.source, push.texture, push.sampler, push.ray_x.w);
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
// The output stores straight alpha, and a pixel with alpha below 1/255 stores 0 in every channel.
void finish(uint2 out, float4 sum)
{
    const float weight = 1.0 / float(SUPERSAMPLE * SUPERSAMPLE);
    float3 display = sum.xyz * weight;
    float alpha = 1.0;
    if (push.mode == MODE_TRANSPARENT)
    {
        alpha = sum.w * weight;
        const bool visible = alpha >= (1.0 / 255.0);
        display = visible ? sum.xyz / sum.w : float3(0.0, 0.0, 0.0);
        alpha = visible ? alpha : 0.0;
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

// The radiance target's alpha as T: in packed overlay frames a negative alpha is a covered pixel's
// overlay code, and T is 0 there.
float transmittance(float alpha)
{
    return OVERLAY == OVERLAY_PACKED ? max(alpha, 0.0) : alpha;
}

// The packed overlay's premultiplied (c, a) from radiance alpha `alpha`, scaled by `dim`, over a
// composite: D (1 - a) + c, or over a transparent background P (1 - a) + c with coverage
// alpha (1 - a) + a. A composite over an opaque background keeps coverage 1. A covered pixel's
// alpha is -(1 + q + 1024 b), with edge coverage q / 1023 and b set on a highlighted back face, and
// the tint composites under the edges. Alpha 0 to -1 decodes to no coverage.
float4 with_overlay(float4 composited, float alpha, float dim)
{
    const float n = max(-alpha - 1.0, 0.0);
    const float b = n >= 1024.0 ? 1.0 : 0.0;
    const float e = (n - (1024.0 * b)) * (1.0 / 1023.0);
    const float3 tint = float3(BACK_FACE_TINT_R, BACK_FACE_TINT_G, BACK_FACE_TINT_B);
    const float back = BACK_FACE_COVERAGE * b;
    const float3 edge = float3(push.top.w, push.bottom.w, push.ray_origin.w);
    const float4 under = float4(tint * back, back);
    const float4 o = (float4(edge * e, e) + (under * (1.0 - e))) * dim;
    return (composited * (1.0 - o.w)) + o;
}

// The Wireframe lines' coverage a in the line color over a composite, as with_overlay composites:
// D (1 - a) + c, or P (1 - a) + c with coverage alpha (1 - a) + a.
float4 with_wire(float4 composited, uint2 pixel)
{
    if (!WIRE)
    {
        return composited;
    }
    const float a = wire[pixel];
    const float3 line = float3(push.top.w, push.bottom.w, push.ray_origin.w);
    return (composited * (1.0 - a)) + float4(line * a, a);
}

// A render pixel's composite without blend draws, where T is gray and held in the radiance
// target's alpha alone. Under an inspection view a covered pixel (T = 0) holds its display color.
float4 opaque_composite(uint2 pixel)
{
    if (!SHADED)
    {
        return composite(pixel, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), 1.0);
    }
    const float4 lt = radiance[pixel];
    if (OVERLAY == OVERLAY_VIEW && lt.w == 0.0)
    {
        return float4(lt.xyz, 1.0);
    }
    const float t = transmittance(lt.w);
    const float4 d = composite(pixel, lt.xyz * push.exposure, float3(t, t, t), t);
    return OVERLAY == OVERLAY_PACKED ? with_overlay(d, lt.w, 1.0) : d;
}

float4 opaque_sample(uint2 pixel)
{
    return with_wire(opaque_composite(pixel), pixel);
}

// What a pixel's list leaves over the opaque result: the radiance and transmittance the background
// joins through, and the mean transmittance of the glass in front, which dims the overlay.
struct Covered
{
    float3 l;
    float3 t;
    float dim;
};

// What a node of device depth `depth` shows of the backdrop at render position `q`, blurred to level `lod`:
// the pixel's own, `here`, where the content at `q` lies in front of the node.
BackdropTexel seen_through(BackdropFrame f, BackdropLevel base, BackdropTexel here, float depth, float2 q, float lod)
{
    const BackdropTexel there = backdrop_sample(q, lod, f.built_top);
    const uint2 nearest = uint2(clamp(floor(q + 0.5), float2(0.0, 0.0), float2(base.width - 1, base.height - 1)));
    const float g = depth_guard(depth, backdrop_depth(f, nearest), f.terms, f.eps_scale, f.eps_offset);
    BackdropTexel out;
    out.radiance = lerp(here.radiance, there.radiance, g);
    out.transmittance = lerp(here.transmittance, there.transmittance, g);
    return out;
}

// The refracting node `j` over the backdrop, behind the fragments in front of it (`front`): j's
// own light, then the backdrop at the pixel through what j does not cover and, through what it
// covers, the backdrop at j's offset blurred by its roughness, spread over a spectrum where j
// disperses.
Covered refracted(uint2 pixel, ListComposite front)
{
    const uint j = front.refracting;
    const Node node = nodes[j];
    const uint2 extras = node_extras[j];
    const TransmissionLayer layer = transmission_layer(node, extras);
    const BackdropFrame f = backdrop_frame();
    const BackdropLevel base = backdrop_level(0);
    const float roughness = float((extras.x >> 16) & 0xFF) * (1.0 / 255.0);
    const float lod = backdrop_lod(roughness, f.width_scale, float(f.chain_top));
    const float2 q = float2(pixel) + unpackHalf2x16ToFloat(extras.y);
    const BackdropTexel here = backdrop_texel(base, pixel.x, pixel.y);
    const float depth = asfloat(node.depth);
    BackdropTexel seen = seen_through(f, base, here, depth, q, lod);
    if (DISPERSE)
    {
        const uint2 ends = node_extras[states[0].capacity + j];
        const float2 red = unpackHalf2x16ToFloat(ends.x);
        const float2 blue = unpackHalf2x16ToFloat(ends.y);
        const float span = length(blue - red);
        const float share = spectrum_share(span);
        if (share > 0.0)
        {
            const float count = spectrum_count(span);
            const float level = max(lod, spectrum_lod(span, count));
            seen.radiance *= 1.0 - share;
            seen.transmittance *= 1.0 - share;
            for (float i = 0.0; i < count; i += 1.0)
            {
                const float at = spectrum_position(i, count);
                const float2 offset = float2(spectrum_offset(red.x, blue.x, at), spectrum_offset(red.y, blue.y, at));
                const BackdropTexel part = seen_through(f, base, here, depth, q + offset, level);
                const float3 weight = spectrum_color(at) * (share * (4.0 / count));
                seen.radiance += weight * part.radiance;
                seen.transmittance += weight * part.transmittance;
            }
        }
    }
    const float a = layer.a;
    Covered out;
    out.l = front.lf + (front.tf * ((a * layer.s) + ((1.0 - a) * here.radiance) + (a * layer.w * seen.radiance)));
    out.t = front.tf * (((1.0 - a) * here.transmittance) + (a * layer.w * seen.transmittance));
    const float3 through = front.tf * ((1.0 - a) + (a * layer.w));
    out.dim = (through.x + through.y + through.z) / 3.0;
    return out;
}

// A render pixel's composite with blend draws: its fragment list composites over the opaque L and
// T first, with per-channel transmittance, and is emptied for the next append. In a refracting
// frame the list stops at its first refracting node, behind which the backdrop stands.
float4 transparent_sample(uint2 pixel)
{
    const float4 lt = radiance[pixel];
    const float opaque_t = transmittance(lt.w);
    Covered covered;
    covered.l = lt.xyz;
    covered.t = float3(opaque_t, opaque_t, opaque_t);
    // Glass in front dims the overlay by its mean transmittance.
    covered.dim = 1.0;
    const uint at = (pixel.y * states[0].stride) + pixel.x;
    const uint head = heads[at];
    if (head != LIST_END)
    {
        const ListComposite front =
            composite_list(head, TRANSMISSION, REFRACT ? WALK_FRONT : WALK_ALL, REFRACT ? backdrop_frame().r_min : 0);
        if (REFRACT && front.refracting != LIST_END)
        {
            covered = refracted(pixel, front);
        }
        else
        {
            covered.l = front.lf + (front.tf * covered.l);
            covered.t = front.tf * covered.t;
            covered.dim = (front.tf.x + front.tf.y + front.tf.z) / 3.0;
        }
        // Additive layers can sum past the half range the stored radiance keeps to.
        covered.l = min(covered.l, HALF_MAX);
        heads[at] = LIST_END;
    }
    // Views draw no blend fragments, so nothing dims or covers a view's color.
    if (OVERLAY == OVERLAY_VIEW && lt.w == 0.0)
    {
        return float4(lt.xyz, 1.0);
    }
    const float3 t = covered.t;
    const float4 d = composite(pixel, covered.l * push.exposure, t, (t.x + t.y + t.z) / 3.0);
    return OVERLAY == OVERLAY_PACKED ? with_overlay(d, lt.w, covered.dim) : d;
}

// The first sample starts the sum, so at SUPERSAMPLE 1 the loop runs no times and the pass is the
// single-sample one: RADV can keep a one-trip loop, which cost the transparent pass 15%.
[shader("compute")]
[numthreads(8, 8, 1)]
void post(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= push.width / SUPERSAMPLE || id.y >= push.height / SUPERSAMPLE)
    {
        return;
    }
    float4 sum = opaque_sample(sample_of(id.xy, 0));
#if LATER_SAMPLES
    for (uint k = 1; k < SUPERSAMPLE * SUPERSAMPLE; ++k)
    {
        sum += opaque_sample(sample_of(id.xy, k));
    }
#endif
    finish(id.xy, sum);
}

// The side of a group in pixels.
static const uint GROUP = 8;
// At SUPERSAMPLE > 1 a group's output pixels cover GROUP * SUPERSAMPLE render pixels per axis, which
// it composites in bands of BAND render rows, each in steps of GROUP x GROUP neighboring render
// pixels, before the threads whose blocks the band holds sum them. With each thread walking its own
// block instead, a step's lanes read fragment lists SUPERSAMPLE pixels apart, and the pass took 15
// times its single-sample time at 2 on RADV. Bands of GROUP rows, where whole blocks fit, keep the
// group's shared memory at 4 KB at 4, where all of it at once (16 KB) halved RADV's occupancy.
static const uint BAND = (GROUP % SUPERSAMPLE == 0) ? GROUP : GROUP * SUPERSAMPLE;
groupshared float4 composites[BAND][GROUP * SUPERSAMPLE];

[shader("compute")]
[numthreads(8, 8, 1)]
void post_transparent(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID, uint3 local: SV_GroupThreadID)
{
    if (SUPERSAMPLE == 1)
    {
        if (id.x >= push.width || id.y >= push.rows)
        {
            return;
        }
        const uint2 out = uint2(id.x, push.first_row + id.y);
        finish(out, transparent_sample(out));
        return;
    }
    // No thread leaves before a barrier.
    const uint2 first = ((group.xy * GROUP) + uint2(0, push.first_row)) * SUPERSAMPLE;
    const uint end_row = (push.first_row + push.rows) * SUPERSAMPLE;
    const bool inside = id.x < push.width / SUPERSAMPLE && id.y < push.rows;
    const uint2 block = local.xy * SUPERSAMPLE;
    for (uint band = 0; band < (GROUP * SUPERSAMPLE) / BAND; ++band)
    {
        if (band != 0)
        {
            GroupMemoryBarrierWithGroupSync();
        }
        for (uint k = 0; k < (BAND / GROUP) * SUPERSAMPLE; ++k)
        {
            const uint2 at = (uint2(k % SUPERSAMPLE, k / SUPERSAMPLE) * GROUP) + local.xy;
            const uint2 pixel = first + uint2(at.x, (band * BAND) + at.y);
            if (pixel.x < push.width && pixel.y < end_row)
            {
                composites[at.y][at.x] = transparent_sample(pixel);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (inside && block.y / BAND == band)
        {
            // sample_of's order.
            const uint row = block.y - (band * BAND);
            float4 sum = composites[row][block.x];
#if LATER_SAMPLES
            for (uint k = 1; k < SUPERSAMPLE * SUPERSAMPLE; ++k)
            {
                sum += composites[row + (k / SUPERSAMPLE)][block.x + (k % SUPERSAMPLE)];
            }
#endif
            finish(uint2(id.x, push.first_row + id.y), sum);
        }
    }
}
