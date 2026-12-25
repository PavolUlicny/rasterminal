// The refraction backdrop's passes, in frames where a transmission node refracts (gpu::Refraction).
// backdrop_resolve runs per render pixel after the transparent append: it composites the pixel's
// list behind its first refracting node, or the whole list without one, over the opaque result,
// and stores the texel and the depth of its nearest content at level 0. backdrop_mip fills one
// level from the one below. post.slang then composites the nodes in front, the refracting node and
// the backdrop.

typealias real = float;
typealias real2 = float2;
typealias real3 = float3;
typealias real4 = float4;
typealias mask = bool;
typealias ivec = int;
typealias uvec = uint;
typealias sint = int;
typealias sreal = float;

#include "shared/backdrop.slang"
#include "shared/angles.slang"
#include "shared/equirect.slang"
#include "transparent_lists.slang"

// render::BackgroundMode's environment.
static const uint MODE_ENVIRONMENT = 2;
static const float HALF_MAX = 65504.0;

// The layout of BackdropPush in src/render/gpu/refraction.cpp.
struct Push
{
    float4 ray_origin; // render::Background's ray through render pixel center (px, py)
    float4 ray_x; // w: render::Background::equirect_level
    float4 ray_y;
    uint width; // of the render
    // backdrop_resolve's render rows: [first_row, first_row + rows).
    uint first_row;
    uint rows;
    uint mode;    // render::BackgroundMode
    uint source;  // of the environment sampled for empty pixels; none when nothing is
    uint texture; // bindless slot of the environment's background, or of its specular cube
    uint sampler;
    // The environment's scale without the exposure: the backdrop holds unexposed radiance, which
    // post exposes.
    float scale;
    uint packed_overlay; // the radiance target's negative alpha is an overlay code (gpu::Overlay)
    uint level;          // backdrop_mip's level to fill
};

[[vk::push_constant]] ConstantBuffer<Push> push;
// gpu::RADIANCE_BINDING and gpu::BACKDROP_BINDING.
[[vk::binding(34, 0)]] [format("rgba16f")] RWTexture2D<float4> radiance;
[[vk::binding(29, 0)]] RWByteAddressBuffer backdrop;
#include "bindless.slang"
#include "environment_sample.slang"
#include "backdrop_frame.slang"

// gpu::DEPTH_SLOT: the opaque surfaces' device depth, 0 where nothing is.
static const uint DEPTH_SLOT = 0;

[shader("compute")]
[numthreads(8, 8, 1)]
void backdrop_resolve(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.rows)
    {
        return;
    }
    const uint2 pixel = uint2(id.x, push.first_row + id.y);
    const BackdropFrame f = backdrop_frame();
    const float4 lt = radiance[pixel];
    float3 l = lt.xyz;
    // A covered pixel's overlay code decodes to T = 0.
    const float opaque_t = push.packed_overlay != 0 ? max(lt.w, 0.0) : lt.w;
    float3 t = float3(opaque_t, opaque_t, opaque_t);
    float depth = bindless_depth(DEPTH_SLOT).Load(int3(int2(pixel), 0));
    const uint at = (pixel.y * states[0].stride) + pixel.x;
    const uint head = heads[at];
    if (head != LIST_END)
    {
        const ListComposite behind = composite_list(head, true, WALK_BEHIND, f.r_min);
        // Additive layers can sum past the half range the stored radiance keeps to.
        l = min(behind.lf + (behind.tf * l), HALF_MAX);
        t = behind.tf * t;
        if (behind.has_first)
        {
            depth = asfloat(behind.first_depth);
        }
        if (f.empty_lists != 0)
        {
            heads[at] = LIST_END;
        }
    }
    if (push.mode == MODE_ENVIRONMENT && any(t > 0.0))
    {
        // As post composites the environment background: it joins the radiance through T.
        const float2 center = float2(pixel) + 0.5;
        const float3 ray = push.ray_origin.xyz + (push.ray_x.xyz * center.x) + (push.ray_y.xyz * center.y);
        l += environment_along(ray, push.source, push.texture, push.sampler, push.ray_x.w) * push.scale * t;
        t = float3(0.0, 0.0, 0.0);
    }
    const BackdropLevel base = backdrop_level(0);
    backdrop.Store2(BACKDROP_TEXELS + ((base.offset + (pixel.y * base.stride) + pixel.x) * 8),
                    uint2(rgb9e5_pack(l), unorm10x3_pack(t)));
    backdrop.Store(backdrop_depth_address(f, pixel), asuint(depth));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void backdrop_mip(uint3 id: SV_DispatchThreadID)
{
    const BackdropLevel target = backdrop_level(push.level);
    if (id.x >= target.width || id.y >= target.height)
    {
        return;
    }
    backdrop.Store2(BACKDROP_TEXELS + ((target.offset + (id.y * target.stride) + id.x) * 8),
                    tent_downsample(backdrop_level(push.level - 1), id.x, id.y));
}
