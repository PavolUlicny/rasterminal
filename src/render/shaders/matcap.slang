// The Solid style's matcap image (PLAN 5.8.1), one thread per texel: shared/styles.slang's
// studio_terms seen along -z at matcap_normal of the texel's center, row 0 at the top, rounded to
// half precision. Bindings and layouts match src/render/gpu/shading.h and shading.cpp.

typealias real = float;
typealias real2 = float2;
typealias real3 = float3;
typealias real4 = float4;
typealias mask = bool;
typealias ivec = int;
typealias uvec = uint;
typealias sint = int;
typealias sreal = float;

#include "shared/brdf.slang"
#include "shared/srgb.slang"
#include "shared/styles.slang"

// render::STUDIO_KEY, STUDIO_FILL and STUDIO_RIM, and render::MATCAP_SIZE.
struct MatcapPush
{
    float4 key;
    float4 fill;
    float4 rim;
    uint4 size;
};

[[vk::push_constant]] ConstantBuffer<MatcapPush> matcap_push;

// gpu::MATCAP_BINDING
[[vk::binding(40, 0)]] [format("rg16f")] RWTexture2D<float2> matcap;

// The half float nearest `x`, ties to even, as a float: the store into the image is then exact, so
// no driver's conversion rounding reaches the texels the CPU backend rounds the same way. `x` is
// finite and below the largest half.
float half_rounded(float x)
{
    const uint bits = asuint(x);
    const uint sign = bits & 0x80000000;
    const uint magnitude = bits & 0x7FFFFFFF;
    // Below 2^-14 halves are subnormal, multiples of 2^-24. Scaling by 2^24 is exact.
    if (magnitude < 0x38800000)
    {
        const float scaled = asfloat(magnitude) * 16777216.0;
        float whole = floor(scaled);
        const float rest = scaled - whole;
        const bool odd = (uint(whole) & 1) != 0;
        whole += rest > 0.5 || (rest == 0.5 && odd) ? 1.0 : 0.0;
        return asfloat(sign | asuint(whole * 5.9604644775390625e-8));
    }
    // Ten mantissa bits stay; the dropped thirteen round to nearest, ties to the even kept bit.
    const uint lsb = (magnitude >> 13) & 1;
    return asfloat(sign | ((magnitude + 0xFFF + lsb) & 0xFFFFE000));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void matcap_fill(uint3 id: SV_DispatchThreadID)
{
    const uint size = matcap_push.size.x;
    if (id.x >= size || id.y >= size)
    {
        return;
    }
    // Exact for a power-of-two size, as render::MATCAP_SIZE is.
    const float scale = 1.0 / float(size);
    const float3 n = matcap_normal((float(id.x) + 0.5) * scale, (float(id.y) + 0.5) * scale);
    const float2 t = studio_terms(n, float3(0.0, 0.0, 1.0), matcap_push.key.xyz, matcap_push.fill.xyz,
                                  matcap_push.rim.xyz, float3(0.0, 1.0, 0.0), 1.0);
    matcap[id.xy] = float2(half_rounded(t.x), half_rounded(t.y));
}
