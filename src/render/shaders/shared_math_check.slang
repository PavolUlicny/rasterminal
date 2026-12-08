// Compiles every shared shading-math file as Slang (PLAN 5.12): the build runs slangc on this
// entry point and keeps nothing. It also evaluates one shared function per dispatch, chosen by
// push.function in the order of render::cpu::SharedFn, so the GPU half of the shared-math test
// can run the cases of tests/render/cpu/shared_math_cases.h through it. Functions of one value
// read and write x; pow reads its exponent from y.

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

struct Push
{
    uint function;
    uint count;
};

[[vk::push_constant]] ConstantBuffer<Push> push;
[[vk::binding(0, 0)]] StructuredBuffer<float4> inputs;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> outputs;

[shader("compute")]
[numthreads(64, 1, 1)]
void evaluate(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= push.count)
    {
        return;
    }
    float3 c = inputs[id.x].xyz;
    float3 r = float3(0.0, 0.0, 0.0);
    switch (push.function)
    {
    case 0:
        r.x = srgb_encode(c.x);
        break;
    case 1:
        r.x = srgb_decode(c.x);
        break;
    case 2:
        r = tonemap_khronos_neutral(c);
        break;
    case 3:
        r = tonemap_agx(c);
        break;
    case 4:
        r = tonemap_aces(c);
        break;
    case 5:
        r = tonemap_none(c);
        break;
    case 6:
        r.x = exp2(c.x);
        break;
    case 7:
        r.x = log2(c.x);
        break;
    case 8:
        r.x = pow(c.x, c.y);
        break;
    default:
        break;
    }
    outputs[id.x] = float4(r, 0.0);
}
