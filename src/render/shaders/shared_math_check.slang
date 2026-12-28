// Compiles every shared shading-math file as Slang: the build runs slangc on this entry point and
// keeps nothing. It also evaluates one shared function per dispatch, chosen by push.function in the
// order of render::cpu::checks::SharedFn, so the GPU half of the shared-math test can run the cases of
// tests/render/cpu/shared_math_cases.h through it. Arguments and results use
// render::cpu::checks::SharedArrays' channel layout, interleaved: element i's channel k is
// inputs[i * INPUTS + k] and outputs[i].x to .z.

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
#include "shared/ibl.slang"
#include "shared/sh.slang"
#include "shared/diffuse.slang"
#include "shared/lights.slang"
#include "shared/material.slang"
#include "shared/lightmap.slang"
#include "shared/shadow.slang"
#include "shared/ao.slang"
#include "shared/fxaa.slang"
#include "shared/styles.slang"
#include "shared/transmission.slang"
#include "shared/clearcoat.slang"
#include "shared/sheen.slang"
#include "shared/angles.slang"
#include "shared/iridescence.slang"
#include "shared/anisotropy.slang"
#include "shared/backdrop.slang"
#include "shared/equirect.slang"

struct Push
{
    uint function;
    uint count;
};

[[vk::push_constant]] ConstantBuffer<Push> push;
[[vk::binding(0, 0)]] StructuredBuffer<float> inputs;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> outputs;

// render::cpu::checks::SHARED_INPUTS.
static const uint INPUTS = 33;

float arg(uint i, uint k)
{
    return inputs[(i * INPUTS) + k];
}

float3 arg3(uint i, uint k)
{
    return float3(arg(i, k), arg(i, k + 1), arg(i, k + 2));
}

// A packed word from its low and high 16 bits, each an integer in a float.
uint word_arg(uint i, uint k)
{
    return uint(arg(i, k)) | (uint(arg(i, k + 1)) << 16);
}

// A packed word as its low and high 16 bits, exact in floats.
float3 word_result(uint word)
{
    return float3(float(word & 0xffffu), float(word >> 16), 0.0);
}

// The stretched lobe of a surface facing +Z with its tangent along +X.
Stretch stretch_at(float roughness, float strength, float rule, float3 v)
{
    return stretch_of(roughness, strength, rule, float3(0.0, 0.0, 1.0), v, clamp(v.z, 1e-4, 1.0), float3(1.0, 0.0, 0.0));
}

float3 stretch_alphas(float roughness, float strength, float rule)
{
    const Stretch s = stretch_at(roughness, strength, rule, float3(0.0, 0.0, 1.0));
    return float3(s.along, s.across, stretched_roughness(s));
}

// The weighted mean of the directions the arc's reflections come from.
float3 arc_mean(Stretch s, float3 v)
{
    const float3 n = float3(0.0, 0.0, 1.0);
    Arc arc = arc_of(s, n, v);
    float3 sum = float3(0.0, 0.0, 0.0);
    float total = 0.0;
    for (int i = 0; i < 32; ++i)
    {
        const float3 h = arc_half(arc, s, n);
        const float3 l = arc_light(arc, h);
        const float weight = float(i) < arc.count ? arc_weight(arc, s, n, h, l) : 0.0;
        sum += l * weight;
        total += weight;
        arc.at = arc_next(arc);
    }
    return sum / total;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void evaluate(uint3 id: SV_DispatchThreadID)
{
    const uint i = id.x;
    if (i >= push.count)
    {
        return;
    }
    float3 r = float3(0.0, 0.0, 0.0);
    switch (push.function)
    {
    case 0:
        r.x = srgb_encode(arg(i, 0));
        break;
    case 1:
        r.x = srgb_decode(arg(i, 0));
        break;
    case 2:
        r = tonemap_khronos_neutral(arg3(i, 0));
        break;
    case 3:
        r = tonemap_agx(arg3(i, 0));
        break;
    case 4:
        r = tonemap_aces(arg3(i, 0));
        break;
    case 5:
        r = tonemap_none(arg3(i, 0));
        break;
    case 6:
        r.x = exp2(arg(i, 0));
        break;
    case 7:
        r.x = log2(arg(i, 0));
        break;
    case 8:
        r.x = pow(arg(i, 0), arg(i, 1));
        break;
    case 9:
        r.x = f0_from_ior(arg(i, 0));
        break;
    case 10:
        r.x = ggx_distribution(arg(i, 0), arg(i, 1));
        break;
    case 11:
        r.x = smith_visibility(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    case 12:
        r = fresnel_schlick(arg3(i, 0), arg(i, 3));
        break;
    case 13:
        r.x = alpha_of(arg(i, 0));
        break;
    case 14:
        r = brdf_direct(arg3(i, 0), arg3(i, 3), arg(i, 6), arg3(i, 7), arg(i, 10), arg(i, 11), arg(i, 12), arg(i, 13), arg(i, 14));
        break;
    case 15:
        r = ibl_radiance(arg3(i, 0), arg3(i, 3), arg(i, 6), arg(i, 7), arg3(i, 8), arg(i, 11), arg(i, 12), arg(i, 13), arg(i, 14), arg3(i, 15), arg3(i, 18), arg(i, 21));
        break;
    case 16:
    {
        Sh9 sh;
        sh.c0 = arg3(i, 0);
        sh.c1 = arg3(i, 3);
        sh.c2 = arg3(i, 6);
        sh.c3 = arg3(i, 9);
        sh.c4 = arg3(i, 12);
        sh.c5 = arg3(i, 15);
        sh.c6 = arg3(i, 18);
        sh.c7 = arg3(i, 21);
        sh.c8 = arg3(i, 24);
        r = sh_irradiance(sh, arg3(i, 27));
        break;
    }
    case 17:
        r.x = range_window(arg(i, 0), arg(i, 1));
        break;
    case 18:
        r.x = decay_falloff(arg(i, 0), uint(arg(i, 1)));
        break;
    case 19:
        r.x = attenuation_falloff(arg(i, 0), arg3(i, 1));
        break;
    case 20:
        r.x = spot_cone(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    case 21:
        r = brdf_direct_specular(arg3(i, 0), arg3(i, 3), arg(i, 6), arg(i, 7), arg(i, 8), arg(i, 9), arg(i, 10));
        break;
    case 22:
        r = ibl_radiance_specular(arg3(i, 0), arg3(i, 3), arg(i, 6), arg(i, 7), arg(i, 8), arg(i, 9), arg3(i, 10), arg3(i, 13));
        break;
    case 23:
        r = normal_mapped(arg3(i, 0), arg3(i, 3), arg(i, 6), arg3(i, 7), arg(i, 10));
        break;
    case 24:
        r.x = occlusion_weight(arg(i, 0), arg(i, 1));
        break;
    case 25:
        r.x = resolved_opacity(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    case 26:
        r = lightmap_result(arg3(i, 0), arg3(i, 3));
        break;
    case 27:
        r = split_irradiance(arg3(i, 0), arg3(i, 3), arg(i, 6));
        break;
    case 28:
        r.x = shadow_row(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3), arg(i, 4));
        break;
    case 29:
        r.x = shadow_filter(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3), arg(i, 4));
        break;
    case 30:
        r.x = shadow_depth_bias(arg(i, 0), arg(i, 1));
        break;
    case 31:
        r.x = shadow_normal_offset(arg(i, 0));
        break;
    case 32:
        r.x = ground_weight(arg3(i, 0));
        break;
    case 33:
        r.x = ground_shadow(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3));
        break;
    case 34:
        r.x = ao_acos(arg(i, 0));
        break;
    case 35:
        r.x = ao_falloff(arg(i, 0), arg(i, 1));
        break;
    case 36:
        r.x = ao_horizon(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3));
        break;
    case 37:
        r.x = ao_step_share(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3), arg(i, 4));
        break;
    case 38:
        r.x = ao_slice(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3), arg(i, 4));
        break;
    case 39:
        r.x = ao_visibility(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    case 40:
        r.x = ao_edge_weight(arg(i, 0), arg(i, 1));
        break;
    case 41:
        r.xy = ao_oct_encode(float3(arg(i, 0), arg(i, 1), arg(i, 2)));
        break;
    case 42:
        r = ao_oct_decode(float2(arg(i, 0), arg(i, 1)));
        break;
    case 43:
        r.x = fxaa_luma(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    case 44:
        r.x = fxaa_range(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3), arg(i, 4));
        break;
    case 45:
        r.x = fxaa_orientation(
            arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3), arg(i, 4), arg(i, 5), arg(i, 6), arg(i, 7), arg(i, 8)
        );
        break;
    case 46:
        r.x = fxaa_subpixel(
            arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3), arg(i, 4), arg(i, 5), arg(i, 6), arg(i, 7), arg(i, 8), arg(i, 9)
        );
        break;
    case 47:
        r.x = fxaa_offset(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3), arg(i, 4), arg(i, 5));
        break;
    case 48:
        r.x = encode_unorm8_dithered(arg(i, 0), arg(i, 1));
        break;
    case 49:
        r.x = unorm8_code(arg(i, 0));
        break;
    case 50:
        r.x = dither_code(arg(i, 0), arg(i, 1));
        break;
    case 51:
        r.xy = studio_terms(arg3(i, 0), arg3(i, 3), arg3(i, 6), arg3(i, 9), arg3(i, 12), arg3(i, 15), arg(i, 18));
        break;
    case 52:
        r = matcap_normal(arg(i, 0), arg(i, 1));
        break;
    case 53:
        r.xy = matcap_uv(arg3(i, 0));
        break;
    case 54:
        r = uv_checker_color(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3));
        break;
    case 55:
        r = normal_view_color(arg3(i, 0));
        break;
    case 56:
        r.x = edge_distance(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    case 57:
        r.x = line_coverage(arg(i, 0), arg(i, 1));
        break;
    case 58:
        r.x = apply_ior_to_roughness(arg(i, 0), arg(i, 1));
        break;
    case 59:
        r = transmission_btdf(arg3(i, 0), arg(i, 3), arg(i, 4), arg(i, 5), arg(i, 6), arg3(i, 7), arg(i, 10), arg3(i, 11), arg3(i, 14), arg3(i, 17));
        break;
    case 60:
        r = volume_attenuation(arg3(i, 0), arg(i, 3), arg(i, 4));
        break;
    case 61:
        r = refraction_direction(arg3(i, 0), arg3(i, 3), arg(i, 6));
        break;
    case 62:
        r.x = world_thickness(arg(i, 0), arg3(i, 1), arg3(i, 4), arg3(i, 7), arg(i, 10), arg3(i, 11));
        break;
    case 63:
        r = word_result(rgb9e5_pack(arg3(i, 0)));
        break;
    case 64:
        r = rgb9e5_unpack(word_arg(i, 0));
        break;
    case 65:
        r = word_result(unorm10x3_pack(arg3(i, 0)));
        break;
    case 66:
        r = unorm10x3_unpack(word_arg(i, 0));
        break;
    case 67:
        r.x = backdrop_lod(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    case 68:
        r.x = backdrop_position(arg(i, 0), backdrop_level_scale(uint(arg(i, 1))), arg(i, 2));
        break;
    case 69:
        r = backdrop_bilinear(arg3(i, 0), arg3(i, 3), arg3(i, 6), arg3(i, 9), arg(i, 12), arg(i, 13));
        break;
    case 70:
        r = tent_combine(arg3(i, 0), arg3(i, 3), arg3(i, 6), arg3(i, 9));
        break;
    case 71:
        r.x = depth_guard(arg(i, 0), arg(i, 1), float4(arg(i, 2), arg(i, 3), arg(i, 4), arg(i, 5)), arg(i, 6), arg(i, 7));
        break;
    case 72:
        r.x = dielectric_remainder(arg(i, 0), arg3(i, 1), arg(i, 4), arg(i, 5), arg(i, 6), arg(i, 7));
        break;
    case 73:
        r.x = normal_usable(arg(i, 0)) ? 1.0 : 0.0;
        break;
    case 74:
        r.x = coat_weight(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    case 75:
        r.x = coat_direct(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3));
        break;
    case 76:
        r = coat_transmittance(arg3(i, 0), arg(i, 3), arg(i, 4));
        break;
    case 77:
        r.x = arc_tangent2(arg(i, 0), arg(i, 1));
        break;
    case 78:
        r.xy = equirect_uv(arg3(i, 0));
        break;
    case 79:
        r.x = equirect_level(arg3(i, 0), arg(i, 3));
        break;
    case 80:
        r.x = specular_lobe(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3));
        break;
    case 81:
        r.x = sheen_direct(sheen_lobe_of(arg(i, 0), arg(i, 1)), arg(i, 2), arg(i, 3));
        break;
    case 82:
        r.x = sheen_albedo(arg(i, 0), arg(i, 1));
        break;
    case 83:
        r.x = sheen_transmittance(arg3(i, 0), arg(i, 3));
        break;
    case 84:
        r.x = sine_of_half_turns(arg(i, 0));
        break;
    case 85:
        r.x = cosine_of_turns(arg(i, 0));
        break;
    case 86:
        r = film_f0(film_of(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3)), arg(i, 4), arg3(i, 5));
        break;
    case 87:
        r = film_dielectric_f0(film_of(arg(i, 0), arg(i, 1), arg(i, 2), arg(i, 3)), arg(i, 4), arg3(i, 5), arg(i, 8));
        break;
    case 88:
        r = stretch_alphas(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    case 89:
    {
        const float3 n = normalize(arg3(i, 0));
        r = stretch_of(0.5, 0.5, 0.0, n, n, 1.0, stretch_axis(arg3(i, 3), arg3(i, 6), arg(i, 9), arg(i, 10), arg(i, 11)))
                .tangent;
        break;
    }
    case 90:
    {
        const float3 v = normalize(arg3(i, 3));
        const float3 l = normalize(arg3(i, 6));
        const float3 h = normalize(l + v);
        r.x = stretched_lobe(stretch_at(arg(i, 0), arg(i, 1), arg(i, 2), v), l, h, saturate(l.z), saturate(h.z));
        break;
    }
    case 91:
    {
        const float3 v = normalize(arg3(i, 3));
        r = arc_mean(stretch_at(arg(i, 0), arg(i, 1), arg(i, 2), v), v);
        break;
    }
    case 92:
    {
        const float3 v = normalize(arg3(i, 4));
        const float3 l = normalize(arg3(i, 7));
        const float n_dot_v = clamp(v.z, 1e-4, 1.0);
        r = rough_diffuse_color(rough_diffuse_of(arg3(i, 0), arg(i, 3), n_dot_v), saturate(l.z), n_dot_v, dot(l, v));
        break;
    }
    case 93:
        r = rough_diffuse_of(arg3(i, 0), arg(i, 3), arg(i, 4)).even;
        break;
    case 94:
    {
        Sh9 sh;
        sh.c0 = arg3(i, 0);
        sh.c1 = arg3(i, 3);
        sh.c2 = arg3(i, 6);
        sh.c3 = arg3(i, 9);
        sh.c4 = arg3(i, 12);
        sh.c5 = arg3(i, 15);
        sh.c6 = arg3(i, 18);
        sh.c7 = arg3(i, 21);
        sh.c8 = arg3(i, 24);
        r = rough_sh_irradiance(sh, normalize(arg3(i, 27)), normalize(arg3(i, 30)));
        break;
    }
    case 95:
        r = rough_diffuse_radiance(rough_diffuse_of(arg3(i, 0), arg(i, 3), arg(i, 4)), arg3(i, 5), arg3(i, 8));
        break;
    case 96:
        r.x = dispersion_spread(arg(i, 0), arg(i, 1));
        break;
    case 97:
    {
        const float count = spectrum_count(arg(i, 0));
        r = float3(count, spectrum_lod(arg(i, 0), count), spectrum_share(arg(i, 0)));
        break;
    }
    case 98:
        r = spectrum_color(spectrum_position(arg(i, 0), arg(i, 1)));
        break;
    case 99:
        r.x = spectrum_offset(arg(i, 0), arg(i, 1), arg(i, 2));
        break;
    default:
        break;
    }
    outputs[i] = float4(r, 0.0);
}
