// Material evaluation: the specular-glossiness BRDF and image lighting, tangent-space normal
// mapping, occlusion strength and resolved opacity. Needs brdf.slang and ibl.slang before it.

// The squared lengths a float can normalize lie between these.
static const sreal MIN_NORMAL_SQUARED = 1e-36f;
static const sreal MAX_NORMAL_SQUARED = 1e38f;

// Whether an interpolated vertex normal of squared length `squared` can be normalized. One that
// has canceled out cannot, and the surface takes its triangle's geometric normal.
inline mask normal_usable(real squared)
{
    return select(squared < MAX_NORMAL_SQUARED, squared, 0.0f) > MIN_NORMAL_SQUARED;
}

// The F0 that a material's color gives. An HDR texture or vertex color can exceed 1, where the light
// that bounces between microfacets (fms_ems) and the diffuse remainder turn negative.
inline real3 f0_from_color(real3 color)
{
    const real3 f0 = real3(min(color.x, 1.0f), min(color.y, 1.0f), min(color.z, 1.0f));
    return f0;
}

// KHR_materials_pbrSpecularGlossiness: F0 is the specular color and the diffuse color loses
// what the strongest specular channel reflects, c_diff = diffuse (1 - max(F0)). The glTF Sample
// Viewer applied the same c_diff to direct and image lighting.
inline real3 specular_glossiness_diffuse(real3 diffuse, real3 f0)
{
    return diffuse * (1.0f - max(f0.x, max(f0.y, f0.z)));
}

// Appendix B's BRDF on the extension's inputs: diffuse (1 - F) c_diff / pi with the per-channel
// Schlick F of F0, and specular F D V. Against brdf_direct at metallic 0 and weight 1, the
// intended differences are c_diff's 1 - max(F0) factor and the Fresnel weight of the diffuse taken
// per channel rather than from the strongest one. Callers clamp n_dot_l, n_dot_h and v_dot_h to
// [0, 1] and n_dot_v to [1e-4, 1].
inline real3 brdf_direct_specular(
    real3 diffuse, real3 f0, real roughness, real n_dot_l, real n_dot_v, real n_dot_h, real v_dot_h)
{
    const real alpha = alpha_of(roughness);
    const real s = ggx_distribution(n_dot_h, alpha) * smith_visibility(n_dot_l, n_dot_v, alpha);
    const real3 f = fresnel_schlick(f0, v_dot_h);
    const real3 c_diff = specular_glossiness_diffuse(diffuse, f0);
    return ((c_diff * ((1.0f - f) * (1.0f / PI))) + (f * s)) * n_dot_l; // NOLINT(modernize-use-std-numbers)
}

// ibl_radiance's dielectric lobes over a Lambertian surface of color c_diff, lit by what each channel
// of F0 leaves rather than the strongest. With a gray F0 it is ibl_radiance at metallic 0 and weight
// 1. Arguments as ibl_radiance takes them.
inline real3 ibl_radiance_specular(
    real3 diffuse, real3 f0, real roughness, real n_dot_v, real lut_scale, real lut_bias, real3 prefiltered,
    real3 irradiance)
{
    const real3 cosine_weighted = irradiance * (1.0f / PI); // NOLINT(modernize-use-std-numbers)
    const real3 single = fss_ess(f0, 1.0f, roughness, n_dot_v, lut_scale, lut_bias);
    const real3 multiple = fms_ems(f0, 1.0f, single, lut_scale, lut_bias);
    const real3 c_diff = specular_glossiness_diffuse(diffuse, f0);
    return (prefiltered * single) + (cosine_weighted * multiple) +
           (c_diff * cosine_weighted * (1.0f - single - multiple));
}

// MikkTSpace's per-pixel transform (mikktspace.h): the bitangent w cross(n, t) and the mapped
// normal normalize(x t + y b + z n) from the interpolated, unnormalized n and t, with
// (x, y, z) = (2 texel - 1) (scale, scale, 1). n and t are the front face's; the caller flips the
// result on back faces. A degenerate frame (b of zero length: t zero or parallel to n) or a
// mapped normal of zero length gives normalize(n).
inline real3 normal_mapped(real3 n, real3 t, real w, real3 texel, real scale)
{
    const real x = ((2.0f * texel.x) - 1.0f) * scale;
    const real y = ((2.0f * texel.y) - 1.0f) * scale;
    const real z = (2.0f * texel.z) - 1.0f;
    const real3 b = w * cross(n, t);
    const real3 mapped = (x * t) + (y * b) + (z * n);
    const real squared = dot(mapped, mapped);
    const mask usable = min(dot(b, b), squared) > 0.0f;
    const real3 fallback = n * rsqrt(dot(n, n));
    return select(usable, mapped * rsqrt(select(usable, squared, 1.0f)), fallback);
}

// The weight of indirect light from the occlusion texel, 1 + strength (occlusion - 1) (glTF 2.0,
// occlusionTexture.strength).
inline real occlusion_weight(real occlusion, real strength)
{
    return 1.0f + (strength * (occlusion - 1.0f));
}

// Opacity as glTF multiplies it into the base color's alpha: the factor's alpha, the source prep
// chose (1, the base color texel's alpha or the opacity texture's channel) and the vertex color's
// alpha.
inline real resolved_opacity(real factor, real source, real vertex_alpha)
{
    return factor * source * vertex_alpha;
}
