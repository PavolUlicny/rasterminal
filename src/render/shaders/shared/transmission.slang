// KHR_materials_transmission and KHR_materials_volume as the Khronos glTF Sample Renderer evaluates
// them (punctual.glsl, ibl.glsl): the transmission lobe of punctual lights, the attenuation through
// the volume and the refracted ray to the volume's far side. Needs brdf.slang before it.

// The roughness transmission blurs with: none at ior 1, rising to the material's at ior 1.5.
inline real apply_ior_to_roughness(real roughness, real ior)
{
    return roughness * clamp((2.0f * ior) - 2.0f, 0.0f, 1.0f);
}

// The radiance transmitted toward unit `v` per unit radiance from a light along unit `l`, at unit
// normal `n` on the eye's side: GGX D times Smith V about `l` mirrored through the surface, with no
// cosine, weighted by the transmission, the dielectric's view-angle transmittance 1 - F(N.V) and
// 1 - metallic. Alpha is alpha_of(roughness) scaled as apply_ior_to_roughness scales roughness; the
// lobe is 0 where that is 0 (ior <= 1), where D would be 0 / 0 in the mirror direction. Volume
// attenuation goes into `base_color`.
inline real3 transmission_btdf(
    real3 base_color, real transmission, real metallic, real roughness, real ior, real3 n, real3 v, real3 l)
{
    const real alpha = apply_ior_to_roughness(alpha_of(roughness), ior);
    // An alpha below 1e-9 (ior within 6e-7 of 1) would put the peak's alpha^4 below the normal range,
    // which GPUs may flush to 0.
    const real a = max(alpha, 1e-9f);
    const real3 mirrored = l - (n * (2.0f * dot(n, l)));
    // The half vector vanishes when the mirrored light points straight away from the eye; the
    // normal stands in, as in the reference.
    const real3 sum = mirrored + v;
    const real length2 = dot(sum, sum);
    const mask defined = length2 > 1e-10f;
    const real3 h = select(defined, sum * rsqrt(select(defined, length2, 1.0f)), n);
    // A cosine rounded past 1 can cancel ggx_distribution's denominator to 0.
    const real n_dot_h = min(abs(dot(n, h)), 1.0f);
    const real n_dot_l = min(abs(dot(n, mirrored)), 1.0f);
    const real n_dot_v = min(abs(dot(n, v)), 1.0f);
    const real lobe = ggx_distribution(n_dot_h, a) * smith_visibility(n_dot_l, n_dot_v, a);
    const real f0 = f0_from_ior(ior);
    const real fresnel = f0 + ((1.0f - f0) * schlick_weight(saturate(dot(n, v))));
    const real weight = transmission * (1.0f - fresnel) * (1.0f - metallic);
    return base_color * select(alpha > 0.0f, lobe * weight, 0.0f);
}

// One channel of volume_attenuation: color c raised to `exponent`, x / d.
inline real attenuation_channel(real c, real exponent)
{
    const mask positive = c > 0.0f;
    const real t = exp2(log2(select(positive, c, 1.0f)) * exponent);
    return select(exponent > 0.0f, select(positive, t, 0.0f), 1.0f);
}

// The transmittance c^(x / d) of `x` world units of a volume whose attenuation color c is reached at
// distance d, per channel. A distance of 0 stands for infinity, as the material stores it, and
// gives 1, as x = 0 does; a channel with c = 0 gives 0 for any x > 0. exp2 and log2 rather than
// pow, whose GPU forms give NaN at 0^0.
inline real3 volume_attenuation(real3 color, real distance, real x)
{
    const mask finite = distance > 0.0f;
    // The cap keeps 0 * infinity out of a channel with c = 1 when x / d overflows.
    const real exponent = select(finite, min(x / select(finite, distance, 1.0f), 3.0e38f), 0.0f);
    const real3 t = real3(
        attenuation_channel(color.x, exponent), attenuation_channel(color.y, exponent),
        attenuation_channel(color.z, exponent));
    return t;
}

// The unit direction of the view ray refracted into the surface at unit normal `n`, on the eye's
// side, from unit `v`, toward the eye: refract(-v, n, 1 / ior) written out. 0 at ior 0, the spec's
// infinite index, and under total internal reflection (ior < 1).
inline real3 refraction_direction(real3 n, real3 v, real ior)
{
    const mask has_index = ior > 0.0f;
    const real eta = 1.0f / select(has_index, ior, 1.0f);
    const real c = dot(n, v);
    const real k = select(has_index, 1.0f - (eta * eta * (1.0f - (c * c))), -1.0f);
    const mask refracts = k >= 0.0f;
    const real3 t = (n * ((eta * c) - sqrt(max(k, 0.0f)))) - (v * eta);
    return select(refracts, t * rsqrt(select(refracts, dot(t, t), 1.0f)), real3(0.0f, 0.0f, 0.0f));
}

// The world length of a ray along unit `d` through `thickness` units of the instance's local space:
// thickness / |M^-1 d| for the instance's 3x3 M, written with M's cofactor matrix (rows cof0 to
// cof2) and determinant as thickness |det| / |cof^T d|, which stays finite where M flattens an
// axis. 0 where cof^T d is 0.
inline real world_thickness(real thickness, real3 cof0, real3 cof1, real3 cof2, real det, real3 d)
{
    const real3 w = (cof0 * d.x) + (cof1 * d.y) + (cof2 * d.z);
    const real length2 = dot(w, w);
    const mask crosses = length2 > 0.0f;
    return select(crosses, thickness * abs(det) * rsqrt(select(crosses, length2, 1.0f)), 0.0f);
}

// The refracted ray from the surface point to the volume's far side: refraction_direction times
// world_thickness along it. 0 at ior 0 or thickness 0.
inline real3 transmission_ray(
    real3 n, real3 v, real ior, real thickness, real3 cof0, real3 cof1, real3 cof2, real det)
{
    const real3 d = refraction_direction(n, v, ior);
    return d * world_thickness(thickness, cof0, cof1, cof2, det, d);
}
