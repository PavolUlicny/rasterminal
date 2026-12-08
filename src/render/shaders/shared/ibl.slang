// Image-based lighting (PLAN 5.4.3): split-sum specular with multiple-scattering energy
// compensation and Lambert diffuse, after Fdez-Aguera, "A Multiple-Scattering Microfacet Model for
// Real-Time Image-based Lighting", JCGT 8(1), 2019, equations 16 to 18 and Listing 2's diffuse
// term. Needs brdf.slang before it.

// F0 fa + fb (equation 16): single-scattering albedo times Fresnel for one channel's F0, from the
// BRDF table's scale fa and bias fb.
inline real fss_ess(real f0, real lut_scale, real lut_bias)
{
    return (f0 * lut_scale) + lut_bias;
}

// Fms Ems (equation 17 times Ems = 1 - Ess), with Favg = F0 + (1 - F0) / 21 the cosine-weighted
// average of Schlick's Fresnel.
inline real fms_ems(real f0, real lut_scale, real lut_bias)
{
    const real ems = 1.0f - (lut_scale + lut_bias);
    const real f_avg = f0 + ((1.0f - f0) / 21.0f);
    return fss_ess(f0, lut_scale, lut_bias) * f_avg * ems / (1.0f - (ems * f_avg));
}

// Outgoing radiance from the environment. `lut_scale` and `lut_bias` are the BRDF table's R and G
// at (N.V, roughness), `prefiltered` the specular cube's radiance along the reflected direction
// at the roughness's level, and `irradiance` the SH irradiance E. The multiple-scattering and
// diffuse lobes see the cosine-weighted radiance E / pi. The specular uses the metallic mix of the
// two F0; the diffuse keeps the energy the dielectric's specular lobes leave.
inline real3 ibl_radiance(
    real3 base_color, real metallic, real ior, real lut_scale, real lut_bias, real3 prefiltered,
    real3 irradiance)
{
    const real f0d = f0_from_ior(ior);
    const real3 f = lerp(real3(f0d, f0d, f0d), base_color, metallic);
    const real3 single = real3(
        fss_ess(f.x, lut_scale, lut_bias), fss_ess(f.y, lut_scale, lut_bias), fss_ess(f.z, lut_scale, lut_bias));
    const real3 multiple = real3(
        fms_ems(f.x, lut_scale, lut_bias), fms_ems(f.y, lut_scale, lut_bias), fms_ems(f.z, lut_scale, lut_bias));
    const real3 cosine_weighted = irradiance * (1.0f / PI); // NOLINT(modernize-use-std-numbers)
    const real3 specular = (single * prefiltered) + (multiple * cosine_weighted);
    const real kd = (1.0f - metallic) * (1.0f - fss_ess(f0d, lut_scale, lut_bias) - fms_ems(f0d, lut_scale, lut_bias));
    return specular + (base_color * kd * cosine_weighted);
}
