// Image-based lighting: split-sum specular with multiple-scattering energy compensation and Lambert
// diffuse, after Fdez-Aguera, "A Multiple-Scattering Microfacet Model for Real-Time Image-based
// Lighting", JCGT 8(1), 2019, equations 16 to 18 and Listing 2's diffuse term. Needs brdf.slang
// before it.

// Single-scattering albedo times Fresnel (equation 16), F fa + fb, for one channel, with the
// roughness-dependent Fresnel of the paper's listings and the Khronos glTF Sample Viewer
// (getIBLGGXFresnel): F = F0 + (max(1 - roughness, F0) - F0) (1 - N.V)^5.
inline real fss_ess(real f0, real roughness, real n_dot_v, real lut_scale, real lut_bias)
{
    const real f = f0 + ((max(1.0f - roughness, f0) - f0) * schlick_weight(n_dot_v));
    return (f * lut_scale) + lut_bias;
}

// Fms Ems (equation 17 times Ems = 1 - Ess) from the single-scattering term, with
// Favg = F0 + (1 - F0) / 21 the cosine-weighted average of Schlick's Fresnel.
inline real fms_ems(real f0, real single, real lut_scale, real lut_bias)
{
    const real ems = 1.0f - (lut_scale + lut_bias);
    const real f_avg = f0 + ((1.0f - f0) / 21.0f);
    return single * f_avg * ems / (1.0f - (ems * f_avg));
}

// Outgoing radiance from the environment. `roughness` is the clamped roughness the table and the
// cube were read at, `lut_scale` and `lut_bias` the BRDF table's R and G at (N.V, roughness),
// `prefiltered` the specular cube's radiance along the reflected direction at the roughness's
// level, and `irradiance` the SH irradiance E. The multiple-scattering and diffuse lobes see the
// cosine-weighted radiance E / pi. As appendix B mixes the BRDF, the dielectric (specular over
// diffuse, with what its specular lobes leave) and the metal (Fresnel from the base color) are
// evaluated apart and mixed by metallic, as the Sample Viewer does.
// `diffuse_weight` scales the dielectric's diffuse lobe alone: 1 - transmission on transmissive
// surfaces, else 1.
inline real3 ibl_radiance(
    real3 base_color, real metallic, real roughness, real ior, real n_dot_v, real lut_scale, real lut_bias,
    real3 prefiltered, real3 irradiance, real diffuse_weight)
{
    const real3 cosine_weighted = irradiance * (1.0f / PI); // NOLINT(modernize-use-std-numbers)
    const real f0d = f0_from_ior(ior);
    const real single_d = fss_ess(f0d, roughness, n_dot_v, lut_scale, lut_bias);
    const real multiple_d = fms_ems(f0d, single_d, lut_scale, lut_bias);
    const real3 dielectric = (prefiltered * single_d) + (cosine_weighted * multiple_d) +
                             (base_color * cosine_weighted * (diffuse_weight * (1.0f - single_d - multiple_d)));
    const real3 single_m = real3(
        fss_ess(base_color.x, roughness, n_dot_v, lut_scale, lut_bias),
        fss_ess(base_color.y, roughness, n_dot_v, lut_scale, lut_bias),
        fss_ess(base_color.z, roughness, n_dot_v, lut_scale, lut_bias));
    const real3 multiple_m = real3(
        fms_ems(base_color.x, single_m.x, lut_scale, lut_bias), fms_ems(base_color.y, single_m.y, lut_scale, lut_bias),
        fms_ems(base_color.z, single_m.z, lut_scale, lut_bias));
    const real3 metal = (single_m * prefiltered) + (multiple_m * cosine_weighted);
    return lerp(dielectric, metal, metallic);
}

// What the dielectric's specular lobes leave of the environment's light, 1 - Fss Ess - Fms Ems,
// the share its diffuse lobe takes in ibl_radiance and transmission lets through.
inline real dielectric_remainder(real roughness, real ior, real n_dot_v, real lut_scale, real lut_bias)
{
    const real f0d = f0_from_ior(ior);
    const real single_d = fss_ess(f0d, roughness, n_dot_v, lut_scale, lut_bias);
    return 1.0f - single_d - fms_ems(f0d, single_d, lut_scale, lut_bias);
}
