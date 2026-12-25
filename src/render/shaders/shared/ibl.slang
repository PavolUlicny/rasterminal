// Image-based lighting: split-sum specular with multiple-scattering energy compensation and Lambert
// diffuse, after Fdez-Aguera, "A Multiple-Scattering Microfacet Model for Real-Time Image-based
// Lighting", JCGT 8(1), 2019, equations 16 to 18 and Listing 2's diffuse term. Needs brdf.slang
// before it.

// Single-scattering albedo times Fresnel (equation 16), F fa + fb, for one channel, with the
// roughness-dependent Fresnel of the paper's listings and the Khronos glTF Sample Viewer
// (getIBLGGXFresnel): F = F0 + (max(1 - roughness, F0) - F0) (1 - N.V)^5. `weight` scales the
// reflectance at every angle.
inline real fss_ess(real f0, real weight, real roughness, real n_dot_v, real lut_scale, real lut_bias)
{
    const real f = f0 + ((max(1.0f - roughness, f0) - f0) * schlick_weight(n_dot_v));
    return weight * ((f * lut_scale) + lut_bias);
}
inline real3 fss_ess(real3 f0, real weight, real roughness, real n_dot_v, real lut_scale, real lut_bias)
{
    const real3 share = real3(
        fss_ess(f0.x, weight, roughness, n_dot_v, lut_scale, lut_bias),
        fss_ess(f0.y, weight, roughness, n_dot_v, lut_scale, lut_bias),
        fss_ess(f0.z, weight, roughness, n_dot_v, lut_scale, lut_bias));
    return share;
}

// Fms Ems (equation 17 times Ems = 1 - Ess) from the single-scattering term, with
// Favg = F0 + (1 - F0) / 21 the cosine-weighted average of Schlick's Fresnel.
inline real fms_ems(real f0, real weight, real single, real lut_scale, real lut_bias)
{
    const real ems = 1.0f - (lut_scale + lut_bias);
    const real f_avg = weight * (f0 + ((1.0f - f0) / 21.0f));
    return single * f_avg * ems / (1.0f - (ems * f_avg));
}
inline real3 fms_ems(real3 f0, real weight, real3 single, real lut_scale, real lut_bias)
{
    const real3 share = real3(
        fms_ems(f0.x, weight, single.x, lut_scale, lut_bias), fms_ems(f0.y, weight, single.y, lut_scale, lut_bias),
        fms_ems(f0.z, weight, single.z, lut_scale, lut_bias));
    return share;
}

// Outgoing radiance from the environment. `roughness` is the clamped roughness the table and the
// cube were read at, `lut_scale` and `lut_bias` the BRDF table's R and G at (N.V, roughness),
// `prefiltered` the specular cube's radiance along the reflected direction at the roughness's
// level, and `irradiance` the SH irradiance E. The multiple-scattering and diffuse lobes see the
// cosine-weighted radiance E / pi. As appendix B mixes the BRDF, the dielectric (specular over
// diffuse, with what its specular lobes leave) and the metal (Fresnel from `metal_f0`) are
// evaluated apart and mixed by metallic, as the Sample Viewer does. `metal_f0` and the dielectric's
// `f0` and `specular_weight` are brdf_direct's, and its diffuse lobe takes the smallest channel's
// remainder.
// `diffuse` is what the dielectric's diffuse lobe sends of the environment before the specular lobes
// take their part, base_color E / pi on a Lambertian surface, and `diffuse_weight` scales it: 1 -
// transmission on transmissive surfaces, else 1.
inline real3 ibl_radiance(
    real3 diffuse, real3 metal_f0, real metallic, real roughness, real3 f0, real specular_weight, real n_dot_v,
    real lut_scale, real lut_bias, real3 prefiltered, real3 irradiance, real diffuse_weight)
{
    const real3 cosine_weighted = irradiance * (1.0f / PI); // NOLINT(modernize-use-std-numbers)
    const real3 single_d = fss_ess(f0, specular_weight, roughness, n_dot_v, lut_scale, lut_bias);
    const real3 multiple_d = fms_ems(f0, specular_weight, single_d, lut_scale, lut_bias);
    const real3 rest = 1.0f - single_d - multiple_d;
    const real remainder = min(rest.x, min(rest.y, rest.z));
    const real3 dielectric = (prefiltered * single_d) + (cosine_weighted * multiple_d) +
                             (diffuse * (diffuse_weight * remainder));
    const real3 single_m = fss_ess(metal_f0, 1.0f, roughness, n_dot_v, lut_scale, lut_bias);
    const real3 multiple_m = fms_ems(metal_f0, 1.0f, single_m, lut_scale, lut_bias);
    const real3 metal = (single_m * prefiltered) + (multiple_m * cosine_weighted);
    return lerp(dielectric, metal, metallic);
}

// What the dielectric's specular lobes leave of the environment's light, 1 - Fss Ess - Fms Ems,
// the share its diffuse lobe takes in ibl_radiance and transmission lets through.
inline real dielectric_remainder(
    real roughness, real3 f0, real specular_weight, real n_dot_v, real lut_scale, real lut_bias)
{
    // The strongest channel leaves the least.
    const real f = max(f0.x, max(f0.y, f0.z));
    const real single_d = fss_ess(f, specular_weight, roughness, n_dot_v, lut_scale, lut_bias);
    return 1.0f - single_d - fms_ems(f, specular_weight, single_d, lut_scale, lut_bias);
}
