// The glTF 2.0 metallic-roughness BRDF (glTF 2.0 specification, appendix B): Lambert diffuse, GGX
// distribution, height-correlated Smith visibility and Schlick Fresnel, mixed by metallic.
// Roughness is perceptual; alpha is its square.

// The one pi of the shared files; the files after this one use it too. Slang has no std::numbers,
// so the C++ side's suggestions to use it are suppressed here and at 1 / PI.
static const sreal PI = 3.14159265358979f; // NOLINT(modernize-use-std-numbers)

// Normal-incidence reflectance of a dielectric of index `ior` against air, 0.04 at 1.5.
inline real f0_from_ior(real ior)
{
    const real r = (ior - 1.0f) / (ior + 1.0f);
    return r * r;
}

// Roughness is at least 0.03 (alpha 9e-4), so the GGX lobe stays finite.
inline real alpha_of(real roughness)
{
    const real r = max(roughness, 0.03f);
    return r * r;
}

// The base of the denominator, n_dot_h^2 (alpha^2 - 1) + 1, is written as
// (1 - n_dot_h)(1 + n_dot_h) + n_dot_h^2 alpha^2: the same value without rounding alpha^2 - 1,
// which at the smallest alpha moves the peak by up to 6%.
inline real ggx_distribution(real n_dot_h, real alpha)
{
    const real a2 = alpha * alpha;
    const real f = ((1.0f - n_dot_h) * (1.0f + n_dot_h)) + (n_dot_h * n_dot_h * a2);
    return a2 / (PI * f * f);
}

// V = G / (4 N.L N.V), with 0 where the denominator is 0 (both dots 0).
inline real smith_visibility(real n_dot_l, real n_dot_v, real alpha)
{
    const real a2 = alpha * alpha;
    const real ggx_v = n_dot_l * sqrt((n_dot_v * n_dot_v * (1.0f - a2)) + a2);
    const real ggx_l = n_dot_v * sqrt((n_dot_l * n_dot_l * (1.0f - a2)) + a2);
    const real sum = ggx_v + ggx_l;
    const mask positive = sum > 0.0f;
    return select(positive, 0.5f / select(positive, sum, 1.0f), 0.0f);
}

// (1 - v_dot_h)^5, the weight of f90 = 1 in Schlick's Fresnel.
inline real schlick_weight(real v_dot_h)
{
    const real m = 1.0f - v_dot_h;
    const real m2 = m * m;
    return m2 * m2 * m;
}

inline real3 fresnel_schlick(real3 f0, real v_dot_h)
{
    return f0 + ((1.0f - f0) * schlick_weight(v_dot_h));
}

// The share of light a dielectric reflects at Schlick weight `p`, in its strongest channel. A colored
// specular lobe weakens what lies under it by this one share, as KHR_materials_specular asks: a share
// per channel would turn the light underneath to the complementary color.
inline real dielectric_fresnel(real3 f0, real specular_weight, real p)
{
    const real f = max(f0.x, max(f0.y, f0.z));
    return specular_weight * (f + ((1.0f - f) * p));
}

// The specular lobe D V of an isotropic surface, which its Fresnel and N.L weight.
inline real specular_lobe(real roughness, real n_dot_l, real n_dot_v, real n_dot_h)
{
    const real alpha = alpha_of(roughness);
    return ggx_distribution(n_dot_h, alpha) * smith_visibility(n_dot_l, n_dot_v, alpha);
}

// Reflected radiance per unit incoming radiance, N.L included. Appendix B's mix
// (1 - metallic) fresnel_mix(diffuse, specular) + metallic conductor_fresnel(specular) written
// out: the dielectric Fresnel fd weakens the diffuse, and the two specular Fresnel terms add up to
// one Schlick term of the mixed F0 and F90. The dielectric reflects f0 at normal incidence and white
// at grazing, both times `specular_weight`: gray f0_from_ior and 1 without KHR_materials_specular.
// The metal reflects `metal_f0` at normal incidence, which is `base_color` unless a layer changed it.
// `lobe` is D V, from specular_lobe where the surface is isotropic.
// Callers clamp n_dot_l and v_dot_h to [0, 1].
// `diffuse_weight` scales the diffuse lobe alone: the share that neither kind of transmission takes.
inline real3 brdf_direct(
    real3 base_color, real3 metal_f0, real metallic, real3 f0, real specular_weight, real lobe, real n_dot_l,
    real v_dot_h, real diffuse_weight)
{
    const real p = schlick_weight(v_dot_h);
    const real fd = dielectric_fresnel(f0, specular_weight, p);
    const real3 mixed = lerp(specular_weight * f0, metal_f0, metallic);
    const real f90 = lerp(specular_weight, 1.0f, metallic);
    const real3 f = mixed + ((f90 - mixed) * p);
    const real diffuse =
        diffuse_weight * (1.0f - metallic) * (1.0f - fd) * (1.0f / PI); // NOLINT(modernize-use-std-numbers)
    return ((base_color * diffuse) + (f * lobe)) * n_dot_l;
}
