// KHR_materials_clearcoat: a thin dielectric layer over the whole material, emission included. It
// reflects `coat_weight` of its own light, which `coat_direct` and the environment give it, and lets
// `coat_transmittance` of what lies under it through. Needs brdf.slang before it.

// The share of light the coat reflects toward the eye: the clearcoat factor times Schlick's Fresnel
// about the coat's normal.
inline real coat_weight(real clearcoat, real f0, real n_dot_v)
{
    return clearcoat * (f0 + ((1.0f - f0) * schlick_weight(n_dot_v)));
}

// Light the coat's lobe reflects per unit incoming radiance, N.L included, before its weight. Callers
// clamp as for brdf_direct.
inline real coat_direct(real roughness, real n_dot_l, real n_dot_v, real n_dot_h)
{
    const real alpha = alpha_of(roughness);
    return ggx_distribution(n_dot_h, alpha) * smith_visibility(n_dot_l, n_dot_v, alpha) * n_dot_l;
}

// The share of the light from below that passes a coat of this `weight`. The coat's `color` tints it by
// the clearcoat factor, as Standard Surface's coat_color does; glTF's coat is white.
inline real3 coat_transmittance(real3 color, real clearcoat, real weight)
{
    return lerp(real3(1.0f), color, clearcoat) * (1.0f - weight);
}
