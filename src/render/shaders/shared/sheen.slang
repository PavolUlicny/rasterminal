// KHR_materials_sheen: a layer of upright fibers over the material, brightest where the light or the eye
// grazes it. The lobe is the extension's: the Charlie distribution of Estevez and Kulla ("Production
// Friendly Microfacet Sheen BRDF", 2017) with their fitted shadowing.

// Below the least roughness the distribution is a spike at half vectors along the surface and nothing
// elsewhere.
inline real sheen_roughness(real roughness)
{
    return max(roughness, 0.07f);
}

// The coefficients of `sheen_curve`.
struct SheenCurve
{
    real ka;
    real kb;
    real kc;
    real kd;
    real ke;
};

// The lobe at one roughness and view.
struct SheenLobe
{
    SheenCurve curve;
    real middle; // the curve's value at 0.5, about which it is mirrored
    real power;  // of the squared sine in the distribution
    real scale;  // the distribution's normalization over 4 N.V
    real view;   // 1 + the shadowing toward the eye
};

// The logarithm of the shadowing at a cosine in [0, 0.5].
inline real sheen_curve(SheenCurve k, real cosine)
{
    return (k.ka / (1.0f + (k.kb * pow(cosine, k.kc)))) + (k.kd * cosine) + k.ke;
}

inline real sheen_lambda(SheenCurve k, real middle, real cosine)
{
    const mask low = cosine < 0.5f;
    const real curve = sheen_curve(k, select(low, cosine, 1.0f - cosine));
    return exp(select(low, curve, (2.0f * middle) - curve));
}

// `n_dot_v` in [1e-4, 1].
inline SheenLobe sheen_lobe_of(real roughness, real n_dot_v)
{
    const real r = sheen_roughness(roughness);
    const real alpha = r * r;
    const real t = (1.0f - alpha) * (1.0f - alpha);
    SheenCurve k;
    k.ka = lerp(21.5473f, 25.3245f, t);
    k.kb = lerp(3.82987f, 3.32435f, t);
    k.kc = lerp(0.19823f, 0.16801f, t);
    k.kd = lerp(-1.97760f, -1.27393f, t);
    k.ke = lerp(-4.32054f, -4.85967f, t);
    SheenLobe s;
    s.curve = k;
    s.middle = sheen_curve(k, 0.5f);
    s.power = 0.5f / alpha;
    s.scale = (2.0f + (1.0f / alpha)) * (0.125f / PI) / n_dot_v;
    s.view = 1.0f + sheen_lambda(k, s.middle, n_dot_v);
    return s;
}

// Light a white sheen reflects per unit incoming radiance, N.L included. Callers clamp n_dot_l and
// n_dot_h to [0, 1].
inline real sheen_direct(SheenLobe s, real n_dot_l, real n_dot_h)
{
    const real distribution = s.scale * pow((1.0f - n_dot_h) * (1.0f + n_dot_h), s.power);
    return select(n_dot_l > 0.0f, distribution / (s.view + sheen_lambda(s.curve, s.middle, n_dot_l)), 0.0f);
}

// The share of white light from everywhere that a white sheen reflects toward the eye: a fit of the
// lobe's integral, within 0.01 on average and 0.12 at the least roughness and a grazing view.
inline real sheen_albedo(real roughness, real n_dot_v)
{
    const real r = sheen_roughness(roughness);
    const real i = 1.0f / (r + 0.1f);
    const real c0 = -1.1435f + (0.7954f * r) + (0.3343f * i);
    const real c1 = 3.4634f - (2.9014f * r) - (3.1462f * i);
    const real c2 = -1.3945f + (1.4691f * r) + (0.6245f * i);
    return min(exp(c0 + (n_dot_v * (c1 + (n_dot_v * c2)))), 1.0f);
}

// The share of the light from below that passes a sheen of this color and albedo. The strongest channel
// decides for all three, so the base keeps its hue. An HDR color can reflect more than there is.
inline real sheen_transmittance(real3 color, real albedo)
{
    return max(1.0f - (max(color.x, max(color.y, color.z)) * albedo), 0.0f);
}
