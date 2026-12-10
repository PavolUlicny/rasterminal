// Shadows and the ground shadow catcher (PLAN 5.6): the derived light's split of the diffuse
// environment term, the comparison filter, the depth bias and normal offset, and the catcher's
// shadow amount.

// Depth bias in texels of map depth, starting values for tuning on rendered scenes. One texel of
// constant bias; a slope term of two texels, since the filter's 4x4 footprint reaches two texels
// from the receiver; the tangent capped at 2, as opengl-tutorial.org's shadow mapping tutorial
// caps it (bias 0.005 tan(acos(n.l)) clamped to 0.01). The normal offset handles steeper slopes.
static const sreal BIAS_CONSTANT = 1.0f;
static const sreal BIAS_SLOPE = 2.0f;
static const sreal BIAS_MAX_SLOPE = 2.0f;

// The derived light's diffuse environment term E_amb + vis (E_full - E_amb), with `full` and
// `ambient` from sh_irradiance of the environment's whole SH and of its ambient part. vis = 1
// gives the whole irradiance.
inline real3 split_irradiance(real3 full, real3 ambient, real vis)
{
    return ambient + (vis * (full - ambient));
}

// One bilinear 2x2 comparison: four comparison results (1 lit, 0 shadowed) at texels (0, 0),
// (1, 0), (0, 1) and (1, 1), weighted by the receiver's fractional texel position.
inline real shadow_bilinear(real c00, real c10, real c01, real c11, real fx, real fy)
{
    return lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fy);
}

// The mean of the 3x3 bilinear taps one texel apart, a 4x4 texel footprint.
inline real shadow_filter(real t0, real t1, real t2, real t3, real t4, real t5, real t6, real t7, real t8)
{
    return (t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8) / 9.0f;
}

// Slope-scaled depth bias in map depth units: texel_depth (BIAS_CONSTANT + BIAS_SLOPE
// min(tan(acos(n_dot_l)), BIAS_MAX_SLOPE)), with `texel_depth` the map depth one texel spans.
// n_dot_l at or below 0 takes the capped slope. sin = sqrt((1 - c) (1 + c)) keeps its precision
// near c = 1, where 1 - c^2 would cancel.
inline real shadow_depth_bias(real n_dot_l, real texel_depth)
{
    const real c = saturate(n_dot_l);
    const real slope = min(sqrt((1.0f - c) * (1.0f + c)) / max(c, 1e-6f), BIAS_MAX_SLOPE);
    return texel_depth * (BIAS_CONSTANT + (BIAS_SLOPE * slope));
}

// How far a receiver moves along its normal before the lookup, in world units, from the world
// size of one map texel at the receiver.
inline real shadow_normal_offset(real texel_world)
{
    return 1.5f * texel_world;
}

// A shadowing light's weight on the ground: the Rec. 709 luminance of its unshadowed irradiance on
// the plane.
inline real ground_weight(real3 irradiance)
{
    return dot(irradiance, real3(0.2126f, 0.7152f, 0.0722f));
}

// The catcher's shadow amount s = 1 - ao sum(w_i vis_i) / sum(w_i), and 1 - ao without a weight.
// It writes no radiance and a transmittance of 1 - s.
inline real ground_shadow(real ao, real weighted_vis, real weight_sum)
{
    const mask weighted = weight_sum > 0.0f;
    const real visible = select(weighted, weighted_vis / select(weighted, weight_sum, 1.0f), 1.0f);
    return 1.0f - (ao * visible);
}
