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

// The comparison filter is the mean of 3x3 bilinear 2x2 comparisons one texel apart (PLAN 5.6.2).
// Its weights separate over the 4x4 texel footprint: along each axis 1 - f, 1, 1, f, with f the
// receiver's fractional texel position, so a row of four comparison results (1 lit, 0 shadowed)
// reduces first and the GPU reads the footprint with four gathers.
inline real shadow_row(real c0, real c1, real c2, real c3, real fx)
{
    return ((1.0f - fx) * c0) + c1 + c2 + (fx * c3);
}

// The filtered visibility from the footprint's four rows in texel order, each a shadow_row.
inline real shadow_filter(real r0, real r1, real r2, real r3, real fy)
{
    return (((1.0f - fy) * r0) + r1 + r2 + (fy * r3)) / 9.0f;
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

// The catcher's shadow amount s: one minus the plane's irradiance luminance with occlusion over
// its luminance without. `indirect` is the environment's and the ambient lights' part with the
// derived light's visibility applied, `direct` the punctual lights' part with theirs, and `total`
// every part unoccluded. AO scales the indirect part, as it does on surfaces; without any light
// s is 1 - ao. It writes no radiance and a transmittance of 1 - s.
inline real ground_shadow(real ao, real indirect, real direct, real total)
{
    const mask lit = total > 0.0f;
    const real kept = select(lit, ((ao * indirect) + direct) / select(lit, total, 1.0f), ao);
    return 1.0f - kept;
}
