// Punctual light attenuation and spot cones (PLAN 5.4.4). Distances are in world units.

// The smooth window of KHR_lights_punctual's recommendation, clamp(1 - (distance / range)^4, 0, 1),
// and 1 for range <= 0, which the backends pass for an unbounded light. The ratio is capped at 1
// before the fourth power, which changes no result and keeps it finite.
inline real range_window(real distance, real range)
{
    const mask bounded = range > 0.0f;
    const real t = min(distance / select(bounded, range, 1.0f), 1.0f);
    const real t2 = t * t;
    return select(bounded, saturate(1.0f - (t2 * t2)), 1.0f);
}

// 1 / d^k for scene::LightDecay as its enum numbers it: none (0) k = 0, linear (1) k = 1,
// quadratic (2) k = 2, cubic (3) k = 3. The distance is at least 1e-4.
inline real decay_falloff(real distance, uvec decay)
{
    const real d = max(distance, 1e-4f);
    const real power = select(decay == 1u, d, select(decay == 2u, d * d, select(decay == 3u, d * d * d, 1.0f)));
    return 1.0f / power;
}

// 1 / (c + l d + q d^2) from a file's constant, linear and quadratic terms, the denominator at
// least 1e-4.
inline real attenuation_falloff(real distance, real3 attenuation)
{
    const real denominator =
        attenuation.x + (attenuation.y * distance) + (attenuation.z * distance * distance);
    return 1.0f / max(denominator, 1e-4f);
}

// The squared linear ramp of KHR_lights_punctual's recommendation and the Khronos glTF Sample
// Viewer, t^2 with t = saturate((cos_angle - cos_outer) / (cos_inner - cos_outer)). Equal cones,
// where the ramp would divide by zero, become a step: 1 strictly inside the outer cone.
inline real spot_cone(real cos_angle, real cos_outer, real cos_inner)
{
    const real width = cos_inner - cos_outer;
    const mask ramped = width > 0.0f;
    const real t = saturate((cos_angle - cos_outer) / select(ramped, width, 1.0f));
    const real ramp = t * t;
    return select(ramped, ramp, select(cos_angle > cos_outer, 1.0f, 0.0f));
}
