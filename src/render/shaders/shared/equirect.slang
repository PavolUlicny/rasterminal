// The equirectangular environment along a ray: where it samples the image and at which mip level.

// atan2(y, x) in [-pi, pi]. The ratio of the smaller to the larger magnitude, in [0, 1], goes
// through Cephes atanf (Stephen L. Moshier, Cephes Math Library 2.2): a reduction by tan(pi / 8)
// and a degree-9 odd polynomial, 1.9e-7 peak relative error. arc_tangent2(0, 0) is 0. Written out
// because GPUs may give atan2 an error of several texels.
inline real arc_tangent2(real y, real x)
{
    const sreal pi = 3.14159265358979f; // NOLINT(modernize-use-std-numbers)
    const real ax = abs(x);
    const real ay = abs(y);
    const real most = max(ax, ay);
    const real least = min(ax, ay);
    const mask nonzero = most > 0.0f;
    const real a = select(nonzero, least / select(nonzero, most, 1.0f), 0.0f);
    // Above tan(pi / 8) the argument becomes (a - 1) / (a + 1) and pi / 4 is added back.
    const mask reduced = a > 0.4142135623730950f;
    const real r = select(reduced, (a - 1.0f) / (a + 1.0f), a);
    const real z = r * r;
    real p = 0.0805374449538f;
    p = (p * z) - 0.138776856032f;
    p = (p * z) + 0.199777106478f;
    p = (p * z) - 0.333329491539f;
    real angle = (p * z * r) + r;
    angle = select(reduced, angle + (0.25f * pi), angle);
    angle = select(ay > ax, (0.5f * pi) - angle, angle);
    angle = select(x < 0.0f, pi - angle, angle);
    return select(y < 0.0f, -angle, angle);
}

// prep::equirect_uv for a direction of any nonzero length: u from the azimuth, and v from the polar
// angle written as the arc tangent of the horizontal length and y, which is acos(y / |d|) without
// normalizing and without acos's loss of precision near the poles, a texel of a 16K image. u and v
// are within 2e-7 of the double results, 0.004 texels there.
inline real2 equirect_uv(real3 d)
{
    const sreal inverse_pi = 0.318309886183791f; // NOLINT(modernize-use-std-numbers)
    const real horizontal = sqrt((d.x * d.x) + (d.z * d.z));
    const real2 uv = real2(
        0.5f + (arc_tangent2(d.z, d.x) * (0.5f * inverse_pi)), arc_tangent2(horizontal, d.y) * inverse_pi);
    return uv;
}

// The mip level whose texels match the solid angle of the pixel that `ray` goes through, unclamped.
// `center` is render::Background::equirect_level. That angle falls with the cube of the ray's
// length, and a level's texels grow by 4 in area.
inline real equirect_level(real3 ray, real center)
{
    return center - (0.75f * log2((ray.x * ray.x) + (ray.y * ray.y) + (ray.z * ray.z)));
}
