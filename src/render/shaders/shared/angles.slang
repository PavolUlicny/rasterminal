// Trigonometry, written out because GPUs may give their own functions errors of 1e-3 and more.

// sin(pi x) for x in [-0.5, 0.5], within 2e-7: an odd polynomial of degree 9 fitted to the least relative
// error.
inline real sine_of_half_turns(real x)
{
    const real z = x * x;
    real p = 0.07756037718f;
    p = (p * z) - 0.5982421214f;
    p = (p * z) + 2.5500697255f;
    p = (p * z) - 5.1677096847f;
    p = (p * z) + 3.1415926368f; // NOLINT(modernize-use-std-numbers)
    return p * x;
}

// cos(2 pi x), as 1 - 2 sin^2(pi x).
inline real cosine_of_turns(real x)
{
    const real s = sine_of_half_turns(x - floor(x + 0.5f));
    return 1.0f - (2.0f * s * s);
}

// atan2(y, x) in [-pi, pi]. The ratio of the smaller to the larger magnitude, in [0, 1], goes
// through Cephes atanf (Stephen L. Moshier, Cephes Math Library 2.2): a reduction by tan(pi / 8)
// and a degree-9 odd polynomial, 1.9e-7 peak relative error. arc_tangent2(0, 0) is 0.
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
