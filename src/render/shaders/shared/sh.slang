// Diffuse irradiance from order-2 spherical harmonics (PLAN 5.4.3 and 6.4), in prep's convention
// (src/prep/spherical_harmonics.h). Needs brdf.slang before it.

// Radiance coefficients as prep stores them: real SH without the Condon-Shortley phase, in the
// order Y00, Y1-1 (y), Y10 (z), Y11 (x), Y2-2 (xy), Y2-1 (yz), Y20, Y21 (xz), Y22 (x^2 - y^2).
struct Sh9
{
    real3 c0;
    real3 c1;
    real3 c2;
    real3 c3;
    real3 c4;
    real3 c5;
    real3 c6;
    real3 c7;
    real3 c8;
};

// The irradiance E at the unit normal `n`: each coefficient times its band's clamped-cosine
// factor (prep COSINE_LOBE) times the basis function at `n` (prep sh_basis), summed in prep's
// order. Order-2 SH ring below zero opposite bright sources; the result is clamped at 0.
// cppcheck-suppress passedByValue -- Slang has no references, and the call inlines.
inline real3 sh_irradiance(Sh9 radiance, real3 n)
{
    const sreal band1 = 2.0f * PI / 3.0f;
    const sreal band2 = PI / 4.0f;
    real3 e = (radiance.c0 * PI) * 0.282095f;
    e = e + ((radiance.c1 * band1) * (0.488603f * n.y));
    e = e + ((radiance.c2 * band1) * (0.488603f * n.z));
    e = e + ((radiance.c3 * band1) * (0.488603f * n.x));
    e = e + ((radiance.c4 * band2) * (1.092548f * n.x * n.y));
    e = e + ((radiance.c5 * band2) * (1.092548f * n.y * n.z));
    e = e + ((radiance.c6 * band2) * (0.315392f * ((3.0f * n.z * n.z) - 1.0f)));
    e = e + ((radiance.c7 * band2) * (1.092548f * n.x * n.z));
    e = e + ((radiance.c8 * band2) * (0.546274f * ((n.x * n.x) - (n.y * n.y))));
    return max(e, 0.0f);
}
