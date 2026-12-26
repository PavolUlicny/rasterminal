// The diffuse lobe of a rough surface: the energy-preserving Oren-Nayar model of Portsmouth, Kutz and
// Hill ("EON: A Practical Energy-Preserving Rough Diffuse BRDF", 2024), which OpenPBR uses. At
// roughness 0 it is Lambert's. Needs brdf.slang and sh.slang before it.

// 1/2 - 2 / (3 pi) and 2/3 - 28 / (15 pi), the paper's constants. Of light from everywhere, facets seen
// at N.V reflect (1 + roughness G(N.V)) / (1 + roughness EON_C1) at the first bounce, and the mean of
// that over the hemisphere has EON_C2 in place of G.
static const sreal EON_C1 = 0.287793409f;
static const sreal EON_C2 = 0.0724882111f;

// The lobe at one color, roughness and view.
struct RoughDiffuse
{
    real3 once;     // the color of light that leaves at the first bounce, before its angle
    real3 again;    // and of light that several facets reflect
    real3 even;     // the share of light from everywhere that goes to the eye
    real roughness;
};

// The paper's G at a cosine, by its polynomial.
inline real eon_g(real cosine)
{
    const real m = 1.0f - cosine;
    return m * (0.0571085289f + (m * (0.491881867f + (m * (-0.332181442f + (m * 0.0714429953f))))));
}

inline RoughDiffuse rough_diffuse_of(real3 color, real roughness, real n_dot_v)
{
    const real scale = 1.0f / (1.0f + (EON_C1 * roughness));
    const real mean = scale * (1.0f + (EON_C2 * roughness));
    // HDR textures hold colors above 1, for which light that bounces on would never run out. It bounces on
    // as from white there, so that light of 1 everywhere still leaves as the color.
    const real3 capped = min(color, 1.0f);
    const real3 bounced = (color * capped * mean) / (1.0f - (capped * (1.0f - mean)));
    const real left = roughness * scale * (EON_C1 - eon_g(n_dot_v)); // for the later bounces
    RoughDiffuse d;
    d.once = color * scale;
    d.again = bounced * (left / (EON_C1 - EON_C2));
    d.even = (color * (1.0f - left)) + (bounced * left);
    d.roughness = roughness;
    return d;
}

// The color a light sees, in place of a Lambertian surface's.
inline real3 rough_diffuse_color(RoughDiffuse d, real n_dot_l, real n_dot_v, real l_dot_v)
{
    const real s = l_dot_v - (n_dot_l * n_dot_v);
    const real t = select(s > 0.0f, max(n_dot_l, n_dot_v), 1.0f);
    return (d.once * (1.0f + (d.roughness * (s / t)))) + (d.again * (EON_C1 - eon_g(n_dot_l)));
}

// Band 1 of the radiance along `a`, and band 2 as a bilinear form, which gives its radiance along a unit
// vector taken twice.
inline real3 sh_band1(Sh9 l, real3 a)
{
    return ((l.c1 * a.y) + (l.c2 * a.z) + (l.c3 * a.x)) * 0.488603f;
}
inline real3 sh_band2(Sh9 l, real3 a, real3 b)
{
    const real3 mixed = (l.c4 * ((a.x * b.y) + (a.y * b.x))) + (l.c5 * ((a.y * b.z) + (a.z * b.y))) +
                        (l.c7 * ((a.x * b.z) + (a.z * b.x)));
    return (mixed * 0.546274f) + (l.c6 * (0.315392f * ((3.0f * a.z * b.z) - dot(a, b)))) +
           (l.c8 * (0.546274f * ((a.x * b.x) - (a.y * b.y))));
}

// What the lobe's s / t adds to the irradiance per roughness: the integral of (s / t) N.L with the
// radiance over the hemisphere. In the frame of the unit `n` and the part of the unit `v` across it
// that integral is six functions of N.V. The two of odd order across `n` are exact, the others fits to
// within 0.002 that vanish at N.V = 1, as s does. The first is pi G, so light from everywhere gives
// exactly RoughDiffuse::even.
inline real3 rough_sh_irradiance(Sh9 radiance, real3 n, real3 v)
{
    const real c = clamp(dot(n, v), 0.0f, 1.0f);
    const real m = 1.0f - c;
    const real3 across = v - (n * c);
    const real along_n = m * (0.103125f + (m * (0.922156f + (m * (-1.072397f + (m * 0.321463f))))));
    const real along_nn = m * (0.044479f + (m * (0.22218f + (m * (-0.795599f + (m * 0.396021f))))));
    const real along_a = 1.4398966f + (c * (-0.78539816f + (c * c * 0.13089969f)));
    const real along_aa = 0.258992f + (c * (-0.32335f + (c * 0.084339f)));
    const real along_na = 1.2042772f + (c * c * (-0.52359878f + (c * c * 0.15707963f)));
    return (radiance.c0 * (0.282095f * PI * eon_g(c))) + (sh_band1(radiance, n) * along_n) +
           (sh_band1(radiance, across) * along_a) + (sh_band2(radiance, n, n) * along_nn) +
           (sh_band2(radiance, across, across) * along_aa) + (sh_band2(radiance, n, across) * along_na);
}

// The radiance the lobe sends to the eye under `irradiance`, with rough_sh_irradiance's `leaning` of the
// same light. The later bounces take the light as if it came from everywhere.
inline real3 rough_diffuse_radiance(RoughDiffuse d, real3 irradiance, real3 leaning)
{
    const real3 first = max(irradiance + (leaning * d.roughness), 0.0f);
    return ((d.once * first) + (d.again * (irradiance * (EON_C1 - EON_C2)))) *
           (1.0f / PI); // NOLINT(modernize-use-std-numbers)
}
