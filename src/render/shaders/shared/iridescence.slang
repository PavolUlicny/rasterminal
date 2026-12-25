// KHR_materials_iridescence: a thin film between the surface and the air, whose two sides reflect light
// that interferes. The extension's model, from Belcour and Barla, "A Practical Extension to Microfacet
// Theory for the Modeling of Varying Iridescence" (2017), with three changes. It is evaluated once per pixel,
// at the angle at which the lobe's microfacets see the eye on average, and turned into the reflectance at
// normal incidence that gives the same through Schlick's Fresnel, so all lighting takes it as any other F0.
// The phase shifts, which differ per RGB channel, act on RGB, not on XYZ as in the extension's listing. And
// the interference fades out where the film has the base's own refraction index, where the listing keeps some.
// Needs brdf.slang and angles.slang before it.

struct Film
{
    // What interference makes of light that crossed the film once and twice more than what its upper side
    // reflects, in linear sRGB, before the phase shifts of the film's sides.
    real3 once;
    real3 twice;
    real ior;
    real outer; // the reflectance of the upper side
    // Schlick's Fresnel weights at the angle the film was evaluated at, outside and inside the film.
    real outside;
    real inside;
};

inline real3 film_rgb(real x, real y, real z)
{
    const real3 rgb = real3(
        (3.2404542f * x) - (1.5371385f * y) - (0.4985314f * z),
        (-0.9692660f * x) + (1.8760108f * y) + (0.0415560f * z),
        (0.0556434f * x) - (0.2040259f * y) + (1.0572252f * z));
    return rgb;
}

// `ior` is at least 1, `thickness` in nanometers, not negative. `n_dot_v` in [1e-4, 1].
inline Film film_of(real ior, real thickness, real roughness, real n_dot_v)
{
    Film film;
    // A fit of the lobe's mean V.H.
    const real v_dot_h = min(
        n_dot_v + (roughness * roughness * (1.92f - (1.25f * roughness)) * (1.0f - (1.31f * n_dot_v))), 1.0f);
    film.ior = ior;
    const real cosine = sqrt(max(1.0f - ((1.0f - (v_dot_h * v_dot_h)) / (ior * ior)), 0.0f));
    // Below 1: film_channel divides by what is left.
    film.outside = min(schlick_weight(v_dot_h), 0.9999f);
    film.inside = schlick_weight(cosine);
    const real f0 = f0_from_ior(ior);
    film.outer = f0 + ((1.0f - f0) * film.outside);

    // The optical path difference in micrometers. The limit is far past the last visible color, and keeps
    // the products below finite.
    const real path = min(2e-3f * ior * thickness, 1e6f) * cosine;
    // The fitted color matching curves in the frequency domain: X has two lobes, Y and Z one each.
    const real x0 = cosine_of_turns(1.6810f * path);
    const real x1 = cosine_of_turns(2.2399f * path);
    const real y = cosine_of_turns(1.7953f * path);
    const real z = cosine_of_turns(2.2084f * path);
    const real falloff = path * path * -0.0394784176f; // times -(2 pi)^2 / 1000
    const real fade_x0 = exp(4.3278f * falloff);
    const real fade_x1 = exp(4.5282f * falloff);
    const real fade_y = exp(9.3046f * falloff);
    const real fade_z = exp(6.6121f * falloff);
    film.once = film_rgb(
        (0.846618f * fade_x0 * x0) + (0.153868f * fade_x1 * x1), 1.000229f * fade_y * y, 1.001136f * fade_z * z);
    // Twice the path: the cosine of twice the angle, and the fourth power of the falloff.
    const real far_x0 = fade_x0 * fade_x0;
    const real far_x1 = fade_x1 * fade_x1;
    const real far_y = fade_y * fade_y;
    const real far_z = fade_z * fade_z;
    film.twice = film_rgb(
        (0.846618f * far_x0 * far_x0 * ((2.0f * x0 * x0) - 1.0f)) +
            (0.153868f * far_x1 * far_x1 * ((2.0f * x1 * x1) - 1.0f)),
        1.000229f * far_y * far_y * ((2.0f * y * y) - 1.0f), 1.001136f * far_z * far_z * ((2.0f * z * z) - 1.0f));
    return film;
}

// One channel of the film's F0 over a base of reflectance `f0`; `once` and `twice` are Film's.
inline real film_channel(Film film, real f0, real once, real twice)
{
    const real root = sqrt(clamp(f0, 0.0f, 0.9999f));
    const real base_ior = (1.0f + root) / (1.0f - root);
    const real ratio = (base_ior - film.ior) / (base_ior + film.ior);
    const real head_on = ratio * ratio;
    const real inner = head_on + ((1.0f - head_on) * film.inside);
    const real through = 1.0f - film.outer;
    const real both = min(film.outer * inner, 0.9999f);
    const real back = through * through * inner / (1.0f - both);
    const real amplitude = sqrt(both);
    // The phase shift is half a turn over a base denser than the film and a whole one over a thinner base.
    // Twice that is whole either way. The first fades between the two, as rounding would else choose one where
    // the film has the base's index.
    const real first = -once * clamp(ratio * 1e3f, -1.0f, 1.0f);
    const real reflected =
        film.outer + back + (2.0f * (back - through) * amplitude * (first + (amplitude * twice)));
    return saturate((reflected - film.outside) / (1.0f - film.outside));
}

// The F0 of a base of `f0` where the film covers the share `factor`.
inline real3 film_f0(Film film, real factor, real3 f0)
{
    const real3 covered = real3(
        film_channel(film, f0.x, film.once.x, film.twice.x), film_channel(film, f0.y, film.once.y, film.twice.y),
        film_channel(film, f0.z, film.once.z, film.twice.z));
    return lerp(f0, covered, factor);
}

// A dielectric's specular weight under the film, which reflects in full.
inline real film_weight(real factor, real specular_weight)
{
    return lerp(specular_weight, 1.0f, factor);
}

// The F0 that goes with it. The base under the film has the weighted `f0`, as KHR_materials_iridescence
// says for KHR_materials_specular.
inline real3 film_dielectric_f0(Film film, real factor, real3 f0, real specular_weight)
{
    const real weight = film_weight(factor, specular_weight);
    return film_f0(film, factor, f0 * specular_weight) / max(weight, 1e-6f);
}
