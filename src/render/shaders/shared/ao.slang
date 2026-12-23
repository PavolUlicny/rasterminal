// Ambient occlusion: the per-slice horizon integral of GTAO as Intel's XeGTAO 1.30 (MIT) evaluates
// it, with its default constants, without its temporal noise, depth mips, thin occluder heuristic
// or bent normals. The backends walk the slices and steps; these are the formulas both evaluate.
// Angles never pass through sin or cos: a horizon is carried as its cosine, and the integral
// expands cos(2h - n) with double-angle identities, so only the h term takes an arc cosine. Needs
// brdf.slang before it.

// XeGTAO's default effect radius scale against the world radius, which offsets the screen-space
// method's bias toward too little occlusion.
static const sreal AO_RADIUS_MULTIPLIER = 1.457f;
// The outer share of the effect radius over which a sample's weight falls to 0.
static const sreal AO_FALLOFF_RANGE = 0.615f;
// Steps closer than this many pixels to the center move out to it: the center pixel holds no
// occluder.
static const sreal AO_MIN_STEP_PIXELS = 1.3f;
// The effect radius ends at this many pixels, far past any image, so that every step converts to an
// integer.
static const sreal AO_MAX_RADIUS_PIXELS = 16777216.0f;
// The step distribution exponent: steps crowd toward the center, where small creases occlude.
static const sreal AO_STEP_POWER = 2.0f;
static const sreal AO_FINAL_POWER = 2.2f;
// No pixel turns fully black: a visible pixel sees some light.
static const sreal AO_MIN_VISIBILITY = 0.03f;
// The raw visibility is stored as a share of this, XeGTAO's packing scale: before the denoise it
// overshoots 1 on open surfaces, and the overshoot has to survive the store to average out.
static const sreal AO_TERM_SCALE = 1.5f;
// The denoiser's edge scale, XeGTAO's: a neighbor's weight falls from 1 at a quarter of this share
// of the center's view depth off the center's tangent plane to 0 at 1.25 times it.
static const sreal AO_EDGE_DEPTH = 0.011f;

// Arc cosine from [-1, 1] to [0, pi], Abramowitz and Stegun 4.4.45: sqrt(1 - |x|) times a cubic,
// within 6.8e-5 of acos. XeGTAO's first-order version (0.009 off) is not enough here: the slice
// integral below pairs h with exact cosines, so an error in h does not cancel. Inputs past 1 in
// magnitude clamp, as a horizon cosine from a rounded dot product can.
inline real ao_acos(real x)
{
    const real a = min(abs(x), 1.0f);
    const real r = sqrt(1.0f - a) * (1.5707288f + (a * (-0.2121144f + (a * (0.0742610f - (0.0187293f * a))))));
    return select(x >= 0.0f, r, PI - r);
}

// A sample's weight from its distance to the center and the effect radius (the world radius times
// AO_RADIUS_MULTIPLIER): 1 out to the falloff, then linear to 0 at the radius.
inline real ao_falloff(real distance, real effect_radius)
{
    return saturate((effect_radius - distance) / (AO_FALLOFF_RANGE * effect_radius));
}

// A side's horizon cosine after one sample: the sample's cosine pulled toward the side's lowest
// horizon `low` by its falloff weight, kept when higher than the horizon so far.
inline real ao_horizon(real current, real low, real sample_cos, real weight)
{
    return max(current, lerp(low, sample_cos, weight));
}

// How far along the slice step `step` of `steps` samples, as a share of the screen radius:
// jittered by the pixel's sample noise and an R1 sequence over slice and step, squared toward
// the center, plus `min_share`, AO_MIN_STEP_PIXELS over the screen radius.
inline real ao_step_share(real step, real steps, real slice, real noise, real min_share)
{
    const real jitter = frac(noise + ((slice + (step * steps)) * 0.6180339887f));
    const real t = (step + jitter) / steps;
    return (t * t) + min_share;
}

// One slice's visibility from the projected normal's angle n to the view vector (as cos_n and its
// signed sin_n), the projected normal's length and the slice's two horizon cosines (side 0 along
// the slice direction, side 1 against it): XeGTAO's arc integrals
// (cos n + 2 h sin n - cos(2h - n)) / 4 for h1 = acos(c0) and h0 = -acos(c1), times the length
// nudged 5% toward 1 as XeGTAO does against over-darkening on steep slopes. An open slice is not
// 1: before the nudge, the mean of open slices over every direction is.
inline real ao_slice(real cos_n, real sin_n, real projected_length, real horizon_cos0, real horizon_cos1)
{
    const real s1 = sqrt(max((1.0f - horizon_cos0) * (1.0f + horizon_cos0), 0.0f));
    const real s0 = -sqrt(max((1.0f - horizon_cos1) * (1.0f + horizon_cos1), 0.0f));
    const real h1 = ao_acos(horizon_cos0);
    const real h0 = -ao_acos(horizon_cos1);
    const real cos_2h1 = (2.0f * horizon_cos0 * horizon_cos0) - 1.0f;
    const real sin_2h1 = 2.0f * s1 * horizon_cos0;
    const real cos_2h0 = (2.0f * horizon_cos1 * horizon_cos1) - 1.0f;
    const real sin_2h0 = 2.0f * s0 * horizon_cos1;
    const real arc1 = cos_n + (2.0f * h1 * sin_n) - ((cos_2h1 * cos_n) + (sin_2h1 * sin_n));
    const real arc0 = cos_n + (2.0f * h0 * sin_n) - ((cos_2h0 * cos_n) + (sin_2h0 * sin_n));
    return lerp(projected_length, 1.0f, 0.05f) * (arc0 + arc1) * 0.25f;
}

// The pixel's visibility from the sum of its slices' visibilities: their mean, with XeGTAO's fade
// toward half visible for screen radii under 10 pixels, raised to AO_FINAL_POWER, at least
// AO_MIN_VISIBILITY.
inline real ao_visibility(real slice_sum, real slices, real screen_radius)
{
    const real faded = slice_sum + (saturate((10.0f - screen_radius) / 100.0f) * 0.5f);
    return max(pow(max(faded / slices, 0.0f), AO_FINAL_POWER), AO_MIN_VISIBILITY);
}

// The denoiser's weight for a neighbor from its distance to the center pixel's tangent plane and
// the center's view depth.
inline real ao_edge_weight(real plane_distance, real center_depth)
{
    return saturate(1.25f - (abs(plane_distance) / (AO_EDGE_DEPTH * center_depth)));
}

// The normal prepass stores a unit normal as two 16-bit signed integers: its octahedral
// coordinates, which the backends multiply by 32767 and convert to integers exactly, since this
// rounds them to that grid. Values are in [-1, 1]; a normal with z below 0 folds into the outer
// triangles, and 0 counts as positive there. A vector that could not be normalized, whose
// components may be NaN, encodes as the normal toward the eye.
inline real2 ao_oct_encode(real3 n)
{
    const real one = 1.0f;
    const real sum = (abs(n.x) + abs(n.y)) + abs(n.z);
    const real inv = one / sum;
    const real px = n.x * inv;
    const real py = n.y * inv;
    const real fx = (one - abs(py)) * select(px >= 0.0f, one, -one);
    const real fy = (one - abs(px)) * select(py >= 0.0f, one, -one);
    const real ox = select(n.z < 0.0f, fx, px);
    const real oy = select(n.z < 0.0f, fy, py);
    const real gx = floor((ox * 32767.0f) + 0.5f) / 32767.0f;
    const real gy = floor((oy * 32767.0f) + 0.5f) / 32767.0f;
    // A unit vector's sum is 1 to sqrt(3).
    const mask is_unit = select(sum < 2.0f, sum, 0.0f) > 0.5f;
    const real2 grid = real2(select(is_unit, gx, 0.0f), select(is_unit, gy, 0.0f));
    return grid;
}

// The unit normal of octahedral coordinates from ao_oct_encode.
inline real3 ao_oct_decode(real2 p)
{
    const real one = 1.0f;
    const real z = (one - abs(p.x)) - abs(p.y);
    const real t = max(-z, 0.0f);
    const real x = p.x + select(p.x >= 0.0f, -t, t);
    const real y = p.y + select(p.y >= 0.0f, -t, t);
    const real inv = one / sqrt(((x * x) + (y * y)) + (z * z));
    const real3 n = real3(x * inv, y * inv, z * inv);
    return n;
}
