// FXAA: the quality algorithm of NVIDIA's FXAA 3.11 at preset 12 with its default tuning, on
// sRGB-encoded color. The backends fetch the lumas and walk the edge ends; these are the decisions
// and weights both evaluate. Neighbors are named as the image runs, north being the row above.

// The local contrast below which a pixel is left alone, as a share of its brightest neighbor's
// luma, and the floor that keeps dark regions from filtering.
static const sreal FXAA_EDGE_THRESHOLD = 0.166f;
static const sreal FXAA_EDGE_THRESHOLD_MIN = 0.0833f;
// How much of the subpixel blend applies.
static const sreal FXAA_SUBPIX = 0.75f;
// Preset 12's end search: five steps along the edge from the center, each this many pixels past
// the last.
static const sreal FXAA_STEP_0 = 1.0f;
static const sreal FXAA_STEP_1 = 1.5f;
static const sreal FXAA_STEP_2 = 2.0f;
static const sreal FXAA_STEP_3 = 4.0f;
static const sreal FXAA_STEP_4 = 12.0f;

// Lumas closer than this count as equal. An image of a few flat colors is full of exact ties: three
// texels of one color and one of another average to just the search's threshold. The backends round
// differently and would each take another side.
static const sreal FXAA_TIE = 1e-5f;

// Rec. 601 luma of encoded color, as FXAA 3.11 expects it.
inline real fxaa_luma(real r, real g, real b)
{
    return (0.299f * r) + (0.587f * g) + (0.114f * b);
}

// The luma range of the center and its four edge neighbors when it is high enough to filter, and 0
// when the pixel keeps its color: the threshold is never below FXAA_EDGE_THRESHOLD_MIN.
inline real fxaa_range(real m, real n, real s, real e, real w)
{
    const real high = max(max(n, w), max(e, max(s, m)));
    const real low = min(min(n, w), min(e, min(s, m)));
    const real range = high - low;
    const real floor_threshold = FXAA_EDGE_THRESHOLD_MIN;
    const real zero = 0.0f;
    return select(range < max(floor_threshold, high * FXAA_EDGE_THRESHOLD), zero, range);
}

// Which way the edge through the center runs: at least -FXAA_TIE for a horizontal edge (a span along
// x whose pair neighbor is north or south), below it for a vertical one. Each is the 3x3 block's
// second differences across that direction, the center row's counted twice.
inline real fxaa_orientation(real m, real n, real s, real e, real w, real nw, real ne, real sw, real se)
{
    const real horizontal =
        abs((-2.0f * w) + (nw + sw)) + ((abs((-2.0f * m) + (n + s)) * 2.0f) + abs((-2.0f * e) + (ne + se)));
    const real vertical =
        abs((-2.0f * s) + (sw + se)) + ((abs((-2.0f * m) + (w + e)) * 2.0f) + abs((-2.0f * n) + (nw + ne)));
    return horizontal - vertical;
}

// The subpixel blend for a center whose 3x3 block is lit unevenly without a long edge: the
// distance of the center from the block's weighted mean (edge neighbors twice, corners once) as a
// share of `range`, smoothed and squared.
inline real fxaa_subpixel(real m, real n, real s, real e, real w, real nw, real ne, real sw, real se, real range)
{
    const real mean = ((((n + s) + (w + e)) * 2.0f) + ((nw + sw) + (ne + se))) * (1.0f / 12.0f);
    const real c = saturate(abs(mean - m) / range);
    const real f = ((-2.0f * c) + 3.0f) * (c * c);
    return (f * f) * FXAA_SUBPIX;
}

// How far to move the center's sample toward its pair, in pixels. `dist_n` and `dist_p` are the
// pixel distances along the edge from the center to where each end search stopped; `end_n`,
// `end_p` and `center` are the lumas there and at the center, each less the mean of the center and
// pair lumas. The nearer end decides: an edge that crosses the mean there shifts the sample by
// up to half a pixel, more the nearer it is, and the subpixel blend sets the least shift.
inline real fxaa_offset(real dist_n, real dist_p, real end_n, real end_p, real center, real subpixel)
{
    const real one = 1.0f;
    const real zero = 0.0f;
    const real center_sign = select(center < 0.0f, one, zero);
    const real good_n = select(select(end_n < -FXAA_TIE, one, zero) != center_sign, one, zero);
    const real good_p = select(select(end_p < -FXAA_TIE, one, zero) != center_sign, one, zero);
    const real good = select(dist_n < dist_p, good_n, good_p);
    const real offset = (min(dist_n, dist_p) * (-1.0f / (dist_n + dist_p))) + 0.5f;
    return max(select(good > 0.5f, offset, zero), subpixel);
}
