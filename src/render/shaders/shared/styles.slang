// The Solid style's lighting, the inspection views' colors and the coverage of edges and lines
// (PLAN 5.8). Needs srgb.slang and brdf.slang before it.

// The studio rig (PLAN 5.8.1): white directional key, fill and rim lights fixed in view space
// (render::STUDIO_KEY, STUDIO_FILL and STUDIO_RIM hold the directions toward them) and a
// hemispherical ambient term around the view's up, on a dielectric of roughness 0.5 and ior 1.5.
// The key alone lights a neutral surface facing both it and the eye to about its own albedo.
static const sreal STUDIO_KEY_RADIANCE = 2.7f;
static const sreal STUDIO_FILL_RADIANCE = 0.75f;
static const sreal STUDIO_RIM_RADIANCE = 1.4f;
static const sreal STUDIO_SKY = 0.2f;
static const sreal STUDIO_GROUND = 0.06f;
static const sreal STUDIO_ALPHA = 0.25f;
static const sreal STUDIO_F0 = 0.04f;

// The back-face highlight (PLAN 5.8.2): sRGB #d04080 as a linear display value, at 60% coverage.
static const sreal BACK_FACE_TINT_R = 0.630757f;
static const sreal BACK_FACE_TINT_G = 0.0512695f;
static const sreal BACK_FACE_TINT_B = 0.215861f;
static const sreal BACK_FACE_COVERAGE = 0.6f;

// The light of radiance `radiance` arriving along unit `l` that the rig's dielectric reflects
// toward unit `v` at unit normal `n`: x is the weight of the albedo (Lambert diffuse less what the
// Fresnel term reflects) and y the specular radiance, which the albedo does not tint.
inline real2 studio_light(real3 n, real3 v, real3 l, real radiance)
{
    const real n_dot_l = saturate(dot(n, l));
    const real n_dot_v = clamp(dot(n, v), 1e-4f, 1.0f);
    // l + v is 0 only for light from straight behind the eye's direction, where n_dot_l or n_dot_v
    // is 0 and the bound only keeps the result finite.
    const real3 sum = l + v;
    const real3 h = sum * rsqrt(max(dot(sum, sum), 1e-30f));
    const real n_dot_h = saturate(dot(n, h));
    const real v_dot_h = saturate(dot(v, h));
    const real fresnel = STUDIO_F0 + ((1.0f - STUDIO_F0) * schlick_weight(v_dot_h));
    const real specular =
        ggx_distribution(n_dot_h, STUDIO_ALPHA) * smith_visibility(n_dot_l, n_dot_v, STUDIO_ALPHA) * fresnel;
    const real lit = n_dot_l * radiance;
    // NOLINTNEXTLINE(modernize-use-std-numbers)
    const real2 terms = real2((1.0f - fresnel) * (1.0f / PI) * lit, specular * lit);
    return terms;
}

// The whole rig at unit normal `n` seen along unit `v`, with the directions toward the key, fill
// and rim lights and the view's up in the same space as `n`: x weighs the albedo and y adds
// specular radiance, so the Solid color is albedo x + y. Ambient visibility `ao` darkens the
// hemispherical term only.
inline real2 studio_terms(real3 n, real3 v, real3 key, real3 fill, real3 rim, real3 up, real ao)
{
    const real2 k = studio_light(n, v, key, STUDIO_KEY_RADIANCE);
    const real2 f = studio_light(n, v, fill, STUDIO_FILL_RADIANCE);
    const real2 r = studio_light(n, v, rim, STUDIO_RIM_RADIANCE);
    const real t = 0.5f + (0.5f * dot(n, up));
    const real ambient = (STUDIO_GROUND + ((STUDIO_SKY - STUDIO_GROUND) * t)) * ao;
    const real2 terms = real2(k.x + f.x + r.x + ambient, k.y + f.y + r.y);
    return terms;
}

// The view-space normal a matcap texel shows (PLAN 5.8.1), from its center (u, v) in [0, 1] with v
// down: the front of a unit sphere seen along -z, and outside the disc the normal at the nearest
// point of its rim, so bilinear reads along the rim stay on the sphere's values.
inline real3 matcap_normal(real u, real v)
{
    const real x = (2.0f * u) - 1.0f;
    const real y = 1.0f - (2.0f * v);
    const real r2 = (x * x) + (y * y);
    const real scale = select(r2 > 1.0f, rsqrt(max(r2, 1e-30f)), 1.0f);
    const real3 n = real3(x * scale, y * scale, sqrt(max(1.0f - r2, 0.0f)));
    return n;
}

// Where a matcap is read for unit view-space normal `n`: matcap_normal's inverse on the front
// hemisphere. A normal turned away from the eye reads the front texel with the same x and y.
inline real2 matcap_uv(real3 n)
{
    const real2 uv = real2(0.5f + (0.5f * n.x), 0.5f - (0.5f * n.y));
    return uv;
}

// The UV checker view (PLAN 5.8.2) at (u, v) on UV set 0, whose pixel footprint spans (wu, wv) in
// UV units: 8 by 8 cells per unit square, box-filtered over the footprint with Inigo Quilez's
// analytic form, so distant cells fade to their mean instead of aliasing. The light cells carry a
// gradient over the unit square, blue at (0, 0), red at (1, 0), cyan at (0, 1) and yellow at
// (1, 1); dark cells are 30% of it, and the cell at (0, 0) is light. Linear display value.
inline real3 uv_checker_color(real u, real v, real wu, real wv)
{
    // The position within the pattern's period of two cells, exact for any float UV: the filter
    // subtracts nearby values and divides by the footprint, so it needs every bit near zero.
    const real x = frac(u * 4.0f) * 2.0f;
    const real y = frac(v * 4.0f) * 2.0f;
    const real fx = max(wu * 8.0f, 1e-3f);
    const real fy = max(wv * 8.0f, 1e-3f);
    const real ix = (2.0f * (abs(frac((x - (0.5f * fx)) * 0.5f) - 0.5f) - abs(frac((x + (0.5f * fx)) * 0.5f) - 0.5f))) / fx;
    const real iy = (2.0f * (abs(frac((y - (0.5f * fy)) * 0.5f) - 0.5f) - abs(frac((y + (0.5f * fy)) * 0.5f) - 0.5f))) / fy;
    const real dark = 0.5f - (0.5f * ix * iy);
    const real shade = 1.0f - (0.7f * dark);
    const real gu = frac(u);
    const real gv = frac(v);
    const real r = (0.25f + (0.75f * gu)) * shade;
    const real g = (0.25f + (0.75f * gv)) * shade;
    const real b = (0.25f + (0.75f * (1.0f - gu))) * shade;
    const real3 color = real3(srgb_decode(r), srgb_decode(g), srgb_decode(b));
    return color;
}

// The normals view (PLAN 5.8.2): unit world-space normal `n` as the linear display value whose
// sRGB encoding is 0.5 n + 0.5, so the output's codes read as a normal map's.
inline real3 normal_view_color(real3 n)
{
    const real3 color = real3(srgb_decode(saturate((0.5f * n.x) + 0.5f)), srgb_decode(saturate((0.5f * n.y) + 0.5f)),
                              srgb_decode(saturate((0.5f * n.z) + 0.5f)));
    return color;
}

// The distance in render pixels from a pixel center to the edge where barycentric `b` is 0, from
// b and its screen derivatives: exact for the screen-linear part, which is all that matters within
// a line width of the edge.
inline real edge_distance(real b, real dbdx, real dbdy)
{
    return max(b, 0.0f) * rsqrt(max((dbdx * dbdx) + (dbdy * dbdy), 1e-30f));
}

// The coverage of a pixel whose center lies `distance` render pixels from a line `half_width`
// pixels either side of its axis, antialiased over one pixel.
inline real line_coverage(real distance, real half_width)
{
    return saturate(half_width + 0.5f - distance);
}
