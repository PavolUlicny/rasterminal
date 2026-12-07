// Tone mappers (PLAN 5.9): linear scene radiance with exposure applied in, linear display color in
// [0, 1] out. Each follows its published source; its branches are written as select, and its
// matrix products as three dot calls with the matrix rows written out.

// Khronos PBR Neutral, from KhronosGroup/ToneMapping PBR_Neutral/pbrNeutral.glsl (main branch,
// fetched 2026-12-07). Below the compression start it subtracts the 0.04 Fresnel offset and
// otherwise leaves colors alone.
static const sreal NEUTRAL_START_COMPRESSION = 0.76f;
static const sreal NEUTRAL_DESATURATION = 0.15f;

inline real3 tonemap_khronos_neutral(real3 color)
{
    const real x = min(color.x, min(color.y, color.z));
    const real offset = select(x < 0.08f, x - (6.25f * x * x), 0.04f);
    const real3 c = color - offset;
    const real peak = max(c.x, max(c.y, c.z));
    const sreal d = 1.0f - NEUTRAL_START_COMPRESSION;
    const real new_peak = 1.0f - (d * d / (peak + d - NEUTRAL_START_COMPRESSION));
    const real g = 1.0f - (1.0f / ((NEUTRAL_DESATURATION * (peak - new_peak)) + 1.0f));
    const real3 compressed = lerp(c * (new_peak / peak), real3(new_peak, new_peak, new_peak), g);
    return select(peak < NEUTRAL_START_COMPRESSION, c, compressed);
}

// AgX as three.js formulates it (AgXToneMapping in
// src/renderers/shaders/ShaderChunk/tonemapping_pars_fragment.glsl.js, three.js 0.187.0): Filament's
// port of Troy Sobotka's AgX with Blender's Rec. 2020 inset and outset matrices, the sigmoid as
// a polynomial fit, and no look applied, which is AgX's default.
static const sreal AGX_MIN_EV = -12.47393f;
static const sreal AGX_MAX_EV = 4.026069f;

// three.js agxDefaultContrastApprox, a polynomial fit of the default AgX sigmoid on [0, 1].
inline real3 agx_contrast(real3 x)
{
    const real3 x2 = x * x;
    const real3 x4 = x2 * x2;
    return (15.5f * x4 * x2) - (40.14f * x4 * x) + (31.96f * x4) - (6.868f * x2 * x) + (0.4298f * x2) +
           (0.1191f * x) - 0.00232f;
}

inline real3 tonemap_agx(real3 color)
{
    // Linear sRGB to linear Rec. 2020, then the AgX inset.
    real3 c = real3(
        dot(real3(0.6274f, 0.3293f, 0.0433f), color),
        dot(real3(0.0691f, 0.9195f, 0.0113f), color),
        dot(real3(0.0164f, 0.0880f, 0.8956f), color));
    c = real3(
        dot(real3(0.856627153315983f, 0.0951212405381588f, 0.0482516061458583f), c),
        dot(real3(0.137318972929847f, 0.761241990602591f, 0.101439036467562f), c),
        dot(real3(0.11189821299995f, 0.0767994186031903f, 0.811302368396859f), c));
    c = max(c, 1e-10f);
    c = clamp((log2(c) - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV), 0.0f, 1.0f);
    c = agx_contrast(c);
    // The AgX outset, back to linear, then linear Rec. 2020 to linear sRGB.
    c = real3(
        dot(real3(1.1271005818144368f, -0.11060664309660323f, -0.016493938717834573f), c),
        dot(real3(-0.1413297634984383f, 1.157823702216272f, -0.016493938717834257f), c),
        dot(real3(-0.14132976349843826f, -0.11060664309660294f, 1.2519364065950405f), c));
    c = pow(max(c, 0.0f), 2.2f);
    c = real3(
        dot(real3(1.6605f, -0.5876f, -0.0728f), c),
        dot(real3(-0.1246f, 1.1329f, -0.0083f), c),
        dot(real3(-0.0182f, -0.1006f, 1.1187f), c));
    return clamp(c, 0.0f, 1.0f);
}

// Stephen Hill's fit of the ACES RRT and ODT, from BakingLab's ACES.hlsl (TheRealMJP/BakingLab,
// master branch, fetched 2026-12-07): sRGB to ACES AP1 with the RRT saturation, the fitted
// curve, then the ODT saturation back to sRGB.
inline real3 aces_rrt_odt_fit(real3 v)
{
    const real3 a = (v * (v + 0.0245786f)) - 0.000090537f;
    const real3 b = (v * ((0.983729f * v) + 0.4329510f)) + 0.238081f;
    return a / b;
}

inline real3 tonemap_aces(real3 color)
{
    real3 c = real3(
        dot(real3(0.59719f, 0.35458f, 0.04823f), color),
        dot(real3(0.07600f, 0.90834f, 0.01566f), color),
        dot(real3(0.02840f, 0.13383f, 0.83777f), color));
    c = aces_rrt_odt_fit(c);
    c = real3(
        dot(real3(1.60475f, -0.53108f, -0.07367f), c),
        dot(real3(-0.10208f, 1.10813f, -0.00605f), c),
        dot(real3(-0.00327f, -0.07276f, 1.07602f), c));
    return saturate(c);
}

// No tone mapping: clamped to the display range.
inline real3 tonemap_none(real3 color)
{
    return saturate(color);
}
