#pragma once

// The host-side values of the styles and views of PLAN 5.8, computed once so the CPU and GPU
// backends shade from the same floats. The per-pixel formulas are in
// src/render/shaders/shared/styles.slang.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"

#include <cstdint>

namespace render
{
    // The studio rig's unit directions toward its key, fill and rim lights in view space (x right,
    // y up, z toward the eye): the key above and left of the eye, the fill low on the right, the rim
    // behind the subject from above and right.
    inline constexpr vec3 STUDIO_KEY = { -0.5006513f, 0.6508467f, 0.5707424f };
    inline constexpr vec3 STUDIO_FILL = { 0.8143786f, -0.1526960f, 0.5598853f };
    inline constexpr vec3 STUDIO_RIM = { 0.2989703f, 0.3986271f, -0.8670139f };

    // The rig in the frame's camera-relative world space, where shading reads normals: the three
    // light directions and the view's up, which the hemispherical ambient term turns around.
    struct StudioRig
    {
        vec3 key;
        vec3 fill;
        vec3 rim;
        vec3 up;
    };
    [[nodiscard]] StudioRig studio_rig(const frame::View &view) noexcept;

    // The built-in matcap's side in texels: studio_terms seen along -z for matcap_normal at each
    // texel center, x weighing the albedo and y the specular radiance, with STUDIO_KEY,
    // STUDIO_FILL, STUDIO_RIM and up (0, 1, 0), read bilinearly with clamped edges at matcap_uv.
    inline constexpr uint32_t MATCAP_SIZE = 256;

    // The Solid style's neutral color: sRGB 0.8 gray as a linear albedo.
    inline constexpr vec3 SOLID_NEUTRAL = { 0.603827f, 0.603827f, 0.603827f };

    // The Solid style's random color of scene node `node`, a linear albedo: a hash of the index
    // picks the hue, at HSV saturation 0.55 and value 0.85 in sRGB, so neighboring nodes differ
    // and a node keeps its color across frames and runs.
    [[nodiscard]] vec3 node_color(uint32_t node) noexcept;
} // namespace render
