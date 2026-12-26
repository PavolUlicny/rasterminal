#pragma once

// Shadow caster choice and shadow map fitting: pure functions of the lights, the scene bounds and
// the shadow anchor, which is the bounds' center. Positions here are world space relative to the
// anchor, in double, so a map depends on neither the eye nor float rounding of camera-relative
// values.

#include "src/frame/frame_desc.h"
#include "src/math/dlinalg.h"
#include "src/prep/prepared_scene.h"

#include <cstdint>
#include <numbers>
#include <span>

namespace frame
{
    inline constexpr uint32_t MAX_SHADOW_CASTERS = 4;
    inline constexpr uint32_t ORTHOGRAPHIC_MAP_SIZE = 2048;
    inline constexpr uint32_t PERSPECTIVE_MAP_SIZE = 1024;
    inline constexpr uint32_t CUBE_FACE_SIZE = 512;
    // Spots with a wider outer cone take a cube map.
    inline constexpr double MAX_PERSPECTIVE_CONE = std::numbers::pi / 3.0;

    // Texels ShadowMap::lift moves a caster by. A receiver's bias, normal offset and filter reach up to that
    // far past a surface it touches.
    inline constexpr double SHADOW_LIFT = 7.0;

    // Where a light sits for its shadow map.
    struct ShadowLight
    {
        LightType type = LightType::Directional;
        dvec3 position;                    // relative to the anchor; unused for directional lights
        dvec3 direction{ 0.0, 0.0, -1.0 }; // unit, the way the light travels
        double outer_cone = 0.0;           // spots, radians from the axis
    };

    // The light's luminance at the anchor: Rec. 709 luminance of its radiance times its falloff
    // and spot cone there, by the rules the shaders apply (src/render/shaders/shared/lights.slang);
    // the luminance of the radiance alone for a directional light. `placed` gives the position
    // and direction, `light` everything else.
    [[nodiscard]] double caster_contribution(const Light &light, const ShadowLight &placed);

    // Sorts `candidates`, indices into both spans, by caster_contribution from the brightest, ties
    // to the lower index.
    void
    rank_casters(std::span<const Light> lights, std::span<const ShadowLight> placed, std::span<uint32_t> candidates);

    // The map for `light` fitted to `bounds` (ShadowMap states the conventions): orthographic for
    // a directional light, perspective for a spot up to MAX_PERSPECTIVE_CONE, a cube otherwise.
    // ShadowMap::light is left NONE. `lifted` says that a draw has CasterFaces other than Both, for which an
    // orthographic map reaches ShadowMap::lift nearer the light.
    [[nodiscard]] ShadowMap
    fit_shadow_map(const ShadowLight &light, const prep::WorldBounds &bounds, bool lifted = false);

    // For a draw with CasterFaces other than Both, whether the faces that cast wind clockwise in a map of
    // `kind`.
    [[nodiscard]] constexpr bool casters_clockwise(const Draw &draw, ShadowMapKind kind) noexcept
    {
        return ((draw.casters == CasterFaces::Backs) != draw.flip_winding) != (kind == ShadowMapKind::Cube);
    }

    // Whether the two render the same depth: kind, size and the bits of the matrices in use.
    // ShadowMap::light does not count.
    [[nodiscard]] bool same_shadow_map(const ShadowMap &a, const ShadowMap &b);
} // namespace frame
