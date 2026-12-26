#if defined(RT_SHADE_LIGHTS_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_LIGHTS_H
#undef RT_SHADE_LIGHTS_H
#else
#define RT_SHADE_LIGHTS_H
#endif

// The frame's punctual lights as a point sees them.
// Needs: data/frame.h, data/scene.h, data/tile.h, src/frame/frame_desc.h, src/scene/types.h

#include "src/render/cpu/math/shared_math.h"    // IWYU pragma: export
#include "src/render/cpu/shade/shadow_lookup.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"           // IWYU pragma: export

namespace shading
{
    using simd::f32v;
    using simd::m32v;
    using wide::broadcast;
    using wide::real3;

    struct Lights
    {
        const ShadeLight *first;
        size_t count;
        [[nodiscard]] const ShadeLight *begin() const noexcept { return first; }
        [[nodiscard]] const ShadeLight *end() const noexcept { return first + count; }
    };

    // The lights that can reach a tile's surfaces.
    inline Lights lights_of(const FrameInputs &frame, const TileJob & /*tile*/) noexcept
    {
        return { frame.lights.lights, frame.lights.light_count };
    }

    // The unit direction toward a light that is not ambient, and its falloff there.
    struct Reach
    {
        real3 toward;
        f32v falloff;
    };

    inline Reach reach_of(const ShadeLight &light, const real3 &p) noexcept
    {
        const real3 travel = broadcast(light.direction);
        Reach out{ -travel, f32v(1.0f) };
        if (light.type == frame::LightType::Directional)
        {
            return out;
        }
        const real3 to_light = broadcast(light.position) - p;
        const f32v distance = wide::length(to_light);
        out.toward = to_light / simd::max(distance, f32v(1e-20f));
        out.falloff = light.has_attenuation ? wide::attenuation_falloff(distance, broadcast(light.attenuation))
                                            : wide::decay_falloff(distance, simd::u32v(light.decay));
        out.falloff = out.falloff * wide::range_window(distance, f32v(light.range));
        if (light.type == frame::LightType::Spot)
        {
            out.falloff = out.falloff *
                          wide::spot_cone(wide::dot(travel, -out.toward), f32v(light.cos_outer), f32v(light.cos_inner));
        }
        return out;
    }

    // The share of a light with a shadow map that arrives at `p`, whose normal before normal mapping
    // is `normal`. Lanes facing away are in their own shadow, unless light also comes through the
    // surface from behind (`both_sides`), and lanes the light does not reach take 0. `lifted` is
    // shadow_visibility's.
    inline f32v visibility(
        const FrameInputs &frame,
        const ShadeLight &light,
        const Reach &reach,
        const real3 &p,
        const real3 &normal,
        const f32v &facing,
        bool both_sides,
        const f32v *lifted
    ) noexcept
    {
        const ShadeShadowMap &map = frame.lights.shadow_maps[light.shadow_map];
        const m32v reached = reach.falloff > 0.0f;
        const m32v receives = both_sides ? reached : reached & (facing > 0.0f);
        if (!simd::any(receives))
        {
            return { 0.0f };
        }
        const real3 receiver = both_sides ? wide::select(facing < 0.0f, -normal, normal) : normal;
        const f32v toward = both_sides ? simd::abs(facing) : facing;
        return simd::select(
            receives, shadow_lookup::shadow_visibility(frame, map, p, receiver, toward, lifted), f32v(0.0f)
        );
    }
} // namespace shading

#endif
