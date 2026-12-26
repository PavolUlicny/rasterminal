#if defined(RT_SHADE_GROUND_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_GROUND_H
#undef RT_SHADE_GROUND_H
#else
#define RT_SHADE_GROUND_H
#endif

// What a tile's color planes hold where no surface is shaded: nothing over the background, or the
// ground catcher, which only darkens it. GROUND_INSTANCE is no index into the instances, and the
// catcher has no material, so no batch holds its pixels.
// Needs: data/frame.h, data/scene.h, data/tile.h, src/frame/frame_desc.h, src/math/linalg.h,
// Needs: src/scene/types.h

#include "src/render/cpu/shade/batch.h"         // IWYU pragma: export
#include "src/render/cpu/shade/lights.h"        // IWYU pragma: export
#include "src/render/cpu/shade/materials.h"     // IWYU pragma: export
#include "src/render/cpu/shade/shadow_lookup.h" // IWYU pragma: export
#include "src/render/cpu/texture/environment.h" // IWYU pragma: export

namespace shading
{
    // The catcher's transmittance 1 - s at `batch`: every light and the environment weigh in with
    // the luminance of their irradiance on the plane, and ambient occlusion darkens the indirect
    // share.
    inline f32v ground_transmittance(const FrameInputs &frame, const TileJob &tile, const Batch &batch) noexcept
    {
        const LightPart &lights = frame.lights;
        const ShadeInstance &ground = *lights.ground;
        float edge[2][3][3];
        reconstruct::clip_edges(ground, ground.indices, edge[0]);
        reconstruct::clip_edges(ground, ground.indices + 3, edge[1]);
        const m32v second = simd::loadu(batch.primitive) == u32v(1);
        f32v cx[3];
        f32v cy[3];
        f32v c[3];
        real3 corner[3];
        for (size_t k = 0; k < 3; ++k)
        {
            cx[k] = simd::select(second, f32v(edge[1][k][0]), f32v(edge[0][k][0]));
            cy[k] = simd::select(second, f32v(edge[1][k][1]), f32v(edge[0][k][1]));
            c[k] = simd::select(second, f32v(edge[1][k][2]), f32v(edge[0][k][2]));
            const vec3 &a = ground.positions[ground.indices[k]];
            const vec3 &b = ground.positions[ground.indices[3 + k]];
            corner[k] = wide::select(second, real3(b.x, b.y, b.z), real3(a.x, a.y, a.z));
        }
        const Barycentrics bary =
            reconstruct::barycentrics(cx, cy, c, batch.px, batch.py, frame.view.ndc_x, frame.view.ndc_y);
        const real3 p = (corner[0] * bary.b[0]) + (corner[1] * bary.b[1]) + (corner[2] * bary.b[2]);
        const real3 up(0.0f, 1.0f, 0.0f);
        f32v indirect(0.0f);
        f32v direct(0.0f);
        f32v total(0.0f);
        if (lights.environment != nullptr)
        {
            const real3 turned = environment::rotate(lights.environment_rows, up);
            const f32v intensity(lights.environment_intensity);
            const auto weight_of = [&](const float(&sh)[9][3]) SIMD_LAMBDA
            { return wide::ground_weight(wide::sh_irradiance(environment::sh9(sh), turned)) * intensity; };
            const f32v full = weight_of(lights.environment->sh);
            indirect = full;
            total = full;
            if (lights.derived_map != scene::NONE)
            {
                const ShadeShadowMap &map = lights.shadow_maps[lights.derived_map];
                const f32v ambient = weight_of(lights.environment->ambient);
                const f32v facing(-map.travel[1]);
                indirect =
                    ambient + ((full - ambient) * shadow_lookup::shadow_visibility(frame, map, p, up, facing, nullptr));
            }
        }
        for (const ShadeLight &light : lights_of(frame, tile))
        {
            if (light.type == frame::LightType::Ambient)
            {
                // Shading lights the diffuse albedo by an ambient light's radiance itself, as a
                // Lambertian surface is lit by PI times that irradiance.
                const f32v weight = wide::ground_weight(broadcast(light.radiance) * wide::PI);
                indirect = indirect + weight;
                total = total + weight;
                continue;
            }
            const Reach reach = reach_of(light, p);
            const f32v facing = reach.toward.y;
            const f32v weight =
                wide::ground_weight(broadcast(light.radiance) * (reach.falloff * simd::max(facing, f32v(0.0f))));
            if (!simd::any(weight != 0.0f))
            {
                continue;
            }
            f32v visible(1.0f);
            if (light.shadow_map != scene::NONE)
            {
                const ShadeShadowMap &map = lights.shadow_maps[light.shadow_map];
                visible = shadow_lookup::shadow_visibility(frame, map, p, up, facing, nullptr);
            }
            direct = direct + (weight * visible);
            total = total + weight;
        }
        return 1.0f - wide::ground_shadow(visibility_of(batch), indirect, direct, total);
    }

    // Gives the tile's pixels the radiance 0 and their transmittance: 1 without geometry, 0 for the
    // surfaces the caller shades next, and the catcher's. composite_tile does not read a vector
    // without geometry, which this leaves alone.
    inline void clear_rows(const FrameInputs &frame, const TileJob &tile, const TilePlanes &planes) noexcept
    {
        for_pixels(
            frame, tile,
            [&](const Pixels &at) SIMD_LAMBDA
            {
                if (at.covered == 0)
                {
                    return;
                }
                f32v t = simd::select(simd::lanes_of(at.covered), f32v(0.0f), f32v(1.0f));
                if (at.ground != 0)
                {
                    BatchIds ids;
                    const Batch batch = batch_of(frame, tile, at, at.ground, ids);
                    t = simd::select(simd::lanes_of(at.ground), ground_transmittance(frame, tile, batch), t);
                }
                simd::storeu(planes[Plane::Red] + at.offset, f32v(0.0f));
                simd::storeu(planes[Plane::Green] + at.offset, f32v(0.0f));
                simd::storeu(planes[Plane::Blue] + at.offset, f32v(0.0f));
                simd::storeu(planes[Plane::TransmittanceR] + at.offset, t);
            }
        );
    }
} // namespace shading

#endif
