#if defined(RT_SHADE_LIGHTING_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_LIGHTING_H
#undef RT_SHADE_LIGHTING_H
#else
#define RT_SHADE_LIGHTING_H
#endif

// The light a surface sends to the eye: what the punctual lights and the environment reflect off the
// core lobes, with the layers' hooks around them.
// Needs: data/frame.h, data/scene.h, src/frame/frame_desc.h, src/prep/environment.h, src/scene/types.h

#include "src/render/cpu/shade/layers.h"        // IWYU pragma: export
#include "src/render/cpu/shade/lights.h"        // IWYU pragma: export
#include "src/render/cpu/shade/materials.h"     // IWYU pragma: export
#include "src/render/cpu/shade/shadow_lookup.h" // IWYU pragma: export
#include "src/render/cpu/texture/environment.h" // IWYU pragma: export

namespace shading
{
    inline f32v n_dot_v_of(const LayerInputs &in, const Surface &s) noexcept
    {
        return wide::clamp(wide::dot(s.normal, in.hit.toward_eye), 1e-4f, 1.0f);
    }

    // Without the specular layer compiled in, the three channels of F0 are one value to the compiler too,
    // and it computes one.
    template <uint32_t Compiled> Dielectric dielectric_of(const Surface &s, const SurfaceLayers &layers) noexcept
    {
        return (Compiled & SPECULAR_LAYER) != 0 ? layers.dielectric : plain_dielectric(s);
    }

    inline real3 diffuse_albedo(const LayerInputs &in, const Surface &s) noexcept
    {
        return in.batch.program->specular_glossiness ? wide::specular_glossiness_diffuse(s.base_color, s.f0)
                                                     : s.base_color * (1.0f - s.metallic);
    }

    // The punctual lights, one at a time, those with a shadow map scaled by their visibility. Ambient
    // lights light the diffuse albedo; they are indirect light, so the surface's occlusion weights
    // them as it weights image light.
    template <uint32_t Compiled>
    real3 direct_light(const LayerInputs &in, const Surface &s, SurfaceLayers &layers) noexcept
    {
        const FrameInputs &frame = in.frame;
        const real3 &v = in.hit.toward_eye;
        const real3 &n = s.normal;
        const f32v n_dot_v = n_dot_v_of(in, s);
        const Dielectric d = dielectric_of<Compiled>(s, layers);
        // Whether light also reaches the lobes from behind the surface.
        const bool lobes = (LayerRows::lobes<Compiled>() & in.batch.program->layer_mask) != 0;
        real3 sum(0.0f);
        real3 ambient(0.0f);
        bool ambient_lit = false;
        for (const ShadeLight &light : lights_of(frame, in.tile))
        {
            const real3 radiance = broadcast(light.radiance);
            if (light.type == frame::LightType::Ambient)
            {
                ambient = ambient + radiance;
                ambient_lit = true;
                continue;
            }
            const Reach reach = reach_of(light, in.hit.position);
            const real3 &l = reach.toward;
            const real3 h = wide::normalize(l + v);
            const f32v n_dot_l = wide::saturate(wide::dot(n, l));
            const f32v n_dot_h = wide::saturate(wide::dot(n, h));
            const f32v v_dot_h = wide::saturate(wide::dot(v, h));
            const real3 reflected =
                in.batch.program->specular_glossiness
                    ? wide::brdf_direct_specular(s.base_color, s.f0, s.roughness, n_dot_l, n_dot_v, n_dot_h, v_dot_h)
                    : wide::brdf_direct(
                          s.base_color, s.metallic, s.roughness, d.f0, d.weight, n_dot_l, n_dot_v, n_dot_h, v_dot_h,
                          layers.diffuse_weight
                      );
            real3 lit = reflected * radiance * reach.falloff;
            real3 arriving = radiance * reach.falloff;
            if (light.shadow_map != scene::NONE)
            {
                const f32v facing = wide::dot(in.normal, l);
                const f32v visible = visibility(frame, light, reach, in.hit.position, in.normal, facing, lobes);
                arriving = arriving * visible;
                lit = lit * (lobes ? simd::select(facing > 0.0f, visible, f32v(0.0f)) : visible);
            }
            sum = sum + lit;
            if (lobes)
            {
                sum = sum + LayerRows::lobe<Compiled>(in, s, layers, Incident{ light, l, arriving });
            }
        }
        if (ambient_lit)
        {
            sum = sum + (ambient * diffuse_albedo(in, s) * (layers.diffuse_weight * s.occlusion));
        }
        return sum;
    }

    // Split-sum specular and SH diffuse from the frame's environment, weighted by the surface's
    // occlusion. With the derived light's map, the diffuse term is the ambient part's plus the
    // light's part times its visibility.
    template <uint32_t Compiled>
    real3 image_light(const LayerInputs &in, const Surface &s, const SurfaceLayers &layers) noexcept
    {
        const LightPart &lights = in.frame.lights;
        const ShadeEnvironment &env = *lights.environment;
        const real3 &n = s.normal;
        const real3 &v = in.hit.toward_eye;
        const f32v n_dot_v = n_dot_v_of(in, s);
        const Dielectric d = dielectric_of<Compiled>(s, layers);
        // The roughness alpha_of clamps to, which the table and the cube are read at.
        const f32v roughness = simd::max(s.roughness, f32v(0.03f));
        const real3 reflected = (n * (2.0f * wide::dot(n, v))) - v;
        constexpr auto last_level = static_cast<float>(prep::SPECULAR_LEVELS - 1);
        const real3 prefiltered = environment::sample_cube(
            env, environment::rotate(lights.environment_rows, reflected), roughness * last_level
        );
        f32v scale;
        f32v bias;
        environment::brdf_lookup(lights.brdf_table, lights.brdf_size, n_dot_v, roughness, scale, bias);
        const real3 turned = environment::rotate(lights.environment_rows, n);
        real3 irradiance = wide::sh_irradiance(environment::sh9(env.sh), turned);
        if (lights.derived_map != scene::NONE)
        {
            const ShadeShadowMap &map = lights.shadow_maps[lights.derived_map];
            const f32v facing = wide::dot(in.normal, -broadcast(map.travel));
            irradiance = wide::split_irradiance(
                irradiance, wide::sh_irradiance(environment::sh9(env.ambient), turned),
                shadow_lookup::shadow_visibility(in.frame, map, in.hit.position, in.normal, facing)
            );
        }
        const f32v intensity(lights.environment_intensity);
        const real3 light = in.batch.program->specular_glossiness
                                ? wide::ibl_radiance_specular(
                                      s.base_color, s.f0, roughness, n_dot_v, scale, bias, prefiltered * intensity,
                                      irradiance * intensity
                                  )
                                : wide::ibl_radiance(
                                      s.base_color, s.metallic, roughness, d.f0, d.weight, n_dot_v, scale, bias,
                                      prefiltered * intensity, irradiance * intensity, layers.diffuse_weight
                                  );
        return light * s.occlusion;
    }

    // What a refracting surface asks of the background: its weight, the offset in render pixels to
    // where the refracted ray meets it, and the roughness that blurs it.
    struct Glass
    {
        real3 weight;
        wide::real2 offset;
        f32v blur;
    };

    // The render-pixel position of homogeneous 2D clip point (x, y, w), y down.
    inline wide::real2 pixel_of(const real3 &c, float width, float height) noexcept
    {
        return { (((c.x / c.z) * 0.5f) + 0.5f) * width, (0.5f - ((c.y / c.z) * 0.5f)) * height };
    }

    // The render-pixel offset from camera-relative point `p` to `p + ray` on screen, kept within
    // twice the render's larger side. It is 0 where the end's clip w is not above a thousandth of
    // the start's, so the end never projects from at or behind the eye.
    inline wide::real2 refraction_offset(const FrameInputs &f, const real3 &p, const real3 &ray) noexcept
    {
        const auto clip = [&f](const real3 &q) SIMD_LAMBDA
        {
            const auto row = [&q](const float(&r)[4]) SIMD_LAMBDA
            { return (q.x * r[0]) + (q.y * r[1]) + (q.z * r[2]) + r[3]; };
            return real3(row(f.view.clip_rows[0]), row(f.view.clip_rows[1]), row(f.view.clip_rows[2]));
        };
        const real3 entry = clip(p);
        const real3 exit = clip(p + ray);
        const auto width = static_cast<float>(f.view.width);
        const auto height = static_cast<float>(f.view.height);
        const f32v limit(2.0f * std::max(width, height));
        const wide::real2 a = pixel_of(entry, width, height);
        const wide::real2 b = pixel_of(exit, width, height);
        const m32v ahead = exit.z > (entry.z * 1e-3f);
        return { simd::select(ahead, wide::clamp(b.x - a.x, -limit, limit), f32v(0.0f)),
                 simd::select(ahead, wide::clamp(b.y - a.y, -limit, limit), f32v(0.0f)) };
    }

    template <uint32_t Compiled>
    Glass glass_of(const LayerInputs &in, const Surface &s, const SurfaceLayers &layers) noexcept
    {
        // The table gives the weight with or without image light.
        const LightPart &lights = in.frame.lights;
        const f32v n_dot_v = n_dot_v_of(in, s);
        const Dielectric d = dielectric_of<Compiled>(s, layers);
        const f32v roughness = simd::max(s.roughness, f32v(0.03f));
        f32v scale;
        f32v bias;
        environment::brdf_lookup(lights.brdf_table, lights.brdf_size, n_dot_v, roughness, scale, bias);
        const real3 tint = s.base_color * attenuation_of(layers);
        const f32v remainder = wide::dielectric_remainder(roughness, d.f0, d.weight, n_dot_v, scale, bias);
        return { wide::saturate(tint * ((1.0f - s.metallic) * layers.transmission * remainder * s.occlusion)),
                 refraction_offset(in.frame, in.hit.position, layers.ray),
                 wide::apply_ior_to_roughness(s.roughness, s.ior) };
    }

    // The radiance of a batch whose program is lit, with the hooks of the layers `Compiled`. Where the
    // program transmits, `glass` takes what its fragments ask of the background; null for opaque
    // pixels.
    template <uint32_t Compiled>
    real3 lit_radiance(
        const FrameInputs &frame,
        const TileJob &tile,
        const Batch &batch,
        const TriangleLanes &triangles,
        const Barycentrics &bary,
        const Evaluated &evaluated,
        Glass *glass
    ) noexcept
    {
        const Hit hit = hit_at(frame, bary, triangles);
        const Normals normals = normals_at(frame, bary, triangles);
        Surface s = surface_of(evaluated, bary, triangles, normals);
        if (batch.ao != nullptr)
        {
            // The smaller, not the product: an occlusion map and ambient occlusion find the same
            // creases, and both would darken them twice.
            s.occlusion = simd::min(s.occlusion, visibility_of(batch));
        }
        const LayerInputs in{ frame, tile, batch, triangles, bary, evaluated, hit, normals.unit };
        SurfaceLayers layers(s);
        LayerRows::surface<Compiled>(in, s, layers);
        real3 radiance = s.emissive + direct_light<Compiled>(in, s, layers);
        if (frame.lights.image_light)
        {
            radiance = radiance + image_light<Compiled>(in, s, layers);
        }
        radiance = LayerRows::result<Compiled>(in, s, layers, radiance);
        if constexpr ((Compiled & TRANSMISSION_LAYERS) != 0)
        {
            if (glass != nullptr)
            {
                *glass = glass_of<Compiled>(in, s, layers);
            }
        }
        return radiance;
    }
} // namespace shading

#endif
