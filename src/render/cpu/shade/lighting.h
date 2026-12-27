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
    // Without the layers that change it compiled in, the three channels of F0 are one value to the compiler too,
    // and it computes one.
    template <uint32_t Compiled> Dielectric dielectric_of(const Surface &s, const LayerState<Compiled> &layers) noexcept
    {
        if constexpr ((Compiled & REFLECTANCE_LAYERS) != 0)
        {
            return layers.dielectric;
        }
        return plain_dielectric(s);
    }

    template <uint32_t Compiled> real3 metal_f0_of(const Surface &s, const LayerState<Compiled> &layers) noexcept
    {
        if constexpr ((Compiled & REFLECTANCE_LAYERS) != 0)
        {
            return layers.metal_f0;
        }
        return wide::f0_from_color(s.base_color);
    }

    template <uint32_t Compiled> f32v diffuse_weight_of(const LayerState<Compiled> &layers) noexcept
    {
        if constexpr (Compiled != 0)
        {
            return layers.diffuse_weight;
        }
        return 1.0f;
    }

    template <uint32_t Compiled> bool is_stretched(const LayerInputs &in) noexcept
    {
        return (Compiled & in.batch.program->layer_mask & ANISOTROPY_LAYER) != 0;
    }

    // The specular lobe D V toward the eye from a light along unit `l`, with `h` halfway.
    template <uint32_t Compiled>
    f32v specular_lobe_of(
        const LayerInputs &in,
        const Surface &s,
        const LayerState<Compiled> &layers,
        const real3 &l,
        const real3 &h,
        const f32v &n_dot_l,
        const f32v &n_dot_v,
        const f32v &n_dot_h
    ) noexcept
    {
        if constexpr ((Compiled & ANISOTROPY_LAYER) != 0)
        {
            if (is_stretched<Compiled>(in))
            {
                return wide::stretched_lobe(layers.stretch, l, h, n_dot_l, n_dot_h);
            }
        }
        return wide::specular_lobe(s.roughness, n_dot_l, n_dot_v, n_dot_h);
    }

    // The environment's radiance through the surface's stretched lobe, before its intensity.
    inline real3 stretched_reflection(const LayerInputs &in, const real3 &normal, const wide::Stretch &stretch) noexcept
    {
        wide::Arc arc = wide::arc_of(stretch, normal, in.hit.toward_eye);
        real3 sum(0.0f);
        f32v total(0.0f);
        // Lanes with fewer reflections than the others give the rest no weight.
        for (f32v i(0.5f); simd::any(i < arc.count); i = i + 1.0f)
        {
            const real3 h = wide::arc_half(arc, stretch, normal);
            const real3 l = wide::arc_light(arc, h);
            const f32v weight = simd::select(i < arc.count, wide::arc_weight(arc, stretch, normal, h, l), f32v(0.0f));
            sum = sum + (environment_along(in, l, arc.roughness) * weight);
            total = total + weight;
            arc.at = wide::arc_next(arc);
        }
        return sum / total;
    }

    // The roughness at which image light reads the BRDF table and the specular cube.
    template <uint32_t Compiled>
    f32v image_roughness(const LayerInputs &in, const Surface &s, const LayerState<Compiled> &layers) noexcept
    {
        if constexpr ((Compiled & ANISOTROPY_LAYER) != 0)
        {
            if (is_stretched<Compiled>(in))
            {
                return wide::stretched_roughness(layers.stretch);
            }
        }
        // The least alpha_of takes.
        return simd::max(s.roughness, f32v(0.03f));
    }

    // The environment's radiance through the specular lobe, whose image_roughness is `roughness`, before its
    // intensity.
    template <uint32_t Compiled>
    real3 reflection_of(
        const LayerInputs &in, const Surface &s, const LayerState<Compiled> &layers, const f32v &roughness
    ) noexcept
    {
        if constexpr ((Compiled & ANISOTROPY_LAYER) != 0)
        {
            if (is_stretched<Compiled>(in))
            {
                return stretched_reflection(in, s.normal, layers.stretch);
            }
        }
        return environment_reflection(in, s.normal, roughness);
    }

    template <uint32_t Compiled> bool is_rough(const LayerInputs &in) noexcept
    {
        return (Compiled & in.batch.program->layer_mask & DIFFUSE_ROUGHNESS_LAYER) != 0;
    }

    // Whether diffuse light from behind comes through.
    template <uint32_t Compiled> bool diffuses(const LayerInputs &in) noexcept
    {
        return (Compiled & in.batch.program->layer_mask & DIFFUSE_TRANSMISSION_LAYER) != 0;
    }

    // The lanes' ShadeInstance::lifted, or null where the program shades no draw that has it.
    template <uint32_t Compiled> const f32v *lifted_of(const LayerInputs &in, f32v &lanes) noexcept
    {
        if (!diffuses<Compiled>(in))
        {
            return nullptr;
        }
        std::array<float, LANES> lifted{};
        for (size_t l = 0; l < LANES; ++l)
        {
            lifted.at(l) = in.triangles.in[l]->lifted;
        }
        lanes = simd::load(lifted.data());
        return &lanes;
    }

    // The color of the diffuse lobe toward the eye from a light along unit `l`.
    template <uint32_t Compiled>
    real3 diffuse_color_of(
        const LayerInputs &in,
        const Surface &s,
        const LayerState<Compiled> &layers,
        const real3 &l,
        const f32v &n_dot_l,
        const f32v &n_dot_v
    ) noexcept
    {
        if constexpr ((Compiled & DIFFUSE_ROUGHNESS_LAYER) != 0)
        {
            if (is_rough<Compiled>(in))
            {
                return wide::rough_diffuse_color(layers.diffuse, n_dot_l, n_dot_v, wide::dot(l, in.hit.toward_eye));
            }
        }
        return s.base_color;
    }

    // The share of light from everywhere that the diffuse lobe sends to the eye.
    template <uint32_t Compiled>
    real3 diffuse_albedo(const LayerInputs &in, const Surface &s, const LayerState<Compiled> &layers) noexcept
    {
        if (in.batch.program->specular_glossiness)
        {
            return wide::specular_glossiness_diffuse(s.base_color, s.f0);
        }
        if constexpr ((Compiled & DIFFUSE_ROUGHNESS_LAYER) != 0)
        {
            if (is_rough<Compiled>(in))
            {
                return layers.diffuse.even * (1.0f - s.metallic);
            }
        }
        return s.base_color * (1.0f - s.metallic);
    }

    // The environment's diffuse light before its intensity: the irradiance of the front and, on a rough
    // surface, what its lobe adds to it (rough_sh_irradiance), and the irradiance of the far side where diffuse
    // transmission lets it through.
    struct DiffuseLight
    {
        real3 irradiance;
        real3 leaning;
        real3 rear;

        DiffuseLight() noexcept : irradiance(0.0f), leaning(0.0f), rear(0.0f) {}
    };

    // From the coefficients `sh`, with the surface's normal in the environment's frame.
    template <uint32_t Compiled>
    DiffuseLight diffuse_light(const LayerInputs &in, const float (&sh)[9][3], const real3 &turned) noexcept
    {
        const auto radiance = environment::sh9(sh);
        DiffuseLight out;
        out.irradiance = wide::sh_irradiance(radiance, turned);
        if constexpr ((Compiled & DIFFUSE_ROUGHNESS_LAYER) != 0)
        {
            if (is_rough<Compiled>(in))
            {
                out.leaning = wide::rough_sh_irradiance(
                    radiance, turned, environment::rotate(in.frame.lights.environment_rows, in.hit.toward_eye)
                );
            }
        }
        if constexpr ((Compiled & DIFFUSE_TRANSMISSION_LAYER) != 0)
        {
            if (diffuses<Compiled>(in))
            {
                out.rear = wide::sh_irradiance(radiance, -turned);
            }
        }
        return out;
    }

    // The radiance `light` leaves the diffuse lobe with toward the eye.
    template <uint32_t Compiled>
    real3 diffuse_radiance(
        const LayerInputs &in,
        const Surface &s,
        const LayerState<Compiled> &layers,
        const DiffuseLight &light,
        const f32v &intensity
    ) noexcept
    {
        if constexpr ((Compiled & DIFFUSE_ROUGHNESS_LAYER) != 0)
        {
            if (is_rough<Compiled>(in))
            {
                return wide::rough_diffuse_radiance(
                    layers.diffuse, light.irradiance * intensity, light.leaning * intensity
                );
            }
        }
        return s.base_color * ((light.irradiance * intensity) * (1.0f / wide::PI)); // NOLINT(modernize-use-std-numbers)
    }

    // Adds the punctual lights, one at a time, those with a shadow map scaled by their visibility.
    // Ambient lights light the diffuse albedo; they are indirect light, so the surface's occlusion
    // weights them as it weights image light.
    template <uint32_t Compiled>
    void direct_light(
        const LayerInputs &in, const Surface &s, const LayerState<Compiled> &layers, Sent<Compiled> &sent
    ) noexcept
    {
        const FrameInputs &frame = in.frame;
        const real3 &v = in.hit.toward_eye;
        const real3 &n = s.normal;
        const f32v n_dot_v = n_dot_v_of(in, s.normal);
        const Dielectric d = dielectric_of<Compiled>(s, layers);
        const uint32_t mask = Compiled & in.batch.program->layer_mask;
        const bool lobes = (LayerRows::lobes<Compiled>() & mask) != 0;
        // Whether light from behind the surface counts too.
        const bool behind = ((TRANSMISSION_LAYER | DIFFUSE_TRANSMISSION_LAYER) & mask) != 0;
        real3 ambient(0.0f);
        bool ambient_lit = false;
        f32v lifted_lanes(0.0f);
        const f32v *lifted = lifted_of<Compiled>(in, lifted_lanes);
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
                          diffuse_color_of<Compiled>(in, s, layers, l, n_dot_l, n_dot_v),
                          metal_f0_of<Compiled>(s, layers), s.metallic, d.f0, d.weight,
                          specular_lobe_of<Compiled>(in, s, layers, l, h, n_dot_l, n_dot_v, n_dot_h), n_dot_l, v_dot_h,
                          diffuse_weight_of<Compiled>(layers)
                      );
            real3 lit = reflected * radiance * reach.falloff;
            real3 front = radiance * reach.falloff;
            real3 either = front;
            if (light.shadow_map != scene::NONE)
            {
                const real3 &normal = in.tangents.plain;
                const f32v facing = wide::dot(normal, l);
                const f32v visible = visibility(frame, light, reach, in.hit.position, normal, facing, behind, lifted);
                const f32v seen = behind ? simd::select(facing > 0.0f, visible, f32v(0.0f)) : visible;
                lit = lit * seen;
                front = front * seen;
                either = either * visible;
            }
            sent.color = sent.color + lit;
            if (lobes)
            {
                LayerRows::lobe<Compiled>(in, s, layers, Incident{ light, l, front, either }, sent);
            }
        }
        if (ambient_lit)
        {
            sent.color = sent.color + (ambient * diffuse_albedo<Compiled>(in, s, layers) *
                                       (diffuse_weight_of<Compiled>(layers) * s.occlusion));
            if constexpr ((Compiled & DIFFUSE_TRANSMISSION_LAYER) != 0)
            {
                if (diffuses<Compiled>(in))
                {
                    // Occlusion measures the near side, but stands for the far one too, as in Khronos' renderer.
                    sent.color = sent.color + (ambient * layers.through * s.occlusion);
                }
            }
            if constexpr ((Compiled & SHEEN_LAYER) != 0)
            {
                if ((SHEEN_LAYER & mask) != 0)
                {
                    sent.arriving = ambient * s.occlusion;
                }
            }
        }
    }

    // Adds split-sum specular and SH diffuse from the frame's environment, weighted by the surface's
    // occlusion. With the derived light's map, the diffuse term is the ambient part's plus the
    // light's part times its visibility.
    template <uint32_t Compiled>
    void image_light(
        const LayerInputs &in, const Surface &s, const LayerState<Compiled> &layers, Sent<Compiled> &sent
    ) noexcept
    {
        const LightPart &lights = in.frame.lights;
        const ShadeEnvironment &env = *lights.environment;
        const real3 &n = s.normal;
        const f32v n_dot_v = n_dot_v_of(in, n);
        const Dielectric d = dielectric_of<Compiled>(s, layers);
        const f32v roughness = image_roughness<Compiled>(in, s, layers);
        const real3 prefiltered = reflection_of<Compiled>(in, s, layers, roughness);
        f32v scale;
        f32v bias;
        environment::brdf_lookup(lights.brdf_table, lights.brdf_size, n_dot_v, roughness, scale, bias);
        const real3 turned = environment::rotate(lights.environment_rows, n);
        DiffuseLight diffuse = diffuse_light<Compiled>(in, env.sh, turned);
        if (lights.derived_map != scene::NONE)
        {
            const ShadeShadowMap &map = lights.shadow_maps[lights.derived_map];
            const real3 &normal = in.tangents.plain;
            const f32v facing = wide::dot(normal, -broadcast(map.travel));
            const DiffuseLight ambient = diffuse_light<Compiled>(in, env.ambient, turned);
            f32v lifted_lanes(0.0f);
            const f32v *lifted = lifted_of<Compiled>(in, lifted_lanes);
            const f32v seen = shadow_lookup::shadow_visibility(in.frame, map, in.hit.position, normal, facing, lifted);
            diffuse.irradiance = wide::split_irradiance(diffuse.irradiance, ambient.irradiance, seen);
            if constexpr ((Compiled & DIFFUSE_ROUGHNESS_LAYER) != 0)
            {
                diffuse.leaning = wide::split_irradiance(diffuse.leaning, ambient.leaning, seen);
            }
            if constexpr ((Compiled & DIFFUSE_TRANSMISSION_LAYER) != 0)
            {
                if (diffuses<Compiled>(in))
                {
                    const f32v behind =
                        shadow_lookup::shadow_visibility(in.frame, map, in.hit.position, -normal, -facing, lifted);
                    diffuse.rear = wide::split_irradiance(diffuse.rear, ambient.rear, behind);
                }
            }
        }
        const real3 &irradiance = diffuse.irradiance;
        const f32v intensity(lights.environment_intensity);
        const real3 light =
            in.batch.program->specular_glossiness
                ? wide::ibl_radiance_specular(
                      s.base_color, s.f0, roughness, n_dot_v, scale, bias, prefiltered * intensity,
                      irradiance * intensity
                  )
                : wide::ibl_radiance(
                      diffuse_radiance<Compiled>(in, s, layers, diffuse, intensity), metal_f0_of<Compiled>(s, layers),
                      s.metallic, roughness, d.f0, d.weight, n_dot_v, scale, bias, prefiltered * intensity,
                      irradiance * intensity, diffuse_weight_of<Compiled>(layers)
                  );
        sent.color = sent.color + (light * s.occlusion);
        if constexpr ((Compiled & DIFFUSE_TRANSMISSION_LAYER) != 0)
        {
            if (diffuses<Compiled>(in))
            {
                const real3 even = diffuse.rear * (1.0f / wide::PI); // NOLINT(modernize-use-std-numbers)
                sent.behind = sent.behind + (even * (intensity * s.occlusion));
            }
        }
        if constexpr ((Compiled & SHEEN_LAYER) != 0)
        {
            if ((in.batch.program->layer_mask & SHEEN_LAYER) != 0)
            {
                const real3 even = irradiance * (1.0f / wide::PI); // NOLINT(modernize-use-std-numbers)
                sent.arriving = sent.arriving + (even * (intensity * s.occlusion));
            }
        }
        LayerRows::image<Compiled>(in, s, layers, sent);
    }

    // What a refracting surface asks of the background: its weight, the offset in render pixels to
    // where the refracted ray meets it, and the roughness that blurs it.
    struct Glass
    {
        real3 weight;
        wide::real2 offset;
        f32v blur;
        // The offsets of red and blue light from that one, which is green's. Set only where the program has
        // dispersion.
        wide::real2 red;
        wide::real2 blue;

        // Written out: GCC builds a generated constructor for the baseline, which then calls those of the vectors.
        Glass() noexcept {} // NOLINT(hicpp-use-equals-default,modernize-use-equals-default)
    };

    // How far a refracted ray moves what lies behind the surface, in render pixels.
    struct Refraction
    {
        wide::real2 offset;
        m32v ahead; // whether the ray ends in front of the eye
    };

    // The render-pixel position of homogeneous 2D clip point (x, y, w), y down.
    inline wide::real2 pixel_of(const real3 &c, float width, float height) noexcept
    {
        return { (((c.x / c.z) * 0.5f) + 0.5f) * width, (0.5f - ((c.y / c.z) * 0.5f)) * height };
    }

    // The render-pixel offset from camera-relative point `p` to `p + ray` on screen, kept within
    // twice the render's larger side. It is 0 where the end's clip w is not above a thousandth of
    // the start's, so the end never projects from at or behind the eye.
    inline Refraction refraction_offset(const FrameInputs &f, const real3 &p, const real3 &ray) noexcept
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
        return { { simd::select(ahead, wide::clamp(b.x - a.x, -limit, limit), f32v(0.0f)),
                   simd::select(ahead, wide::clamp(b.y - a.y, -limit, limit), f32v(0.0f)) },
                 ahead };
    }

    // The share the specular lobe leaves of the light that comes through from behind, from the BRDF table with
    // or without image light.
    template <uint32_t Compiled>
    f32v remainder_of(const LayerInputs &in, const Surface &s, const LayerState<Compiled> &layers) noexcept
    {
        const LightPart &lights = in.frame.lights;
        const f32v n_dot_v = n_dot_v_of(in, s.normal);
        const Dielectric d = dielectric_of<Compiled>(s, layers);
        const f32v roughness = image_roughness<Compiled>(in, s, layers);
        f32v scale;
        f32v bias;
        environment::brdf_lookup(lights.brdf_table, lights.brdf_size, n_dot_v, roughness, scale, bias);
        return wide::dielectric_remainder(roughness, d.f0, d.weight, n_dot_v, scale, bias);
    }

    template <uint32_t Compiled>
    void refract(
        const LayerInputs &in, const Surface &s, const LayerState<Compiled> &layers, const f32v &remainder, Glass &glass
    ) noexcept
    {
        const real3 tint = s.base_color * layers.attenuation;
        const Refraction green = refraction_offset(in.frame, in.hit.position, layers.ray);
        glass.weight = wide::saturate(tint * ((1.0f - s.metallic) * layers.transmission * remainder * s.occlusion));
        glass.offset = green.offset;
        glass.blur = wide::apply_ior_to_roughness(s.roughness, s.ior);
        if constexpr ((Compiled & DISPERSION_LAYER) != 0)
        {
            if ((in.batch.program->layer_mask & DISPERSION_LAYER) != 0)
            {
                const Refraction red = refraction_offset(in.frame, in.hit.position, layers.red_ray);
                const Refraction blue = refraction_offset(in.frame, in.hit.position, layers.blue_ray);
                const m32v split = red.ahead & green.ahead & blue.ahead;
                const auto from_green = [&](const wide::real2 &offset) SIMD_LAMBDA -> wide::real2
                {
                    return { simd::select(split, offset.x - green.offset.x, f32v(0.0f)),
                             simd::select(split, offset.y - green.offset.y, f32v(0.0f)) };
                };
                glass.red = from_green(red.offset);
                glass.blue = from_green(blue.offset);
            }
        }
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
        const TangentFrame tangents =
            tangent_frame(bary, triangles, normals_at(frame, bary, triangles), batch.program->needs);
        Surface s = surface_of(evaluated, bary, triangles, tangents);
        if (batch.ao != nullptr)
        {
            // The smaller, not the product: an occlusion map and ambient occlusion find the same
            // creases, and both would darken them twice.
            s.occlusion = simd::min(s.occlusion, visibility_of(batch));
        }
        const LayerInputs in{ frame, tile, batch, triangles, bary, evaluated, hit, tangents };
        LayerState<Compiled> layers(s);
        LayerRows::surface<Compiled>(in, s, layers);
        Sent<Compiled> sent;
        direct_light<Compiled>(in, s, layers, sent);
        sent.color = s.emissive + sent.color;
        if (frame.lights.image_light)
        {
            image_light<Compiled>(in, s, layers, sent);
        }
        if constexpr ((Compiled & (TRANSMISSION_LAYER | DIFFUSE_TRANSMISSION_LAYER)) != 0)
        {
            if (glass != nullptr || diffuses<Compiled>(in))
            {
                const f32v remainder = remainder_of<Compiled>(in, s, layers);
                if constexpr ((Compiled & DIFFUSE_TRANSMISSION_LAYER) != 0)
                {
                    sent.remainder = remainder;
                }
                if constexpr ((Compiled & TRANSMISSION_LAYER) != 0)
                {
                    if (glass != nullptr)
                    {
                        refract<Compiled>(in, s, layers, remainder, *glass);
                        sent.background = glass->weight;
                    }
                }
            }
        }
        LayerRows::result<Compiled>(in, layers, sent);
        if (glass != nullptr)
        {
            glass->weight = sent.background;
        }
        return sent.color;
    }
} // namespace shading

#endif
