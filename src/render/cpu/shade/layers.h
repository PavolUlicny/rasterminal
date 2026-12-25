#if defined(RT_SHADE_LAYERS_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_LAYERS_H
#undef RT_SHADE_LAYERS_H
#else
#define RT_SHADE_LAYERS_H
#endif

// The CPU side of the shading layers: each prep::Layer's hooks, and the table that runs them in
// prep::LAYERS order.
//
// Lighting compiles with no hooks, with those of OPAQUE_LAYERS or with every layer's (ALL_LAYERS),
// and a batch takes the smallest set that holds its program's layers. Opaque pixels never take the
// third: transmissive materials are blend class. In a set, a hook runs when the program has its
// layer. Adding a layer is its texture slots in LayerSlot, their kinds in slot_kind and its values in
// ValueRow (data/materials.h), its block's conversion in scene/shade_inputs.cpp, a hook struct here
// and its row in LayerTable.
// Needs: data/frame.h, data/materials.h, data/scene.h, data/tile.h, src/frame/frame_desc.h,
// Needs: src/prep/environment.h, src/prep/material.h, src/scene/types.h, <algorithm>

#include "src/render/cpu/shade/attributes.h"    // IWYU pragma: export
#include "src/render/cpu/shade/batch.h"         // IWYU pragma: export
#include "src/render/cpu/shade/materials.h"     // IWYU pragma: export
#include "src/render/cpu/texture/environment.h" // IWYU pragma: export

namespace shading
{
    // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members): both live for one batch
    // What a hook reads besides the surface.
    struct LayerInputs
    {
        const FrameInputs &frame;
        const TileJob &tile;
        const Batch &batch;
        const TriangleLanes &triangles;
        const Barycentrics &bary;
        const Evaluated &evaluated;
        const Hit &hit;
        const TangentFrame &tangents;
    };

    // One light at the lanes: its unit direction from the surface, and its radiance there with the
    // falloff and the shadow.
    struct Incident
    {
        const ShadeLight &light;
        real3 toward;
        real3 front;  // what reaches the side of the eye, for the lobes that reflect
        real3 either; // what reaches either side, for those that let light through
    };
    // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

    // What the lanes send to the eye, as the light and the result hooks build it up.
    struct Sent
    {
        real3 color;      // of the base; each result hook adds its layer to it
        real3 sheen;      // what the sheen reflects of the punctual lights, before its color
        real3 arriving;   // for the sheen: the light from everywhere, as the radiance of an even environment
        real3 coat;       // what the clearcoat reflects, before its weight
        real3 background; // the weight of the background seen through the surface

        Sent() noexcept : color(0.0f), sheen(0.0f), arriving(0.0f), coat(0.0f), background(0.0f) {}
    };

    // What the dielectric reflects at normal incidence, and the share of its Fresnel it reflects at every
    // angle.
    struct Dielectric
    {
        real3 f0;
        f32v weight;
    };

    // The dielectric of a surface without the specular layer.
    inline Dielectric plain_dielectric(const Surface &s) noexcept
    {
        return { real3(wide::f0_from_ior(s.ior)), f32v(1.0f) };
    }

    // What the surface hooks add to Surface, for the lights and the other hooks.
    struct SurfaceLayers
    {
        Dielectric dielectric;
        real3 metal_f0;        // what the metal reflects at normal incidence
        wide::Stretch stretch; // the specular lobe of a program with the anisotropy layer, unset in others
        f32v diffuse_weight;   // the share of the diffuse lobe the layers left
        f32v transmission;
        // The volume behind the surface: its thickness in mesh units, its attenuation distance (0
        // for infinity) and color, the refracted ray through it and that ray's length.
        f32v thickness;
        f32v attenuation_distance;
        real3 attenuation_color;
        real3 ray;
        f32v path;
        // The sheen: its color, its lobe toward the eye and the share of white light from everywhere that a
        // white one reflects there. Only its own hooks read them.
        real3 sheen_color;
        wide::SheenLobe sheen_lobe;
        f32v sheen_albedo;
        // The clearcoat: its unit normal toward the viewer's side, the share of its light it reflects and
        // the share of the light from below it lets through.
        real3 coat_normal;
        f32v coat_roughness;
        f32v coat_weight;
        real3 coat_transmittance;

        // The values that leave the surface as it is.
        explicit SurfaceLayers(const Surface &s) noexcept
            : dielectric(plain_dielectric(s)), metal_f0(s.base_color), diffuse_weight(1.0f), transmission(0.0f),
              thickness(0.0f), attenuation_distance(0.0f), attenuation_color(1.0f), ray(0.0f), path(0.0f),
              sheen_color(0.0f), sheen_albedo(0.0f), coat_normal(0.0f), coat_roughness(0.0f), coat_weight(0.0f),
              coat_transmittance(1.0f)
        {
        }
    };

    // The share of light the volume lets through along the refracted ray, per channel.
    inline real3 attenuation_of(const SurfaceLayers &layers) noexcept
    {
        return wide::volume_attenuation(layers.attenuation_color, layers.attenuation_distance, layers.path);
    }

    // N.V as the lobes and the BRDF table take it.
    inline f32v n_dot_v_of(const LayerInputs &in, const real3 &normal) noexcept
    {
        return wide::clamp(wide::dot(normal, in.hit.toward_eye), 1e-4f, 1.0f);
    }

    // The environment's radiance along unit `d`, blurred for `roughness`, before its intensity.
    SIMD_INLINE real3 environment_along(const LayerInputs &in, const real3 &d, const f32v &roughness) noexcept
    {
        const LightPart &lights = in.frame.lights;
        constexpr auto last_level = static_cast<float>(prep::SPECULAR_LEVELS - 1);
        return environment::sample_cube(
            *lights.environment, environment::rotate(lights.environment_rows, d), roughness * last_level
        );
    }

    // The same along the eye's reflection about unit `normal`.
    SIMD_INLINE real3 environment_reflection(const LayerInputs &in, const real3 &normal, const f32v &roughness) noexcept
    {
        const real3 &v = in.hit.toward_eye;
        return environment_along(in, (normal * (2.0f * wide::dot(normal, v))) - v, roughness);
    }

    // Replaces what the ior says the dielectric reflects (shared/brdf.slang). Metals ignore it.
    struct SpecularHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Specular;
        static constexpr prep::Hooks HOOKS{ .surface = true };

        static void surface(const LayerInputs &in, const Surface & /*s*/, SurfaceLayers &layers) noexcept
        {
            const Evaluated &e = in.evaluated;
            const real4 values = e.row(ValueRow::Specular);
            layers.dielectric = { wide::min(e.tinted(rgb(values), LayerSlot::SpecularColor), 1.0f),
                                  e.scaled(values.w, LayerSlot::SpecularWeight) };
        }
    };

    // A thin film, which changes what the dielectric and the metal reflect (shared/iridescence.slang).
    struct IridescenceHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Iridescence;
        static constexpr prep::Hooks HOOKS{ .surface = true };

        static void surface(const LayerInputs &in, const Surface &s, SurfaceLayers &layers) noexcept
        {
            const Evaluated &e = in.evaluated;
            const real4 values = e.row(ValueRow::Iridescence);
            const f32v factor = e.scaled(values.x, LayerSlot::Iridescence);
            const f32v t = e.scaled(f32v(1.0f), LayerSlot::IridescenceThickness);
            const wide::Film film =
                wide::film_of(values.y, wide::lerp(values.z, values.w, t), s.roughness, n_dot_v_of(in, s.normal));
            const Dielectric d = layers.dielectric;
            layers.dielectric = { wide::film_dielectric_f0(film, factor, d.f0, d.weight),
                                  wide::film_weight(factor, d.weight) };
            layers.metal_f0 = wide::film_f0(film, factor, layers.metal_f0);
        }
    };

    // A specular lobe stretched along a direction in the surface (shared/anisotropy.slang).
    struct AnisotropyHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Anisotropy;
        static constexpr prep::Hooks HOOKS{ .surface = true };

        static void surface(const LayerInputs &in, const Surface &s, SurfaceLayers &layers) noexcept
        {
            const Evaluated &e = in.evaluated;
            const real4 values = e.row(ValueRow::Anisotropy);
            wide::real2 direction{ values.y, values.z };
            if (e.has(LayerSlot::AnisotropyDirection))
            {
                const real3 texel = e.color(LayerSlot::AnisotropyDirection);
                direction = wide::turned_direction(direction, texel.x, texel.y);
            }
            const TangentFrame &frame = in.tangents;
            layers.stretch = wide::stretch_of(
                s.roughness, e.scaled(values.x, LayerSlot::AnisotropyStrength), values.w, s.normal, in.hit.toward_eye,
                n_dot_v_of(in, s.normal), wide::stretch_axis(frame.n, frame.t, frame.w, direction.x, direction.y)
            );
        }
    };

    // The transmission factor at the lanes, which the Solid and Unlit styles read too.
    inline f32v transmission_of(const Evaluated &e) noexcept
    {
        return e.scaled(e.row(ValueRow::Volume).y, LayerSlot::Transmission);
    }

    // The share t of the diffuse lobe goes into transmission, and punctual lights shine through the
    // surface along their direction from the volume's far side (shared/transmission.slang).
    struct TransmissionHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Transmission;
        static constexpr prep::Hooks HOOKS{ .surface = true, .lobe = true };

        static void surface(const LayerInputs &in, const Surface & /*s*/, SurfaceLayers &layers) noexcept
        {
            layers.transmission = transmission_of(in.evaluated);
            layers.diffuse_weight = layers.diffuse_weight * (1.0f - layers.transmission);
        }

        static void lobe(
            const LayerInputs &in, const Surface &s, const SurfaceLayers &layers, const Incident &incident, Sent &sent
        ) noexcept
        {
            // Point and spot lights shine through from where the refracted ray leaves the volume.
            // Directional ones are at infinity, where that shift is nothing.
            real3 toward = incident.toward;
            if (incident.light.type != frame::LightType::Directional)
            {
                const real3 to_light = broadcast(incident.light.position) - (in.hit.position + layers.ray);
                const f32v length2 = wide::dot(to_light, to_light);
                toward = wide::select(length2 > 0.0f, to_light * wide::rsqrt(length2), toward);
            }
            const real3 tint = s.base_color * attenuation_of(layers);
            const Dielectric &d = layers.dielectric;
            const real3 through = wide::transmission_btdf(
                tint, layers.transmission, s.metallic, s.roughness, s.ior, d.f0, d.weight, s.normal, in.hit.toward_eye,
                toward
            );
            sent.color = sent.color + (through * incident.either);
        }
    };

    // The world length of the refracted ray `d` through a volume of the lanes' thickness, which the
    // draw-instance's transform scales.
    inline f32v refracted_length(const TriangleLanes &t, const f32v &thickness, const real3 &d) noexcept
    {
        real3 cofactor[3];
        f32v row[3];
        for (size_t r = 0; r < 3; ++r)
        {
            simd::load_rows3([&](int l) SIMD_LAMBDA -> const float * { return t.in[l]->normal_rows[r]; }, row);
            cofactor[r] = real3(row[0], row[1], row[2]);
        }
        simd::load_rows3([&](int l) SIMD_LAMBDA -> const float * { return t.in[l]->rows[0]; }, row);
        // The first row against the cofactor matrix's first, cross(row 1, row 2). The power of two
        // that the cofactors hold divides out.
        const f32v determinant = ((row[0] * cofactor[0].x) + (row[1] * cofactor[0].y)) + (row[2] * cofactor[0].z);
        return wide::world_thickness(thickness, cofactor[0], cofactor[1], cofactor[2], determinant, d);
    }

    // The medium behind the surface, whose thickness and attenuation transmission reads.
    struct VolumeHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Volume;
        static constexpr prep::Hooks HOOKS{ .surface = true };

        static void surface(const LayerInputs &in, const Surface &s, SurfaceLayers &layers) noexcept
        {
            const real4 attenuation = in.evaluated.row(ValueRow::Attenuation);
            layers.attenuation_color = rgb(attenuation);
            layers.attenuation_distance = attenuation.w;
            layers.thickness = in.evaluated.scaled(in.evaluated.row(ValueRow::Volume).x, LayerSlot::Thickness);
            const real3 d = wide::refraction_direction(s.normal, in.hit.toward_eye, s.ior);
            layers.path = refracted_length(in.triangles, layers.thickness, d);
            layers.ray = d * layers.path;
        }
    };

    // Fibers over everything above (shared/sheen.slang), with the surface's normal and occlusion.
    struct SheenHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Sheen;
        static constexpr prep::Hooks HOOKS{ .surface = true, .lobe = true, .result = true };

        static void surface(const LayerInputs &in, const Surface &s, SurfaceLayers &layers) noexcept
        {
            const Evaluated &e = in.evaluated;
            const real4 values = e.row(ValueRow::Sheen);
            const f32v roughness = e.scaled(values.w, LayerSlot::SheenRoughness);
            const f32v n_dot_v = n_dot_v_of(in, s.normal);
            layers.sheen_color = e.tinted(rgb(values), LayerSlot::SheenColor);
            layers.sheen_lobe = wide::sheen_lobe_of(roughness, n_dot_v);
            layers.sheen_albedo = wide::sheen_albedo(roughness, n_dot_v);
        }

        static void lobe(
            const LayerInputs &in, const Surface &s, const SurfaceLayers &layers, const Incident &incident, Sent &sent
        ) noexcept
        {
            const real3 h = wide::normalize(incident.toward + in.hit.toward_eye);
            const f32v reflected = wide::sheen_direct(
                layers.sheen_lobe, wide::saturate(wide::dot(s.normal, incident.toward)),
                wide::saturate(wide::dot(s.normal, h))
            );
            sent.sheen = sent.sheen + (incident.front * reflected);
        }

        static void result(const LayerInputs & /*in*/, const SurfaceLayers &layers, Sent &sent) noexcept
        {
            const f32v under = wide::sheen_transmittance(layers.sheen_color, layers.sheen_albedo);
            const real3 reflected = sent.sheen + (sent.arriving * layers.sheen_albedo);
            sent.color = (sent.color * under) + (reflected * layers.sheen_color);
            sent.background = sent.background * under;
        }
    };

    // A thin dielectric layer over everything above (shared/clearcoat.slang), with its own normal map and
    // the occlusion of the surface.
    struct ClearcoatHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Clearcoat;
        static constexpr prep::Hooks HOOKS{ .surface = true, .lobe = true, .image = true, .result = true };

        static void surface(const LayerInputs &in, const Surface & /*s*/, SurfaceLayers &layers) noexcept
        {
            const Evaluated &e = in.evaluated;
            const real4 values = e.row(ValueRow::Clearcoat);
            const f32v factor = e.scaled(values.x, LayerSlot::Clearcoat);
            layers.coat_roughness = e.scaled(values.y, LayerSlot::ClearcoatRoughness);
            layers.coat_normal = mapped_normal(e, in.tangents, LayerSlot::ClearcoatNormal, values.w);
            layers.coat_weight = wide::coat_weight(factor, values.z, n_dot_v_of(in, layers.coat_normal));
            layers.coat_transmittance =
                wide::coat_transmittance(rgb(e.row(ValueRow::ClearcoatColor)), factor, layers.coat_weight);
        }

        static void lobe(
            const LayerInputs &in,
            const Surface & /*s*/,
            const SurfaceLayers &layers,
            const Incident &incident,
            Sent &sent
        ) noexcept
        {
            const real3 &n = layers.coat_normal;
            const real3 h = wide::normalize(incident.toward + in.hit.toward_eye);
            const f32v reflected = wide::coat_direct(
                layers.coat_roughness, wide::saturate(wide::dot(n, incident.toward)), n_dot_v_of(in, n),
                wide::saturate(wide::dot(n, h))
            );
            sent.coat = sent.coat + (incident.front * reflected);
        }

        static void image(const LayerInputs &in, const Surface &s, const SurfaceLayers &layers, Sent &sent) noexcept
        {
            // The roughness alpha_of clamps to.
            const f32v roughness = simd::max(layers.coat_roughness, f32v(0.03f));
            const f32v intensity(in.frame.lights.environment_intensity);
            sent.coat =
                sent.coat + (environment_reflection(in, layers.coat_normal, roughness) * (intensity * s.occlusion));
        }

        static void result(const LayerInputs & /*in*/, const SurfaceLayers &layers, Sent &sent) noexcept
        {
            sent.color = (sent.color * layers.coat_transmittance) + (sent.coat * layers.coat_weight);
            sent.background = sent.background * layers.coat_transmittance;
        }
    };

    // Baked lighting multiplies the lit result, emission included (shared/lightmap.slang).
    struct LightmapHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Lightmap;
        static constexpr prep::Hooks HOOKS{ .result = true };

        static void result(const LayerInputs &in, const SurfaceLayers & /*layers*/, Sent &sent) noexcept
        {
            sent.color = wide::lightmap_result(sent.color, in.evaluated.color(LayerSlot::Lightmap));
        }
    };

    template <class... Row> struct LayerTable
    {
        static constexpr uint32_t ALL = ((1U << static_cast<uint32_t>(Row::LAYER)) | ...);

        static constexpr bool matches_prep()
        {
            size_t i = 0;
            bool ok = sizeof...(Row) == prep::LAYERS.size();
            ((ok = ok && i < prep::LAYERS.size() && prep::LAYERS.at(i).layer == Row::LAYER &&
                   prep::LAYERS.at(i).hooks == Row::HOOKS,
              ++i),
             ...);
            return ok;
        }

        // Whether the hooks of `Row` are compiled into `Compiled` and the program of `in` has the layer.
        template <uint32_t Compiled, class L> static bool runs(const LayerInputs &in) noexcept
        {
            constexpr uint32_t bit = 1U << static_cast<uint32_t>(L::LAYER);
            return (Compiled & bit) != 0 && (in.batch.program->layer_mask & bit) != 0;
        }

        // Each calls the hooks that run in table order.
        template <uint32_t Compiled>
        static void surface(const LayerInputs &in, Surface &s, SurfaceLayers &layers) noexcept
        {
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.surface)
                {
                    if (runs<Compiled, L>(in))
                    {
                        L::surface(in, s, layers);
                    }
                }
            };
            (hook.template operator()<Row>(), ...);
        }

        template <uint32_t Compiled>
        static void lobe(
            const LayerInputs &in, const Surface &s, const SurfaceLayers &layers, const Incident &incident, Sent &sent
        ) noexcept
        {
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.lobe)
                {
                    if (runs<Compiled, L>(in))
                    {
                        L::lobe(in, s, layers, incident, sent);
                    }
                }
            };
            (hook.template operator()<Row>(), ...);
        }

        template <uint32_t Compiled>
        static void image(const LayerInputs &in, const Surface &s, const SurfaceLayers &layers, Sent &sent) noexcept
        {
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.image)
                {
                    if (runs<Compiled, L>(in))
                    {
                        L::image(in, s, layers, sent);
                    }
                }
            };
            (hook.template operator()<Row>(), ...);
        }

        template <uint32_t Compiled>
        static void result(const LayerInputs &in, const SurfaceLayers &layers, Sent &sent) noexcept
        {
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.result)
                {
                    if (runs<Compiled, L>(in))
                    {
                        L::result(in, layers, sent);
                    }
                }
            };
            (hook.template operator()<Row>(), ...);
        }

        // The layers of `Compiled` with a lobe.
        template <uint32_t Compiled> static constexpr uint32_t lobes() noexcept
        {
            return (... | (Row::HOOKS.lobe ? Compiled & (1U << static_cast<uint32_t>(Row::LAYER)) : 0U));
        }
    };

    // One row per prep::Layer, in its order.
    using LayerRows = LayerTable<
        SpecularHooks,
        IridescenceHooks,
        AnisotropyHooks,
        TransmissionHooks,
        VolumeHooks,
        SheenHooks,
        ClearcoatHooks,
        LightmapHooks>;
    static_assert(LayerRows::matches_prep(), "the CPU layer table must list prep::LAYERS in order");

    inline constexpr uint32_t ALL_LAYERS = LayerRows::ALL;
    // The layers that change what the dielectric and the metal reflect.
    inline constexpr uint32_t REFLECTANCE_LAYERS =
        (1U << static_cast<uint32_t>(prep::Layer::Specular)) | (1U << static_cast<uint32_t>(prep::Layer::Iridescence));
    inline constexpr uint32_t ANISOTROPY_LAYER = 1U << static_cast<uint32_t>(prep::Layer::Anisotropy);
    inline constexpr uint32_t TRANSMISSION_LAYER = 1U << static_cast<uint32_t>(prep::Layer::Transmission);
    inline constexpr uint32_t SHEEN_LAYER = 1U << static_cast<uint32_t>(prep::Layer::Sheen);
    // The layers only transmissive materials have.
    inline constexpr uint32_t TRANSMISSION_LAYERS =
        TRANSMISSION_LAYER | (1U << static_cast<uint32_t>(prep::Layer::Volume));
    // The layers an opaque or masked material can have.
    inline constexpr uint32_t OPAQUE_LAYERS = ALL_LAYERS & ~TRANSMISSION_LAYERS;
} // namespace shading

#endif
