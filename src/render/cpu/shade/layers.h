#if defined(RT_SHADE_LAYERS_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_LAYERS_H
#undef RT_SHADE_LAYERS_H
#else
#define RT_SHADE_LAYERS_H
#endif

// The CPU side of the shading layers: each prep::Layer's hooks, and the table that runs them in
// prep::LAYERS order.
//
// Lighting compiles with no hooks and with those of four sets, the layers of opaque materials
// (OPAQUE_LAYERS) and every layer (ALL_LAYERS), each also without the rare ones (COMMON_OPAQUE_LAYERS and
// COMMON_LAYERS), and a batch takes the smallest set that holds its program's layers. In a set, a hook runs when the
// program has its layer. A set carries the state of its own layers only (LayerState, Sent): a hook struct names what
// its surface hook stores as State and what its lobe and image hooks add up as Sums. Adding a layer is its texture
// slots in LayerSlot, their kinds in slot_kind and its values in ValueRow (data/materials.h), its block's conversion in
// scene/shade_inputs.cpp, a hook struct here and its row in LayerTable. Needs: data/frame.h, data/materials.h,
// data/scene.h, data/tile.h, src/frame/frame_desc.h, src/prep/environment.h, src/prep/material.h,
// src/scene/types.h, <algorithm>, <type_traits>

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

    constexpr uint32_t layer_bit(prep::Layer layer)
    {
        return 1U << static_cast<uint32_t>(layer);
    }

    // Whether the lanes' program has `layer`.
    inline bool has_layer(const LayerInputs &in, prep::Layer layer) noexcept
    {
        return (in.batch.program->layer_mask & layer_bit(layer)) != 0;
    }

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
    struct SentBase
    {
        real3 color;      // each result hook adds its layer to it
        real3 background; // the weight of the background seen through the surface

        SentBase() noexcept : color(0.0f), background(0.0f) {}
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

    // What the layers change of the core lobes: several of them write it and the lights read it, through
    // dielectric_of, metal_f0_of and diffuse_weight_of.
    struct CoreState
    {
        Dielectric dielectric;
        real3 metal_f0;      // what the metal reflects at normal incidence
        f32v diffuse_weight; // the share of the diffuse lobe the layers left

        explicit CoreState(const Surface &s) noexcept
            : dielectric(plain_dielectric(s)), metal_f0(wide::f0_from_color(s.base_color)), diffuse_weight(1.0f)
        {
        }
    };

    // Of programs without layers.
    struct NoState
    {
        explicit NoState(const Surface & /*s*/) noexcept {}
    };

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

        template <class Layers>
        static void surface(const LayerInputs &in, const Surface & /*s*/, Layers &layers) noexcept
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

        template <class Layers> static void surface(const LayerInputs &in, const Surface &s, Layers &layers) noexcept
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

        struct State
        {
            wide::Stretch stretch; // the specular lobe
        };

        template <class Layers> static void surface(const LayerInputs &in, const Surface &s, Layers &layers) noexcept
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

    // A rough diffuse lobe in place of the Lambertian one (shared/diffuse.slang).
    struct DiffuseRoughnessHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::DiffuseRoughness;
        static constexpr prep::Hooks HOOKS{ .surface = true };

        struct State
        {
            wide::RoughDiffuse diffuse;

            State() noexcept : diffuse{ real3(0.0f), real3(0.0f), real3(0.0f), f32v(0.0f) } {}
        };

        template <class Layers> static void surface(const LayerInputs &in, const Surface &s, Layers &layers) noexcept
        {
            const Evaluated &e = in.evaluated;
            const f32v roughness = e.scaled(e.row(ValueRow::LayerScalars).w, LayerSlot::DiffuseRoughness);
            layers.diffuse = wide::rough_diffuse_of(s.base_color, roughness, n_dot_v_of(in, s.normal));
        }
    };

    // The transmission factor at the lanes, which the Solid and Unlit styles read too.
    inline f32v transmission_of(const Evaluated &e) noexcept
    {
        return e.scaled(e.row(ValueRow::LayerScalars).y, LayerSlot::Transmission);
    }

    // The share t of the diffuse lobe goes into transmission, and punctual lights shine through the
    // surface along their direction from the volume's far side (shared/transmission.slang).
    struct TransmissionHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Transmission;
        static constexpr prep::Hooks HOOKS{ .surface = true, .lobe = true };

        struct State
        {
            f32v transmission;
        };

        template <class Layers>
        static void surface(const LayerInputs &in, const Surface & /*s*/, Layers &layers) noexcept
        {
            layers.transmission = transmission_of(in.evaluated);
            layers.diffuse_weight = layers.diffuse_weight * (1.0f - layers.transmission);
        }

        template <class Layers, class Out>
        static void lobe(
            const LayerInputs &in, const Surface &s, const Layers &layers, const Incident &incident, Out &sent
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
            const real3 tint = s.base_color * layers.attenuation;
            const Dielectric &d = layers.dielectric;
            const real3 through = wide::transmission_btdf(
                tint, layers.transmission, s.metallic, s.roughness, s.ior, d.f0, d.weight, s.normal, in.hit.toward_eye,
                toward
            );
            sent.color = sent.color + (through * incident.either);
        }
    };

    // The world length of the way along unit `d` through a volume of the lanes' thickness, which the
    // draw-instance's transform scales.
    inline f32v length_through(const TriangleLanes &t, const f32v &thickness, const real3 &d) noexcept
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

    // A ray refracted through the volume: camera-relative from the surface to the volume's far side, and the
    // share of light the volume lets through along it.
    struct Crossing
    {
        real3 ray;
        real3 attenuation;
    };

    inline Crossing
    crossing_at(const LayerInputs &in, const Surface &s, const f32v &thickness, const f32v &ior) noexcept
    {
        const real3 d = wide::refraction_direction(s.normal, in.hit.toward_eye, ior);
        const f32v path = length_through(in.triangles, thickness, d);
        const real4 medium = in.evaluated.row(ValueRow::Attenuation);
        return { d * path, wide::volume_attenuation(rgb(medium), medium.w, path) };
    }

    // The medium behind the surface, whose thickness and attenuation transmission reads.
    struct VolumeHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Volume;
        static constexpr prep::Hooks HOOKS{ .surface = true };

        // Of a material without a volume: a thin surface.
        struct State
        {
            f32v thickness;    // in mesh units
            real3 ray;         // the refracted one from the surface to the volume's far side
            real3 attenuation; // the share of light the volume lets through along it

            State() noexcept : thickness(0.0f), ray(0.0f), attenuation(1.0f) {}
        };

        template <class Layers> static void surface(const LayerInputs &in, const Surface &s, Layers &layers) noexcept
        {
            layers.thickness = in.evaluated.scaled(in.evaluated.row(ValueRow::LayerScalars).x, LayerSlot::Thickness);
            // Diffuse transmission crosses along the normal, not along a refracted ray.
            if (has_layer(in, prep::Layer::Transmission))
            {
                const Crossing crossing = crossing_at(in, s, layers.thickness, s.ior);
                layers.ray = crossing.ray;
                layers.attenuation = crossing.attenuation;
            }
        }
    };

    // Red and blue light refract at iors of their own, so each takes its own ray through the volume. Green keeps
    // the material's.
    struct DispersionHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Dispersion;
        static constexpr prep::Hooks HOOKS{ .surface = true };

        struct State
        {
            real3 red_ray; // as VolumeHooks::State::ray
            real3 blue_ray;

            State() noexcept : red_ray(0.0f), blue_ray(0.0f) {}
        };

        template <class Layers> static void surface(const LayerInputs &in, const Surface &s, Layers &layers) noexcept
        {
            const f32v spread = wide::dispersion_spread(s.ior, in.evaluated.row(ValueRow::LayerScalars).z);
            // From a strength of 40 on red stops at the ior of a vacuum. What lies beyond red in the spectrum
            // passes it from 20 on, which no real material reaches.
            const Crossing red = crossing_at(in, s, layers.thickness, simd::max(s.ior - spread, f32v(1.0f)));
            const Crossing blue = crossing_at(in, s, layers.thickness, s.ior + spread);
            layers.red_ray = red.ray;
            layers.blue_ray = blue.ray;
            layers.attenuation.x = red.attenuation.x;
            layers.attenuation.z = blue.attenuation.z;
        }
    };

    // A share of the diffuse light goes through to the other side, tinted by a color of its own. On the way it
    // crosses the volume along the normal: scattered light takes every direction, and straight through stands
    // for all of them.
    struct DiffuseTransmissionHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::DiffuseTransmission;
        static constexpr prep::Hooks HOOKS{ .surface = true, .lobe = true, .result = true };

        struct State
        {
            real3 through; // the share of the light on the far side that comes through

            State() noexcept : through(0.0f) {}
        };
        struct Sums
        {
            real3 behind;   // the light on the far side, as the radiance of an even environment
            f32v remainder; // the share the specular lobe leaves of it

            Sums() noexcept : behind(0.0f), remainder(1.0f) {}
        };

        template <class Layers> static void surface(const LayerInputs &in, const Surface &s, Layers &layers) noexcept
        {
            const Evaluated &e = in.evaluated;
            const real4 values = e.row(ValueRow::DiffuseTransmission);
            const f32v factor = e.scaled(values.w, LayerSlot::DiffuseTransmission);
            layers.through = e.tinted(rgb(values), LayerSlot::DiffuseTransmissionColor) *
                             (factor * layers.diffuse_weight * (1.0f - s.metallic));
            layers.diffuse_weight = layers.diffuse_weight * (1.0f - factor);
            if (has_layer(in, prep::Layer::Volume))
            {
                const f32v depth = length_through(in.triangles, layers.thickness, s.normal);
                const real4 medium = in.evaluated.row(ValueRow::Attenuation);
                layers.through = layers.through * wide::volume_attenuation(rgb(medium), medium.w, depth);
            }
        }

        template <class Layers, class Out>
        static void lobe(
            const LayerInputs & /*in*/, const Surface &s, const Layers & /*layers*/, const Incident &incident, Out &sent
        ) noexcept
        {
            const f32v cosine = wide::saturate(-wide::dot(s.normal, incident.toward));
            sent.behind =
                sent.behind + (incident.either * (cosine * (1.0f / wide::PI))); // NOLINT(modernize-use-std-numbers)
        }

        template <class Layers, class Out>
        static void result(const LayerInputs & /*in*/, const Layers &layers, Out &sent) noexcept
        {
            sent.color = sent.color + (sent.behind * layers.through * sent.remainder);
        }
    };

    // Fibers over everything above (shared/sheen.slang), with the surface's normal and occlusion.
    struct SheenHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Sheen;
        static constexpr prep::Hooks HOOKS{ .surface = true, .lobe = true, .result = true };

        struct State
        {
            real3 sheen_color;
            wide::SheenLobe sheen_lobe; // toward the eye
            f32v sheen_albedo;          // the share of white light from everywhere that a white sheen reflects there
        };
        struct Sums
        {
            real3 sheen;    // what the sheen reflects of the punctual lights, before its color
            real3 arriving; // the light from everywhere, as the radiance of an even environment

            Sums() noexcept : sheen(0.0f), arriving(0.0f) {}
        };

        template <class Layers> static void surface(const LayerInputs &in, const Surface &s, Layers &layers) noexcept
        {
            const Evaluated &e = in.evaluated;
            const real4 values = e.row(ValueRow::Sheen);
            const f32v roughness = e.scaled(values.w, LayerSlot::SheenRoughness);
            const f32v n_dot_v = n_dot_v_of(in, s.normal);
            layers.sheen_color = e.tinted(rgb(values), LayerSlot::SheenColor);
            layers.sheen_lobe = wide::sheen_lobe_of(roughness, n_dot_v);
            layers.sheen_albedo = wide::sheen_albedo(roughness, n_dot_v);
        }

        template <class Layers, class Out>
        static void lobe(
            const LayerInputs &in, const Surface &s, const Layers &layers, const Incident &incident, Out &sent
        ) noexcept
        {
            const real3 h = wide::normalize(incident.toward + in.hit.toward_eye);
            const f32v reflected = wide::sheen_direct(
                layers.sheen_lobe, wide::saturate(wide::dot(s.normal, incident.toward)),
                wide::saturate(wide::dot(s.normal, h))
            );
            sent.sheen = sent.sheen + (incident.front * reflected);
        }

        template <class Layers, class Out>
        static void result(const LayerInputs & /*in*/, const Layers &layers, Out &sent) noexcept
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

        struct State
        {
            real3 coat_normal; // unit, toward the viewer's side
            f32v coat_roughness;
            f32v coat_weight;         // the share of its light the coat reflects
            real3 coat_transmittance; // the share of the light from below that it lets through
        };
        struct Sums
        {
            real3 coat; // what the coat reflects, before its weight

            Sums() noexcept : coat(0.0f) {}
        };

        template <class Layers>
        static void surface(const LayerInputs &in, const Surface & /*s*/, Layers &layers) noexcept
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

        template <class Layers, class Out>
        static void lobe(
            const LayerInputs &in, const Surface & /*s*/, const Layers &layers, const Incident &incident, Out &sent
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

        template <class Layers, class Out>
        static void image(const LayerInputs &in, const Surface &s, const Layers &layers, Out &sent) noexcept
        {
            // The roughness alpha_of clamps to.
            const f32v roughness = simd::max(layers.coat_roughness, f32v(0.03f));
            const f32v intensity(in.frame.lights.environment_intensity);
            sent.coat =
                sent.coat + (environment_reflection(in, layers.coat_normal, roughness) * (intensity * s.occlusion));
        }

        template <class Layers, class Out>
        static void result(const LayerInputs & /*in*/, const Layers &layers, Out &sent) noexcept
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

        template <class Layers, class Out>
        static void result(const LayerInputs &in, const Layers & /*layers*/, Out &sent) noexcept
        {
            sent.color = wide::lightmap_result(sent.color, in.evaluated.color(LayerSlot::Lightmap));
        }
    };

    // What a set holds of `Layer`: its State and its Sums where it names them and is in the set. The
    // constructors are written out because GCC compiles implicit ones without the SIMD target.
    template <class Layer, bool In> struct StateOf
    {
    };
    template <class Layer>
        requires requires { typename Layer::State; }
    struct StateOf<Layer, true> : Layer::State
    {
        StateOf() noexcept {} // NOLINT(hicpp-use-equals-default,modernize-use-equals-default)
    };
    template <class Layer, bool In> struct SumsOf
    {
    };
    template <class Layer>
        requires requires { typename Layer::Sums; }
    struct SumsOf<Layer, true> : Layer::Sums
    {
        SumsOf() noexcept {} // NOLINT(hicpp-use-equals-default,modernize-use-equals-default)
    };

    template <class... Row> struct LayerTable
    {
        static constexpr uint32_t ALL = (layer_bit(Row::LAYER) | ...);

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

        // What the surface hooks of the set store, with neutral values where the lights or another layer read
        // them without the layer.
        template <uint32_t Compiled>
        // NOLINTNEXTLINE(misc-multiple-inheritance): each base holds one layer's data
        struct State : std::conditional_t<Compiled != 0, CoreState, NoState>,
                       StateOf<Row, (Compiled & layer_bit(Row::LAYER)) != 0>...
        {
            static_assert(
                (Compiled & (layer_bit(prep::Layer::Transmission) | layer_bit(prep::Layer::Dispersion) |
                             layer_bit(prep::Layer::DiffuseTransmission))) == 0 ||
                    (Compiled & layer_bit(prep::Layer::Volume)) != 0,
                "dispersion and both kinds of transmission read the volume's state"
            );

            explicit State(const Surface &s) noexcept : std::conditional_t<Compiled != 0, CoreState, NoState>(s) {}
        };

        // What the light and the result hooks of the set build up.
        // NOLINTNEXTLINE(misc-multiple-inheritance): as State
        template <uint32_t Compiled> struct Sent : SentBase, SumsOf<Row, (Compiled & layer_bit(Row::LAYER)) != 0>...
        {
            Sent() noexcept {} // NOLINT(hicpp-use-equals-default,modernize-use-equals-default)
        };

        // Each calls the hooks that run in table order.
        template <uint32_t Compiled>
        static void surface(const LayerInputs &in, const Surface &s, State<Compiled> &layers) noexcept
        {
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.surface && (Compiled & layer_bit(L::LAYER)) != 0)
                {
                    if (has_layer(in, L::LAYER))
                    {
                        L::surface(in, s, layers);
                    }
                }
            };
            (hook.template operator()<Row>(), ...);
        }

        template <uint32_t Compiled>
        static void lobe(
            const LayerInputs &in,
            const Surface &s,
            const State<Compiled> &layers,
            const Incident &incident,
            Sent<Compiled> &sent
        ) noexcept
        {
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.lobe && (Compiled & layer_bit(L::LAYER)) != 0)
                {
                    if (has_layer(in, L::LAYER))
                    {
                        L::lobe(in, s, layers, incident, sent);
                    }
                }
            };
            (hook.template operator()<Row>(), ...);
        }

        template <uint32_t Compiled>
        static void
        image(const LayerInputs &in, const Surface &s, const State<Compiled> &layers, Sent<Compiled> &sent) noexcept
        {
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.image && (Compiled & layer_bit(L::LAYER)) != 0)
                {
                    if (has_layer(in, L::LAYER))
                    {
                        L::image(in, s, layers, sent);
                    }
                }
            };
            (hook.template operator()<Row>(), ...);
        }

        template <uint32_t Compiled>
        static void result(const LayerInputs &in, const State<Compiled> &layers, Sent<Compiled> &sent) noexcept
        {
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.result && (Compiled & layer_bit(L::LAYER)) != 0)
                {
                    if (has_layer(in, L::LAYER))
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
            return (... | (Row::HOOKS.lobe ? Compiled & layer_bit(Row::LAYER) : 0U));
        }
    };

    // One row per prep::Layer, in its order.
    using LayerRows = LayerTable<
        SpecularHooks,
        IridescenceHooks,
        AnisotropyHooks,
        DiffuseRoughnessHooks,
        TransmissionHooks,
        VolumeHooks,
        DispersionHooks,
        DiffuseTransmissionHooks,
        SheenHooks,
        ClearcoatHooks,
        LightmapHooks>;
    static_assert(LayerRows::matches_prep(), "the CPU layer table must list prep::LAYERS in order");

    template <uint32_t Compiled> using LayerState = LayerRows::State<Compiled>;
    template <uint32_t Compiled> using Sent = LayerRows::Sent<Compiled>;

    inline constexpr uint32_t ALL_LAYERS = LayerRows::ALL;
    // The layers that change what the dielectric and the metal reflect.
    inline constexpr uint32_t REFLECTANCE_LAYERS =
        layer_bit(prep::Layer::Specular) | layer_bit(prep::Layer::Iridescence);
    inline constexpr uint32_t ANISOTROPY_LAYER = layer_bit(prep::Layer::Anisotropy);
    inline constexpr uint32_t DIFFUSE_ROUGHNESS_LAYER = layer_bit(prep::Layer::DiffuseRoughness);
    inline constexpr uint32_t TRANSMISSION_LAYER = layer_bit(prep::Layer::Transmission);
    inline constexpr uint32_t DISPERSION_LAYER = layer_bit(prep::Layer::Dispersion);
    inline constexpr uint32_t SHEEN_LAYER = layer_bit(prep::Layer::Sheen);
    inline constexpr uint32_t DIFFUSE_TRANSMISSION_LAYER = layer_bit(prep::Layer::DiffuseTransmission);
    // The layers an opaque or masked material can have.
    inline constexpr uint32_t OPAQUE_LAYERS = ALL_LAYERS & ~TRANSMISSION_LAYER & ~DISPERSION_LAYER;
    // The layers that few materials have: the sets without them keep them from slowing the others. An opaque
    // material has a volume only with diffuse transmission.
    inline constexpr uint32_t RARE_LAYERS = DIFFUSE_ROUGHNESS_LAYER | DISPERSION_LAYER | DIFFUSE_TRANSMISSION_LAYER;
    inline constexpr uint32_t COMMON_LAYERS = ALL_LAYERS & ~RARE_LAYERS;
    inline constexpr uint32_t COMMON_OPAQUE_LAYERS = OPAQUE_LAYERS & ~RARE_LAYERS & ~layer_bit(prep::Layer::Volume);
} // namespace shading

#endif
