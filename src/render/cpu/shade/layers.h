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
// Needs: src/prep/material.h, src/scene/types.h, <algorithm>

#include "src/render/cpu/shade/attributes.h" // IWYU pragma: export
#include "src/render/cpu/shade/batch.h"      // IWYU pragma: export
#include "src/render/cpu/shade/materials.h"  // IWYU pragma: export

namespace shading
{
    // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members): both live for one batch
    // What a hook reads besides the surface. `normal` is the one before normal mapping.
    struct LayerInputs
    {
        const FrameInputs &frame;
        const TileJob &tile;
        const Batch &batch;
        const TriangleLanes &triangles;
        const Barycentrics &bary;
        const Evaluated &evaluated;
        const Hit &hit;
        const real3 &normal;
    };

    // One light at the lanes: its unit direction from the surface, and its radiance there with the
    // falloff and the shadow.
    struct Incident
    {
        const ShadeLight &light;
        real3 toward;
        real3 radiance;
    };
    // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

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
        f32v diffuse_weight; // the share of the diffuse lobe the layers left
        f32v transmission;
        // The volume behind the surface: its thickness in mesh units, its attenuation distance (0
        // for infinity) and color, the refracted ray through it and that ray's length.
        f32v thickness;
        f32v attenuation_distance;
        real3 attenuation_color;
        real3 ray;
        f32v path;

        // The values that leave the surface as it is.
        explicit SurfaceLayers(const Surface &s) noexcept
            : dielectric(plain_dielectric(s)), diffuse_weight(1.0f), transmission(0.0f), thickness(0.0f),
              attenuation_distance(0.0f), attenuation_color(1.0f), ray(0.0f), path(0.0f)
        {
        }
    };

    // The share of light the volume lets through along the refracted ray, per channel.
    inline real3 attenuation_of(const SurfaceLayers &layers) noexcept
    {
        return wide::volume_attenuation(layers.attenuation_color, layers.attenuation_distance, layers.path);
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

        static real3
        lobe(const LayerInputs &in, const Surface &s, const SurfaceLayers &layers, const Incident &incident) noexcept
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
            return wide::transmission_btdf(
                       tint, layers.transmission, s.metallic, s.roughness, s.ior, d.f0, d.weight, s.normal,
                       in.hit.toward_eye, toward
                   ) *
                   incident.radiance;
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

    // Baked lighting multiplies the lit result, emission included (shared/lightmap.slang).
    struct LightmapHooks
    {
        static constexpr prep::Layer LAYER = prep::Layer::Lightmap;
        static constexpr prep::Hooks HOOKS{ .result = true };

        static real3 result(
            const LayerInputs &in, const Surface & /*s*/, const SurfaceLayers & /*layers*/, const real3 &lit
        ) noexcept
        {
            return wide::lightmap_result(lit, in.evaluated.color(LayerSlot::Lightmap));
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
        static real3
        lobe(const LayerInputs &in, const Surface &s, SurfaceLayers &layers, const Incident &incident) noexcept
        {
            real3 sum(0.0f);
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.lobe)
                {
                    if (runs<Compiled, L>(in))
                    {
                        sum = sum + L::lobe(in, s, layers, incident);
                    }
                }
            };
            (hook.template operator()<Row>(), ...);
            return sum;
        }

        template <uint32_t Compiled>
        static real3 result(const LayerInputs &in, const Surface &s, const SurfaceLayers &layers, real3 lit) noexcept
        {
            const auto hook = [&]<class L>() SIMD_LAMBDA
            {
                if constexpr (L::HOOKS.result)
                {
                    if (runs<Compiled, L>(in))
                    {
                        lit = L::result(in, s, layers, lit);
                    }
                }
            };
            (hook.template operator()<Row>(), ...);
            return lit;
        }

        // The layers of `Compiled` with a lobe.
        template <uint32_t Compiled> static constexpr uint32_t lobes() noexcept
        {
            return (... | (Row::HOOKS.lobe ? Compiled & (1U << static_cast<uint32_t>(Row::LAYER)) : 0U));
        }
    };

    // One row per prep::Layer, in its order.
    using LayerRows = LayerTable<SpecularHooks, TransmissionHooks, VolumeHooks, LightmapHooks>;
    static_assert(LayerRows::matches_prep(), "the CPU layer table must list prep::LAYERS in order");

    inline constexpr uint32_t ALL_LAYERS = LayerRows::ALL;
    inline constexpr uint32_t SPECULAR_LAYER = 1U << static_cast<uint32_t>(prep::Layer::Specular);
    inline constexpr uint32_t TRANSMISSION_LAYER = 1U << static_cast<uint32_t>(prep::Layer::Transmission);
    // The layers only transmissive materials have.
    inline constexpr uint32_t TRANSMISSION_LAYERS =
        TRANSMISSION_LAYER | (1U << static_cast<uint32_t>(prep::Layer::Volume));
    // The layers an opaque or masked material can have.
    inline constexpr uint32_t OPAQUE_LAYERS = ALL_LAYERS & ~TRANSMISSION_LAYERS;
} // namespace shading

#endif
