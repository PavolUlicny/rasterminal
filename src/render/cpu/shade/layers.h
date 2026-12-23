#if defined(RT_SHADE_LAYERS_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_LAYERS_H
#undef RT_SHADE_LAYERS_H
#else
#define RT_SHADE_LAYERS_H
#endif

// The CPU side of the shading layers: each prep::Layer's hooks, and the table that runs them in
// prep::LAYERS order. shade_isa.cpp includes it inside its level's anonymous namespace, after the
// sampling helpers and the run types the hooks read.
//
// The shade run compiles with no hooks, with the hooks of OPAQUE_LAYERS, or with every layer's
// (ALL_LAYERS). Opaque tiles take one of the first two, chosen per tile from the materials its
// pixels show, and never the third: transmissive materials are blend class, so no opaque pixel
// shows one. Transparent fragments take the second, or the third in scenes with transmission. In a
// run with hooks, each material group calls the surface and result hooks of the layers in its own
// mask; lobe hooks run once per light for every lane, kept on the lanes that have them. Adding a
// layer is its texture slots in LayerSlot (data/materials.h) and its block's conversion in
// scene/shade_inputs.cpp, a hook struct here and its row in LayerTable.
// Needs: data/frame.h, data/materials.h, data/scene.h, src/prep/material.h

// What a hook reads of the run besides the material.
struct LayerInputs
{
    const Barycentrics *bc;
    const Lanes *lanes;
    const float *srgb;
};

// Baked lighting multiplies the lit result, emission included (shared/lightmap.slang).
struct LightmapHooks
{
    static constexpr prep::Layer LAYER = prep::Layer::Lightmap;
    static constexpr prep::Hooks HOOKS{ .result = true };

    static real3 result(const ShadeMaterial &m, const LayerInputs &in, const real3 &lit) noexcept
    {
        const ShadeSlot &slot = m.slots[slot_index(LayerSlot::Lightmap)];
        const wide::real4 texel =
            sample_slot(slot, slot_coords(slot, *in.bc, in.lanes->uv[slot_index(LayerSlot::Lightmap)]), true, in.srgb);
        return wide::lightmap_result(lit, real3(texel.x, texel.y, texel.z));
    }
};

// A layer's texture slot sampled for the lanes, as a scalar through the slot's channel.
inline f32v sample_layer_slot(const ShadeSlot &slot, const LayerInputs &in, LayerSlot k) noexcept
{
    const wide::real4 texel = sample_slot(slot, slot_coords(slot, *in.bc, in.lanes->uv[slot_index(k)]), false, in.srgb);
    return channel_of(texel, slot.channel);
}

// The share t of the diffuse lobe goes into transmission, and punctual lights shine through the
// surface along their direction from the volume's far side (shared/transmission.slang).
struct TransmissionHooks
{
    static constexpr prep::Layer LAYER = prep::Layer::Transmission;
    static constexpr prep::Hooks HOOKS{ .surface = true, .lobe = true };

    // The transmission factor at the lanes, which the Solid and Unlit styles read too.
    static f32v factor(const ShadeMaterial &m, const LayerInputs &in) noexcept
    {
        const ShadeSlot &slot = m.slots[slot_index(LayerSlot::Transmission)];
        const f32v t(m.transmission);
        return slot.texture == nullptr ? t : t * sample_layer_slot(slot, in, LayerSlot::Transmission);
    }

    static void surface(const ShadeMaterial &m, const LayerInputs &in, SurfaceLayers &s) noexcept
    {
        s.transmission = factor(m, in);
        s.diffuse_weight = s.diffuse_weight * (1.0f - s.transmission);
    }

    // `l` is the unit direction toward the light from the volume's far side, `incoming` the
    // light's radiance at the surface, shadowed toward the light.
    static real3
    lobe(const Surface &s, const SurfaceLayers &layers, const real3 &v, const real3 &l, const real3 &incoming) noexcept
    {
        const real3 tint =
            s.base_color * wide::volume_attenuation(layers.attenuation_color, layers.attenuation_distance, layers.path);
        return wide::transmission_btdf(tint, layers.transmission, s.metallic, s.roughness, s.ior, s.normal, v, l) *
               incoming;
    }
};

// The medium behind the surface, whose thickness and attenuation transmission reads.
struct VolumeHooks
{
    static constexpr prep::Layer LAYER = prep::Layer::Volume;
    static constexpr prep::Hooks HOOKS{ .surface = true };

    static void surface(const ShadeMaterial &m, const LayerInputs &in, SurfaceLayers &s) noexcept
    {
        const ShadeSlot &slot = m.slots[slot_index(LayerSlot::Thickness)];
        const f32v thickness(m.thickness);
        s.thickness =
            slot.texture == nullptr ? thickness : thickness * sample_layer_slot(slot, in, LayerSlot::Thickness);
        s.attenuation_distance = f32v(m.attenuation_distance);
        s.attenuation_color = broadcast(m.attenuation_color);
    }
};

template <class... Row> struct LayerTable
{
    static constexpr uint32_t ALL = ((1u << static_cast<uint32_t>(Row::LAYER)) | ...);

    static constexpr bool matches_prep()
    {
        size_t i = 0;
        bool ok = sizeof...(Row) == prep::LAYERS.size();
        ((ok = ok && i < prep::LAYERS.size() && prep::LAYERS.at(i).layer == Row::LAYER &&
               prep::LAYERS.at(i).hooks.result == Row::HOOKS.result &&
               prep::LAYERS.at(i).hooks.surface == Row::HOOKS.surface &&
               prep::LAYERS.at(i).hooks.lobe == Row::HOOKS.lobe,
          ++i),
         ...);
        return ok;
    }

    // The surface hooks of the layers in both `Compiled` and the material's mask, in table order.
    template <uint32_t Compiled>
    static void surface(const ShadeMaterial &m, const LayerInputs &in, SurfaceLayers &s) noexcept
    {
        const auto hook = [&]<class L>() SIMD_LAMBDA
        {
            constexpr uint32_t bit = 1u << static_cast<uint32_t>(L::LAYER);
            if constexpr ((Compiled & bit) != 0 && L::HOOKS.surface)
            {
                if ((m.layer_mask & bit) != 0)
                {
                    L::surface(m, in, s);
                }
            }
        };
        (hook.template operator()<Row>(), ...);
    }

    // The sum of the lobe hooks of the layers in both `Compiled` and `mask`, for every lane: the
    // caller keeps it on the lanes whose materials have those layers.
    template <uint32_t Compiled>
    static real3 lobe(
        uint32_t mask,
        const Surface &s,
        const SurfaceLayers &layers,
        const real3 &v,
        const real3 &l,
        const real3 &incoming
    ) noexcept
    {
        real3 sum(0.0f);
        const auto hook = [&]<class L>() SIMD_LAMBDA
        {
            constexpr uint32_t bit = 1u << static_cast<uint32_t>(L::LAYER);
            if constexpr ((Compiled & bit) != 0 && L::HOOKS.lobe)
            {
                if ((mask & bit) != 0)
                {
                    sum = sum + L::lobe(s, layers, v, l, incoming);
                }
            }
        };
        (hook.template operator()<Row>(), ...);
        return sum;
    }

    // The result hooks of the layers in both `Compiled` and the material's mask, in table order.
    template <uint32_t Compiled> static real3 result(const ShadeMaterial &m, const LayerInputs &in, real3 lit) noexcept
    {
        const auto hook = [&]<class L>() SIMD_LAMBDA
        {
            constexpr uint32_t bit = 1u << static_cast<uint32_t>(L::LAYER);
            if constexpr ((Compiled & bit) != 0 && L::HOOKS.result)
            {
                if ((m.layer_mask & bit) != 0)
                {
                    lit = L::result(m, in, lit);
                }
            }
        };
        (hook.template operator()<Row>(), ...);
        return lit;
    }
};

// One row per prep::Layer, in its order.
using LayerRows = LayerTable<LightmapHooks, TransmissionHooks, VolumeHooks>;
static_assert(LayerRows::matches_prep(), "the CPU layer table must list prep::LAYERS in order");

constexpr uint32_t ALL_LAYERS = LayerRows::ALL;
constexpr uint32_t TRANSMISSION_LAYER = 1u << static_cast<uint32_t>(prep::Layer::Transmission);
constexpr uint32_t VOLUME_LAYER = 1u << static_cast<uint32_t>(prep::Layer::Volume);
// The layers whose hooks only transmissive materials run.
constexpr uint32_t TRANSMISSION_LAYERS = TRANSMISSION_LAYER | VOLUME_LAYER;
// The layers an opaque or masked material can have.
constexpr uint32_t OPAQUE_LAYERS = ALL_LAYERS & ~TRANSMISSION_LAYERS;

#endif
