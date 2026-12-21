#pragma once

// The CPU side of the shading layers: each prep::Layer's hooks, and the table that runs them in
// prep::LAYERS order. shade_isa.cpp includes it inside its level's anonymous namespace, after the
// sampling helpers and the run types the hooks read.
//
// shade_tile compiles a run with no hooks or with every layer's (ALL_LAYERS), chosen per tile from
// the materials its pixels show, so the instantiations stay two however many layers there are; in
// a run with hooks, each material group calls those of the layers in its own mask. Adding a layer
// is its texture slots in LayerSlot (shading.h) and its block's conversion in shade_inputs.cpp,
// a hook struct here and its row in LayerTable.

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

// TODO(transmission): the CPU's surface and lobe hooks and their call sites in shade_run.
struct TransmissionHooks
{
    static constexpr prep::Layer LAYER = prep::Layer::Transmission;
    static constexpr prep::Hooks HOOKS{ .surface = true, .lobe = true };
};

struct VolumeHooks
{
    static constexpr prep::Layer LAYER = prep::Layer::Volume;
    static constexpr prep::Hooks HOOKS{ .surface = true };
};

template <class... Row> struct LayerTable
{
    static constexpr uint32_t ALL = ((1u << static_cast<uint32_t>(Row::LAYER)) | ...);

    static constexpr bool matches_prep()
    {
        size_t i = 0;
        bool ok = sizeof...(Row) == prep::LAYERS.size();
        // A layer with surface or lobe hooks needs their call in shade_run first.
        ((ok = ok && i < prep::LAYERS.size() && prep::LAYERS.at(i).layer == Row::LAYER &&
               prep::LAYERS.at(i).hooks.result == Row::HOOKS.result &&
               prep::LAYERS.at(i).hooks.surface == Row::HOOKS.surface &&
               prep::LAYERS.at(i).hooks.lobe == Row::HOOKS.lobe,
          ++i),
         ...);
        return ok;
    }

    // The result hooks of the layers in both `Compiled` and the material's mask, in table order.
    template <uint32_t Compiled> static real3 result(const ShadeMaterial &m, const LayerInputs &in, real3 lit) noexcept
    {
        const auto hook = [&]<class L>()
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
