#pragma once

#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace render_test
{
    // A material's layer block as the layer table stores it.
    template <class Params> void append_block(std::vector<uint32_t> &table, const Params &params)
    {
        const size_t at = table.size();
        table.resize(at + prep::block_words<Params>());
        std::memcpy(table.data() + at, &params, sizeof(Params));
    }

    // `m` letting `transmission` of the light through, covered as `coverage` says, with its block
    // appended to `scene`'s layer table.
    inline prep::Material
    transmissive(prep::Material m, float transmission, prep::AlphaClass coverage, prep::PreparedScene &scene)
    {
        m.alpha_class = prep::AlphaClass::Blend;
        m.blend_mode = prep::BlendMode::Transmission;
        m.coverage = coverage;
        m.layer_mask |= 1U << static_cast<uint32_t>(prep::Layer::Transmission);
        m.layer_offset = static_cast<uint32_t>(scene.layer_table.size());
        append_block(scene.layer_table, prep::TransmissionParams{ .factor = transmission });
        scene.transmission.present = true;
        return m;
    }

    // Transmissive `m` with `volume` behind it. Its block must follow m's transmission block, as
    // prep::Layer orders them.
    inline prep::Material with_volume(prep::Material m, const prep::VolumeParams &volume, prep::PreparedScene &scene)
    {
        m.layer_mask |= 1U << static_cast<uint32_t>(prep::Layer::Volume);
        append_block(scene.layer_table, volume);
        scene.transmission.volume = true;
        return m;
    }
} // namespace render_test
