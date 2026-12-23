#pragma once

#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "tests/test.h"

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

    // Gives `m` the layer `params` are for, which must come after its others in prep::Layer order.
    template <class Params>
    void add_layer(prep::Material &m, prep::Layer layer, const Params &params, prep::PreparedScene &scene)
    {
        const uint32_t bit = 1U << static_cast<uint32_t>(layer);
        ASSERT_TRUE(m.layer_mask < bit);
        if (m.layer_mask == 0)
        {
            m.layer_offset = static_cast<uint32_t>(scene.layer_table.size());
        }
        m.layer_mask |= bit;
        append_block(scene.layer_table, params);
    }

    // `m` letting `transmission` of the light through, covered as `coverage` says, with its block
    // appended to `scene`'s layer table.
    inline prep::Material
    transmissive(prep::Material m, float transmission, prep::AlphaClass coverage, prep::PreparedScene &scene)
    {
        m.alpha_class = prep::AlphaClass::Blend;
        m.blend_mode = prep::BlendMode::Transmission;
        m.coverage = coverage;
        add_layer(m, prep::Layer::Transmission, prep::TransmissionParams{ .factor = transmission }, scene);
        scene.transmission.present = true;
        return m;
    }

    // Transmissive `m` with `volume` behind it. Its block must follow m's transmission block, as
    // prep::Layer orders them.
    inline prep::Material with_volume(prep::Material m, const prep::VolumeParams &volume, prep::PreparedScene &scene)
    {
        add_layer(m, prep::Layer::Volume, volume, scene);
        scene.transmission.volume = true;
        return m;
    }
} // namespace render_test
