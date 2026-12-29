#pragma once

// From a scene::Material to the backend record prep::Material: the limits of each value, the rules
// of the shading models, and which layers a material has. Where the texture slots come from is up
// to the caller.

#include "src/prep/material.h"
#include "src/prep/materials.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace prep
{
    // What a material conversion asks about textures.
    class SlotSource
    {
      public:
        SlotSource() = default;
        SlotSource(const SlotSource &) = delete;
        SlotSource &operator=(const SlotSource &) = delete;
        SlotSource(SlotSource &&) = delete;
        SlotSource &operator=(SlotSource &&) = delete;
        virtual ~SlotSource() = default;

        // Whether the texture `ref` samples decoded.
        [[nodiscard]] virtual bool decoded(const scene::TextureRef &ref) const = 0;
        // The slot that samples `ref` through `channel`; empty when its texture did not decode. Asking
        // can make the texture and number its UV set, so only slots the material keeps are asked for.
        [[nodiscard]] virtual TextureSlot slot(const scene::TextureRef &ref, Channel channel, bool srgb) = 0;
        // The slot of the data texture that `key` (TextureUse, without its image and sampler) computes
        // from the image of `ref`.
        [[nodiscard]] virtual TextureSlot computed(const scene::TextureRef &ref, const TextureUse &key) = 0;
        // How the texels that `slot` reads through `channel` cover the surface, for a file that does not
        // state it: Opaque all full, Mask only empty or full, Blend anything else.
        [[nodiscard]] virtual AlphaClass coverage(const TextureSlot &slot, Channel channel) = 0;
    };

    // Gets one text per problem of a material.
    class NoteSink
    {
      public:
        NoteSink() = default;
        NoteSink(const NoteSink &) = delete;
        NoteSink &operator=(const NoteSink &) = delete;
        NoteSink(NoteSink &&) = delete;
        NoteSink &operator=(NoteSink &&) = delete;
        virtual ~NoteSink() = default;

        virtual void add(const std::string &note) = 0;
        // The same for a layer that has no effect because of the value of another factor.
        virtual void add_without_effect(const std::string &note) { add(note); }
    };

    // Converts `material`, a material of `scene`. Its layer blocks go to the end of `layers`, where
    // Material::layer_offset points. Allocates nothing when `layers` has the room and `notes` is null.
    [[nodiscard]] Material convert_material(
        const scene::Scene &scene,
        const scene::Material &material,
        SlotSource &slots,
        std::vector<uint32_t> &layers,
        NoteSink *notes
    );

    // The affine map of TextureSlot::transform.
    [[nodiscard]] std::array<float, 6> uv_matrix(const std::optional<scene::UvTransform> &transform);

    // The texture slot opacity reads; null when the factor stands alone.
    template <class M> [[nodiscard]] auto opacity_slot(M &material) -> decltype(&material.opacity_texture)
    {
        switch (material.opacity_source)
        {
        case OpacitySource::Factor:
            return nullptr;
        case OpacitySource::ColorAlpha:
            return &material.base_color_texture;
        case OpacitySource::OpacityTexture:
            return &material.opacity_texture;
        }
        return nullptr;
    }

    // The channel it reads.
    [[nodiscard]] Channel opacity_channel(const Material &material) noexcept;
} // namespace prep
