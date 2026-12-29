#pragma once

// Materials that an animation changes: what the scene is prepared for, and the conversion of the
// values of one frame.

#include "src/prep/material.h"
#include "src/prep/material_conversion.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <map>
#include <span>
#include <vector>

namespace prep
{
    // The forms of a material between which its animated values lie. Fields that decide neither the
    // layers nor the blur have the file's value in both.
    struct MaterialExtremes
    {
        scene::Material widest;    // with the most layers and the most blur
        scene::Material narrowest; // with the fewest and the least
    };

    // The materials that some animation of `scene` changes, by scene index.
    [[nodiscard]] std::map<uint32_t, MaterialExtremes> animated_materials(const scene::Scene &scene);

    // Passes a conversion's questions on to `source`, and keeps the answers for convert_animated.
    class SlotRecorder final : public SlotSource
    {
      public:
        explicit SlotRecorder(SlotSource &source) : m_source(&source) {}

        [[nodiscard]] bool decoded(const scene::TextureRef &ref) const override { return m_source->decoded(ref); }
        [[nodiscard]] TextureSlot slot(const scene::TextureRef &ref, Channel channel, bool srgb) override;
        [[nodiscard]] TextureSlot computed(const scene::TextureRef &ref, const TextureUse &key) override;
        [[nodiscard]] AlphaClass coverage(const TextureSlot &slot, Channel channel) override;

        [[nodiscard]] const std::vector<ResolvedSlot> &slots() const { return m_slots; }
        [[nodiscard]] AlphaClass texel_class() const { return m_class; }

      private:
        SlotSource *m_source;
        std::vector<ResolvedSlot> m_slots;
        AlphaClass m_class = AlphaClass::Opaque;
    };

    // Converts `values`, a form of the scene material that `animated` stands for, whose widest one has the layers
    // `layer_mask`. `layers` gets the blocks and nothing else. Allocates nothing when it has the room.
    [[nodiscard]] Material convert_animated(
        const scene::Scene &scene,
        const AnimatedMaterial &animated,
        uint32_t layer_mask,
        const scene::Material &values,
        std::vector<uint32_t> &layers
    );

    // Every DrawTraits the material can have between `extremes`, each once.
    [[nodiscard]] std::vector<DrawTraits> reachable_traits(
        const scene::Scene &scene,
        const AnimatedMaterial &animated,
        uint32_t layer_mask,
        const MaterialExtremes &extremes
    );
} // namespace prep
