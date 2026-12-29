#include "src/prep/animated_materials.h"

#include "src/prep/material.h"
#include "src/prep/material_conversion.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/animation_target.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace prep
{
    namespace
    {
        // The least and the greatest value of each component of a field.
        struct Range
        {
            std::array<double, 4> low = {};
            std::array<double, 4> high = {};

            void take(size_t component, double value)
            {
                low.at(component) = std::min(low.at(component), value);
                high.at(component) = std::max(high.at(component), value);
            }
        };

        // Widens `range` by everything `sampler` can give.
        void take_keys(Range &range, const scene::AnimationSampler &sampler)
        {
            const size_t c = sampler.components;
            const std::vector<double> &times = sampler.times;
            const auto value = [&sampler](size_t i) { return static_cast<double>(sampler.values[i]); };
            if (sampler.interpolation != scene::Interpolation::CubicSpline)
            {
                for (size_t i = 0; i < times.size() * c; ++i)
                {
                    range.take(i % c, value(i));
                }
                return;
            }
            // A cubic curve can leave its keys but not the hull of its Bezier control points, except for the
            // rounding of its evaluation, which could put a value of 0 on the other side of 0.
            constexpr double rounding = 1e-12;
            const auto take = [&range](size_t component, double v)
            {
                range.take(component, v - (std::abs(v) * rounding) - rounding);
                range.take(component, v + (std::abs(v) * rounding) + rounding);
            };
            for (size_t k = 0; k < times.size(); ++k)
            {
                const size_t in = 3 * k * c;
                for (size_t i = 0; i < c; ++i)
                {
                    const double key = value(in + c + i);
                    take(i, key);
                    if (k > 0)
                    {
                        take(i, key - (value(in + i) * (times[k] - times[k - 1]) / 3.0));
                    }
                    if (k + 1 < times.size())
                    {
                        take(i, key + (value(in + (2 * c) + i) * (times[k + 1] - times[k]) / 3.0));
                    }
                }
            }
        }

        // The ends of `range` for `field`: first the one of the widest material, then the other.
        std::array<std::array<double, 4>, 2> ends_of(const Range &range, const scene::MaterialField &field)
        {
            std::array<std::array<double, 4>, 2> ends{};
            for (size_t i = 0; i < field.components; ++i)
            {
                // The conversion cuts the values to these limits, and beyond them a value counts no more: a specular
                // factor of 1.3 is 1, which is no further from 1 than any other.
                const double low = std::clamp(range.low.at(i), field.low, field.high);
                const double high = std::clamp(range.high.at(i), field.low, field.high);
                const bool largest = field.widest == scene::WidestEnd::Largest ||
                                     (field.widest == scene::WidestEnd::FurthestFromOne && high - 1.0 > 1.0 - low);
                ends[0].at(i) = largest ? high : low;
                ends[1].at(i) = largest ? low : high;
            }
            return ends;
        }

        // Whether `slot` answers for `ref`, apart from its channel.
        bool samples(const ResolvedSlot &slot, const scene::TextureRef &ref)
        {
            return slot.scene_texture == ref.texture && slot.scene_uv_set == ref.uv_set &&
                   slot.scene_uv_set_name == ref.uv_set_name;
        }

        // The slots that a SlotRecorder kept.
        class RecordedSlots final : public SlotSource
        {
          public:
            explicit RecordedSlots(const AnimatedMaterial &animated) : m_animated(&animated) {}

            // Every conversion that asks this asks for a slot of the same texture in the widest form.
            [[nodiscard]] bool decoded(const scene::TextureRef &ref) const override
            {
                return ref.valid() &&
                       std::ranges::any_of(
                           m_animated->slots, [&](const ResolvedSlot &s) { return s.decoded && samples(s, ref); }
                       );
            }

            [[nodiscard]] TextureSlot slot(const scene::TextureRef &ref, Channel channel, bool srgb) override
            {
                return find(
                    ref,
                    [&](const ResolvedSlot &s) {
                        return !s.computed && s.srgb == srgb && s.slot.channel == static_cast<uint32_t>(channel) &&
                               samples(s, ref);
                    }
                );
            }

            // The texture was computed once, from the factors of the file.
            [[nodiscard]] TextureSlot computed(const scene::TextureRef &ref, const TextureUse & /*key*/) override
            {
                return find(ref, [&](const ResolvedSlot &s) { return s.computed && samples(s, ref); });
            }

            [[nodiscard]] AlphaClass coverage(const TextureSlot & /*slot*/, Channel /*channel*/) override
            {
                return m_animated->texel_class;
            }

          private:
            template <class Match>
            [[nodiscard]] TextureSlot find(const scene::TextureRef &ref, const Match &match) const
            {
                const auto found =
                    ref.valid() ? std::ranges::find_if(m_animated->slots, match) : m_animated->slots.end();
                if (found == m_animated->slots.end() || !found->slot.present())
                {
                    return {};
                }
                TextureSlot out = found->slot;
                out.transform = uv_matrix(ref.transform);
                return out;
            }

            const AnimatedMaterial *m_animated;
        };

        // Takes the layers that are not in `kept` from `material`, whose blocks are all of `layers`.
        void drop_layers(Material &material, uint32_t kept, std::vector<uint32_t> &layers)
        {
            auto block = layers.begin();
            for (const LayerInfo &info : LAYERS)
            {
                if (!has_layer(material, info.layer))
                {
                    continue;
                }
                const uint32_t bit = 1U << static_cast<uint32_t>(info.layer);
                if ((kept & bit) != 0)
                {
                    block += info.words;
                    continue;
                }
                block = layers.erase(block, block + info.words);
                material.layer_mask &= ~bit;
                if (info.layer == Layer::Transmission)
                {
                    material.alpha_class = material.coverage;
                    material.coverage = AlphaClass::Opaque;
                    material.blend_mode = BlendMode::Blend;
                }
            }
        }
    } // namespace

    std::map<uint32_t, MaterialExtremes> animated_materials(const scene::Scene &scene)
    {
        std::map<uint32_t, std::map<uint32_t, Range>> ranges; // by material and field
        for (const scene::Animation &animation : scene.animations)
        {
            for (const scene::AnimationChannel &channel : animation.channels)
            {
                const std::optional<scene::AnimationTarget> target = scene::animation_target(scene, channel).target;
                if (!target || target->kind != scene::AnimationTarget::Kind::Material ||
                    channel.sampler >= animation.samplers.size())
                {
                    continue;
                }
                const auto [at, inserted] = ranges[target->index].try_emplace(target->field);
                if (inserted)
                {
                    at->second.low = scene::animated_value(scene.materials[target->index], target->field);
                    at->second.high = at->second.low;
                }
                take_keys(at->second, animation.samplers[channel.sampler]);
            }
        }

        std::map<uint32_t, MaterialExtremes> out;
        for (const auto &[index, fields] : ranges)
        {
            const scene::Material &own = scene.materials[index];
            MaterialExtremes &extremes = out.try_emplace(index, MaterialExtremes{ own, own }).first->second;
            for (const auto &[number, range] : fields)
            {
                const scene::MaterialField field = scene::material_field(number);
                if (field.widest != scene::WidestEnd::Own)
                {
                    const std::array<std::array<double, 4>, 2> ends = ends_of(range, field);
                    scene::set_animated_value(extremes.widest, number, std::span(ends[0]).first(field.components));
                    scene::set_animated_value(extremes.narrowest, number, std::span(ends[1]).first(field.components));
                }
            }
        }
        return out;
    }

    TextureSlot SlotRecorder::slot(const scene::TextureRef &ref, Channel channel, bool srgb)
    {
        const TextureSlot out = m_source->slot(ref, channel, srgb);
        if (ref.valid())
        {
            ResolvedSlot kept{ .scene_texture = ref.texture,
                               .scene_uv_set = ref.uv_set,
                               .scene_uv_set_name = ref.uv_set_name,
                               .srgb = srgb,
                               .decoded = m_source->decoded(ref),
                               .slot = out };
            // Also of one that is left out.
            kept.slot.channel = static_cast<uint32_t>(channel);
            m_slots.push_back(std::move(kept));
        }
        return out;
    }

    TextureSlot SlotRecorder::computed(const scene::TextureRef &ref, const TextureUse &key)
    {
        const TextureSlot out = m_source->computed(ref, key);
        m_slots.push_back({ .scene_texture = ref.texture,
                            .scene_uv_set = ref.uv_set,
                            .scene_uv_set_name = ref.uv_set_name,
                            .computed = true,
                            .decoded = m_source->decoded(ref),
                            .slot = out });
        return out;
    }

    AlphaClass SlotRecorder::coverage(const TextureSlot &slot, Channel channel)
    {
        m_class = m_source->coverage(slot, channel);
        return m_class;
    }

    Material convert_animated(
        const scene::Scene &scene,
        const AnimatedMaterial &animated,
        uint32_t layer_mask,
        const scene::Material &values,
        std::vector<uint32_t> &layers
    )
    {
        layers.clear();
        RecordedSlots slots(animated);
        Material out = convert_material(scene, values, slots, layers, nullptr);
        TextureSlot *opacity = opacity_slot(out);
        if (opacity != nullptr && opacity->present())
        {
            opacity->texture = animated.opacity_texture;
        }
        // The backends have room for the blocks of these layers. Another one means that a row of
        // scene::material_field names the wrong end.
        assert((out.layer_mask & ~layer_mask) == 0);
        if ((out.layer_mask & ~layer_mask) != 0)
        {
            drop_layers(out, layer_mask, layers);
        }
        return out;
    }

    std::vector<DrawTraits> reachable_traits(
        const scene::Scene &scene,
        const AnimatedMaterial &animated,
        uint32_t layer_mask,
        const MaterialExtremes &extremes
    )
    {
        const scene::Material &narrowest = extremes.narrowest;
        std::vector<DrawTraits> out;
        std::vector<uint32_t> layers;
        // The three factors whose layers count for DrawTraits, a bit each, set for the factor's narrowest value.
        for (uint32_t narrow = 0; narrow < 8; ++narrow)
        {
            scene::Material m = extremes.widest;
            if ((narrow & 1U) != 0 && m.transmission && narrowest.transmission)
            {
                m.transmission->factor = narrowest.transmission->factor;
            }
            if ((narrow & 2U) != 0 && m.volume && narrowest.volume)
            {
                m.volume->thickness = narrowest.volume->thickness;
            }
            if ((narrow & 4U) != 0 && m.diffuse_transmission && narrowest.diffuse_transmission)
            {
                m.diffuse_transmission->factor = narrowest.diffuse_transmission->factor;
            }
            const DrawTraits traits = draw_traits(convert_animated(scene, animated, layer_mask, m, layers));
            if (std::ranges::find(out, traits) == out.end())
            {
                out.push_back(traits);
            }
        }
        return out;
    }
} // namespace prep
