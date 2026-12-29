#include "src/render/cpu/scene/programs.h"

#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/materials.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>

namespace render::cpu
{
    namespace
    {
        constexpr uint32_t bit(size_t slot)
        {
            return 1U << slot;
        }
        static_assert(SHADE_SLOTS <= 32);

        constexpr uint32_t BASE_COLOR = bit(slot_index(CoreSlot::BaseColor));
        constexpr uint32_t OPACITY = bit(OPACITY_SLOT);

        constexpr uint32_t slots_of(SlotKind kind)
        {
            uint32_t out = 0;
            for (size_t k = 0; k < CORE_SLOTS; ++k)
            {
                const auto slot = static_cast<CoreSlot>(k);
                out |= slot_kind(slot) == kind ? bit(slot_index(slot)) : 0U;
            }
            for (size_t k = 0; k < LAYER_SLOTS; ++k)
            {
                const auto slot = static_cast<LayerSlot>(k);
                out |= slot_kind(slot) == kind ? bit(slot_index(slot)) : 0U;
            }
            return out;
        }
        constexpr uint32_t COLOR_SLOTS = slots_of(SlotKind::Color);
        constexpr uint32_t DIRECTION_SLOTS = slots_of(SlotKind::Direction);
        // What a surface shown without light reads.
        constexpr uint32_t UNLIT_SLOTS = BASE_COLOR | bit(slot_index(LayerSlot::Transmission)) | OPACITY;

        // Its direction needs the tangents without a texture too.
        constexpr uint32_t ANISOTROPY_LAYER = 1U << static_cast<uint32_t>(prep::Layer::Anisotropy);

        uint32_t slots_read(const prep::Material &material, Purpose purpose)
        {
            uint32_t slots = UNLIT_SLOTS;
            if (purpose == Purpose::Lit && !material.unlit)
            {
                slots = ~0U;
            }
            else if (purpose == Purpose::Solid && material.blend_mode != prep::BlendMode::Multiply)
            {
                slots &= ~BASE_COLOR;
            }
            // Opaque pixels show no opacity, and the raster has tested the masked ones.
            return material.alpha_class == prep::AlphaClass::Blend ? slots : slots & ~OPACITY;
        }

        bool same_footprint(
            const prep::TextureSlot &a, const ShadeTexture &p, const prep::TextureSlot &b, const ShadeTexture &q
        )
        {
            const auto levels = [&p](const int32_t *x, const int32_t *y)
            { return std::equal(x, x + p.level_count, y); };
            return a.uv_set == b.uv_set && a.transform == b.transform && p.format == q.format &&
                   p.sampler == q.sampler && p.level_count == q.level_count && levels(p.width, q.width) &&
                   levels(p.height, q.height) && levels(p.first_texel, q.first_texel);
        }

        // The texels of one group while a program is built: per texel, the first slot that reads it
        // and whether it decodes from sRGB. The first texel's slot stands for the group's footprint.
        struct Member
        {
            size_t slot = 0;
            bool decode = false;
        };
        struct Members
        {
            std::array<Member, SHADE_SLOTS> texel{};
            size_t count = 0;
        };

        // The texture each of a program's texels reads.
        using Sources = std::array<const ShadeTexture *, SHADE_SLOTS>;

        // Sets TexelGroup::one_channel where the slots' `channel` allow it.
        void mark_one_channel(TexelGroup &group, const prep::Channel (&channel)[SHADE_SLOTS])
        {
            const auto first = static_cast<size_t>(std::countr_zero(group.slots));
            bool one = group.format == prep::TexelFormat::RGBA8 && group.count == 1 &&
                       (group.slots & (COLOR_SLOTS | DIRECTION_SLOTS)) == 0 && channel[first] <= prep::Channel::A;
            for (size_t k = first; k < SHADE_SLOTS; ++k)
            {
                one = one && ((group.slots & bit(k)) == 0 || channel[k] == channel[first]);
            }
            if (one)
            {
                group.one_channel = true;
                group.channel = channel[first];
            }
        }

        // Groups the textures of the slots in `read` by footprint and numbers their texels, a
        // group's next to each other, in the order of their first slots.
        void group_texels(
            ShadeProgram &p,
            uint32_t read,
            const MaterialSlots &slots,
            std::span<const ShadeTexture> textures,
            Sources &sources
        )
        {
            std::array<Members, SHADE_SLOTS> members{};
            // Per slot, the group and the index in it of its texel.
            std::array<std::pair<size_t, size_t>, SHADE_SLOTS> place{};
            for (size_t k = 0; k < SHADE_SLOTS; ++k)
            {
                const prep::TextureSlot &slot = slots.at(k);
                p.texel_of[k] = NO_TEXEL;
                if (!slot.present() || (read & bit(k)) == 0)
                {
                    continue;
                }
                const ShadeTexture &texture = textures[slot.texture];
                size_t g = 0;
                while (g < p.groups)
                {
                    const prep::TextureSlot &lead = slots.at(members.at(g).texel[0].slot);
                    if (same_footprint(lead, textures[lead.texture], slot, texture))
                    {
                        break;
                    }
                    ++g;
                }
                TexelGroup &group = p.group[g];
                if (g == p.groups)
                {
                    group = { .format = texture.format, .sampler = texture.sampler, .uv_set = slot.uv_set };
                    std::ranges::copy(slot.transform, group.transform);
                    ++p.groups;
                }
                group.slots |= bit(k);
                const bool decode = (bit(k) & COLOR_SLOTS) != 0;
                if ((bit(k) & (COLOR_SLOTS | DIRECTION_SLOTS)) == 0)
                {
                    p.channel[k] = static_cast<prep::Channel>(slot.channel);
                }
                // Alpha is the same in both decodings of a texel.
                const bool alpha = !decode && p.channel[k] == prep::Channel::A;
                Members &m = members.at(g);
                const std::span<const Member> found(m.texel.data(), m.count);
                const auto shared = std::ranges::find_if(
                    found,
                    [&](const Member &other) {
                        return textures[slots.at(other.slot).texture].words == texture.words &&
                               (other.decode == decode || alpha);
                    }
                );
                place.at(k) = { g, static_cast<size_t>(shared - found.begin()) };
                if (shared == found.end())
                {
                    m.texel.at(m.count++) = { k, decode };
                }
            }
            for (size_t g = 0; g < p.groups; ++g)
            {
                p.group[g].first = p.texels;
                p.group[g].count = static_cast<uint8_t>(members.at(g).count);
                for (size_t i = 0; i < members.at(g).count; ++i)
                {
                    const Member &m = members.at(g).texel.at(i);
                    sources.at(p.texels) = &textures[slots.at(m.slot).texture];
                    p.decode |= m.decode ? bit(p.texels) : 0U;
                    ++p.texels;
                }
            }
            for (size_t k = 0; k < SHADE_SLOTS; ++k)
            {
                if (slots.at(k).present() && (read & bit(k)) != 0)
                {
                    p.texel_of[k] = static_cast<uint8_t>(p.group[place.at(k).first].first + place.at(k).second);
                }
            }
            for (TexelGroup &group : std::span(p.group, p.groups))
            {
                mark_one_channel(group, p.channel);
            }
        }

        uint32_t needs_of(const ShadeProgram &p, const prep::Material &material, Purpose purpose)
        {
            const bool solid = purpose == Purpose::Solid;
            const bool lit = purpose == Purpose::Lit && !p.unlit;
            uint32_t needs = 0;
            if (solid || lit)
            {
                needs |= NEEDS_NORMALS;
            }
            // Opacity reads the colors' alpha.
            if (!solid || material.alpha_class == prep::AlphaClass::Blend)
            {
                needs |= NEEDS_COLORS;
            }
            const bool mapped = std::any_of(
                p.group, p.group + p.groups, [](const TexelGroup &g) { return (g.slots & DIRECTION_SLOTS) != 0; }
            );
            const bool stretched = lit && (p.layer_mask & ANISOTROPY_LAYER) != 0;
            return needs | (mapped || stretched ? NEEDS_TANGENTS : 0U);
        }

        // Any function of the fields that equal programs share would do; these are the ones that
        // tell a scene's programs apart.
        size_t hash_of(const ShadeProgram &p)
        {
            size_t h = 0;
            const auto mix = [&h](size_t v) { h = (h ^ v) * size_t{ 0x01000193 }; };
            mix(p.layer_mask);
            mix(p.decode);
            mix(p.only);
            for (const uint8_t texel : p.texel_of)
            {
                mix(texel);
            }
            for (size_t g = 0; g < p.groups; ++g)
            {
                mix(p.group[g].uv_set);
                for (const float v : p.group[g].transform)
                {
                    mix(std::hash<float>{}(v));
                }
            }
            return h;
        }

        // The program of scene material `number` for `purpose`. `sources` gets the texture of each texel.
        ShadeProgram make_program(
            const prep::Material &material,
            uint32_t number,
            const MaterialSlots &slots,
            std::span<const ShadeTexture> textures,
            Purpose purpose,
            Sources &sources
        )
        {
            ShadeProgram p;
            p.unlit = material.unlit;
            p.multiply = material.blend_mode == prep::BlendMode::Multiply;
            p.specular_glossiness = material.specular_glossiness;
            p.transmits = material.blend_mode == prep::BlendMode::Transmission;
            p.coverage = p.transmits ? material.coverage : prep::AlphaClass::Opaque;
            p.layer_mask = material.layer_mask;
            group_texels(p, slots_read(material, purpose), slots, textures, sources);
            p.needs = needs_of(p, material, purpose);
            // The filter of the other formats reads one image for a whole vector.
            const bool shares = std::all_of(
                p.group, p.group + p.groups, [](const TexelGroup &g) { return g.format == prep::TexelFormat::RGBA8; }
            );
            p.only = shares ? 0 : number + 1;
            return p;
        }

        ShadeProgram untextured(const ShadeProgram &textured)
        {
            ShadeProgram p;
            p.unlit = textured.unlit;
            p.multiply = textured.multiply;
            p.specular_glossiness = textured.specular_glossiness;
            p.transmits = textured.transmits;
            p.coverage = textured.coverage;
            // Without its texture the lightmap leaves the light as it is.
            p.layer_mask = textured.layer_mask & ~(1U << static_cast<uint32_t>(prep::Layer::Lightmap));
            p.needs = textured.needs & ~((p.layer_mask & ANISOTROPY_LAYER) != 0 ? 0U : NEEDS_TANGENTS);
            std::ranges::fill(p.texel_of, NO_TEXEL);
            return p;
        }

        // Writes the entries of `p`, whose texels read `sources`.
        void fill_entries(const ShadeProgram &p, const Sources &sources, GroupSize *sizes, const int32_t **texels)
        {
            for (size_t g = 0; g < p.groups; ++g)
            {
                const ShadeTexture &t = *sources.at(p.group[g].first);
                sizes[g] = { .width = static_cast<float>(t.width[0]),
                             .height = static_cast<float>(t.height[0]),
                             .last_level = t.level_count - 1,
                             .levels = &t };
            }
            std::transform(
                sources.begin(), sources.begin() + p.texels, texels, [](const ShadeTexture *t) { return t->words; }
            );
        }
    } // namespace

    MaterialBinding ProgramTable::bind(
        const prep::Material &material,
        uint32_t number,
        const MaterialSlots &slots,
        std::span<const ShadeTexture> textures,
        Purpose purpose
    )
    {
        Sources sources{};
        const ShadeProgram p = make_program(material, number, slots, textures, purpose, sources);
        const MaterialBinding out{ .program = intern(p),
                                   .sizes = static_cast<uint32_t>(m_sizes.size()),
                                   .texels = static_cast<uint32_t>(m_texels.size()) };
        m_sizes.resize(m_sizes.size() + p.groups);
        m_texels.resize(m_texels.size() + p.texels);
        fill_entries(p, sources, m_sizes.data() + out.sizes, m_texels.data() + out.texels);
        return out;
    }

    MaterialBinding ProgramTable::reserve()
    {
        const MaterialBinding out{ .program = static_cast<uint32_t>(m_programs.size()),
                                   .sizes = static_cast<uint32_t>(m_sizes.size()),
                                   .texels = static_cast<uint32_t>(m_texels.size()) };
        // Not in m_by_hash, or a material that keeps its look could take a program that changes.
        m_programs.emplace_back();
        m_sizes.resize(m_sizes.size() + SHADE_SLOTS);
        m_texels.resize(m_texels.size() + SHADE_SLOTS);
        return out;
    }

    void ProgramTable::rebind(
        const MaterialBinding &place,
        const prep::Material &material,
        uint32_t number,
        const MaterialSlots &slots,
        std::span<const ShadeTexture> textures,
        Purpose purpose
    )
    {
        Sources sources{};
        ShadeProgram &p = m_programs[place.program];
        p = make_program(material, number, slots, textures, purpose, sources);
        fill_entries(p, sources, m_sizes.data() + place.sizes, m_texels.data() + place.texels);
    }

    MaterialBinding ProgramTable::without_textures(const MaterialBinding &binding)
    {
        return { .program = intern(untextured(m_programs[binding.program])) };
    }

    void ProgramTable::rebind_without_textures(const MaterialBinding &place, const MaterialBinding &binding)
    {
        m_programs[place.program] = untextured(m_programs[binding.program]);
    }

    uint32_t ProgramTable::intern(const ShadeProgram &program)
    {
        const size_t hash = hash_of(program);
        const auto [first, last] = m_by_hash.equal_range(hash);
        const auto found =
            std::find_if(first, last, [&](const auto &entry) { return m_programs[entry.second] == program; });
        if (found != last)
        {
            return found->second;
        }
        const auto index = static_cast<uint32_t>(m_programs.size());
        m_programs.push_back(program);
        m_by_hash.emplace(hash, index);
        return index;
    }
} // namespace render::cpu
