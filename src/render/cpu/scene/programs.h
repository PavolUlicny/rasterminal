#pragma once

// The programs materials evaluate with, built at upload and again when an animation changes one: which texels a purpose
// reads, how they group by footprint, and what the material asks of the kernels (data/materials.h).

#include "src/prep/material.h"
#include "src/render/cpu/data/materials.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace render::cpu
{
    // The slots of a material by slot_index, the opacity source at OPACITY_SLOT. Those with a
    // texture name one of the scene's.
    using MaterialSlots = std::array<prep::TextureSlot, SHADE_SLOTS>;

    // Interns programs: materials that evaluate alike share one, but for those with a place of their own (reserve).
    // Texture and image pointers stay those of the ShadeTextures given to bind.
    class ProgramTable
    {
      public:
        // The binding of scene material `number` for `purpose`.
        [[nodiscard]] MaterialBinding bind(
            const prep::Material &material,
            uint32_t number,
            const MaterialSlots &slots,
            std::span<const ShadeTexture> textures,
            Purpose purpose
        );

        // A binding with a program that no other shares and room for the entries of every slot, for a material
        // that changes between frames.
        [[nodiscard]] MaterialBinding reserve();
        // Fills the program and the entries of `place`, which reserve made, with what bind gives.
        void rebind(
            const MaterialBinding &place,
            const prep::Material &material,
            uint32_t number,
            const MaterialSlots &slots,
            std::span<const ShadeTexture> textures,
            Purpose purpose
        );
        // The same with what without_textures(binding) gives.
        void rebind_without_textures(const MaterialBinding &place, const MaterialBinding &binding);

        // `binding` with every texture slot empty and, as the lightmap is its texture alone, without
        // that layer. The other layers keep their factors.
        [[nodiscard]] MaterialBinding without_textures(const MaterialBinding &binding);

        [[nodiscard]] const std::vector<ShadeProgram> &programs() const { return m_programs; }
        // MaterialBinding::sizes and MaterialBinding::texels index these.
        [[nodiscard]] const std::vector<GroupSize> &sizes() const { return m_sizes; }
        [[nodiscard]] const std::vector<const int32_t *> &texels() const { return m_texels; }

      private:
        uint32_t intern(const ShadeProgram &program);

        std::vector<ShadeProgram> m_programs;
        std::unordered_multimap<size_t, uint32_t> m_by_hash;
        std::vector<GroupSize> m_sizes;
        std::vector<const int32_t *> m_texels;
    };
} // namespace render::cpu
