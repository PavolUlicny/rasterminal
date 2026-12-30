#pragma once

#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace blocks
{
    // The characters with their two colors that a terminal has drawn, for one that keeps them and takes
    // long for a new one. Forgets those that left the screen when it is half full.
    class PairSet
    {
      public:
        // Room for a screen of this many cells, which starts empty.
        void reset(size_t cells)
        {
            size_t slots = 64;
            while (slots < 4 * cells)
            {
                slots *= 2;
            }
            m_slots.assign(slots, 0);
            m_used = 0;
            m_fresh = 0;
        }

        // Before a frame, which adds at most one pair for each cell. `screen`: what is on it.
        void start_frame(std::span<const Cell> screen)
        {
            if (m_used > m_slots.size() / 2)
            {
                reset(screen.size());
                for (const Cell &cell : screen)
                {
                    if (cell.drawn() && cell.shape != BLANK)
                    {
                        add(cell);
                    }
                }
            }
            m_fresh = 0;
        }
        // Pairs the frame has added so far.
        [[nodiscard]] size_t fresh() const noexcept { return m_fresh; }

        [[nodiscard]] bool has(const Cell &cell) const noexcept { return m_slots[slot(key(cell))] != 0; }

        void add(const Cell &cell)
        {
            const uint64_t wanted = key(cell);
            uint64_t &found = m_slots[slot(wanted)];
            const size_t added = found == 0 ? 1 : 0;
            found = wanted;
            m_used += added;
            m_fresh += added;
        }

      private:
        // Never 0, since only blanks have shape 0.
        [[nodiscard]] static uint64_t key(const Cell &cell) noexcept
        {
            return (uint64_t{ cell.shape } << 48U) | (uint64_t{ cell.fore } << 24U) | cell.back;
        }

        // The key's slot, or the empty one it would go to.
        [[nodiscard]] size_t slot(uint64_t wanted) const noexcept
        {
            const size_t mask = m_slots.size() - 1;
            size_t at = static_cast<uint32_t>((wanted * 0x9E3779B97F4A7C15U) >> 32U) & mask;
            while (m_slots[at] != 0 && m_slots[at] != wanted)
            {
                at = (at + 1) & mask;
            }
            return at;
        }

        std::vector<uint64_t> m_slots;
        size_t m_used = 0;
        size_t m_fresh = 0;
    };
} // namespace blocks
