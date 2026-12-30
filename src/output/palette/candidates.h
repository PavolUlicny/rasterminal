#pragma once

#include "src/output/palette/palette.h"
#include "src/output/palette/pixel.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace palette
{
    // The two colors that take turns in a smooth area, the darker index first, and the share of the
    // second in 255ths.
    struct Pair
    {
        uint8_t first = 0;
        uint8_t second = 0;
        uint8_t share = 0;
    };

    // The colors that come into question for each cell of 8 codes a side, with what they cost there.
    // Cells are filled when a pixel first needs them, from any thread.
    class Candidates
    {
      public:
        static constexpr size_t COUNT = 4;
        // Costs are squared dE above the nearest color's, in this many parts.
        static constexpr int COST_SCALE = 16;

        // A cost is linear in the pixel: base + red * r + green * g + blue * b, where r, g and b are
        // half codes from the middle of the cell, -7 to 7. Slots left over repeat the nearest color
        // at a base above any other.
        struct Cell
        {
            std::atomic<uint32_t> state{ 0 };
            std::array<uint8_t, COUNT> color{};
            std::array<int16_t, COUNT> index{}; // the same as color
            std::array<int16_t, COUNT> base{};
            std::array<int16_t, COUNT> red{};
            std::array<int16_t, COUNT> green{};
            std::array<int16_t, COUNT> blue{};
        };
        static constexpr int16_t MOST_BASE = 12000;
        static constexpr int16_t MOST_SLOPE = 800;

        static constexpr uint32_t CELL_CODES = 8;
        [[nodiscard]] static constexpr int half_codes(uint32_t code) noexcept
        {
            return (2 * static_cast<int>(code % CELL_CODES)) - static_cast<int>(CELL_CODES - 1);
        }

        Candidates();

        // Not while another thread uses the cells.
        void use(const Palette &palette);
        [[nodiscard]] const Palette &palette() const noexcept { return m_palette; }
        // Changes with the palette.
        [[nodiscard]] uint32_t generation() const noexcept { return m_ready; }

        // What finds a cell, to be kept by value in a loop: members would be read again after every
        // byte that is written.
        class Lookup
        {
          public:
            explicit Lookup(Candidates &owner) noexcept
                : m_owner(&owner), m_cells(owner.m_cells.data()), m_ready(owner.m_ready)
            {
            }

            // `spare` holds the result when another thread is filling the cell.
            [[nodiscard]] const Cell &at(uint32_t pixel, Cell &spare) const noexcept
            {
                // 5 bits of each channel.
                Cell &cell = m_cells[((pixel << 7u) & 0x7C00u) | ((pixel >> 6u) & 0x3E0u) | ((pixel >> 19u) & 0x1Fu)];
                return cell.state.load(std::memory_order_acquire) == m_ready ? cell : m_owner->fill(cell, pixel, spare);
            }

          private:
            Candidates *m_owner;
            Cell *m_cells;
            uint32_t m_ready;
        };

        [[nodiscard]] Pair pair_for(uint32_t pixel, Cell &spare) noexcept;

      private:
        struct Near
        {
            std::array<size_t, COUNT> color{};
            std::array<float, COUNT> distance{}; // squared
            size_t count = 0;

            void insert(size_t index, float squared) noexcept;
        };
        // The nearest colors, up to `beyond` dE further away than the first.
        [[nodiscard]] Near nearest(Lab color, float beyond) const noexcept;
        const Cell &fill(Cell &cell, uint32_t pixel, Cell &spare) noexcept;
        void compute(Cell &cell, uint32_t pixel) const noexcept;

        std::vector<Cell> m_cells;
        Palette m_palette;
        uint32_t m_ready = 0; // the state of a filled cell; one less while a thread fills it
    };
} // namespace palette
