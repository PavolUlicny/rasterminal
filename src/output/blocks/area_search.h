#pragma once

#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"
#include "src/output/blocks/cell_fit.h"
#include "src/output/blocks/cell_painter.h"
#include "src/output/blocks/cell_writer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace blocks
{
    // A rectangle of cells that share their colors.
    struct Area
    {
        enum class Kind : uint8_t
        {
            None, // another area covers the cell, or it stays as it is
            Flat,
            TwoColors,
        };
        Kind kind = Kind::None;
        uint8_t columns = 0;
        uint8_t rows = 0;
        Code fore = 0;
        Code back = 0;
    };

    // Splits tiles of the picture into areas: halves them until the error and the price of the bytes no
    // longer fall.
    class AreaSearch
    {
      public:
        AreaSearch(const CellTools &tools, bool erases) : m_tools(tools), m_erases(erases) {}

        static constexpr uint32_t MOST_CELLS = 128;
        // From this many cells on, erasing them is shorter than writing blanks.
        static constexpr uint32_t LEAST_ERASED = 5;

        // The largest area there can be. At the top left of each area found goes the area, and its shapes
        // into `shapes`, where MIRROR + BLANK is all foreground: no character is, so it takes swapped colors.
        struct Tile
        {
            uint32_t columns = 0;
            uint32_t rows = 0;
            std::span<const CellSums> sums; // of the tile alone, in reading order
            // On the whole screen, from the tile's first cell on.
            uint32_t stride = 0;
            std::span<const Cell> shown;
            std::span<const Seen> seen;
            std::span<Area> areas;
            std::span<uint8_t> shapes;
        };
        void search(const Tile &tile, Limits limits);

      private:
        struct Block
        {
            uint32_t column = 0;
            uint32_t row = 0;
            uint32_t columns = 0;
            uint32_t rows = 0;
            [[nodiscard]] uint32_t cells() const noexcept { return columns * rows; }
        };
        // Sums over a block.
        struct Total
        {
            int32_t square = 0;
            int32_t color[3] = {};
            float kept = 0.0F; // the error of what is on screen
            int32_t off = 0;   // the most a color there is off
            uint32_t age = Seen::LONGEST;
        };
        struct Choice
        {
            Area area;
            float cost = 0.0F;
            float error = 0.0F;
        };
        struct Halves
        {
            Channels fore;
            Channels back;
        };

        void look_at_screen();
        // The cells of the tile and their places on the screen, in reading order.
        template <class Body> void for_cells(const Block &block, const Body &body) const
        {
            for (uint32_t row = block.row; row < block.row + block.rows; row++)
            {
                const size_t cell = static_cast<size_t>(row) * m_tile.columns;
                const size_t place = static_cast<size_t>(row) * m_tile.stride;
                for (uint32_t column = block.column; column < block.column + block.columns; column++)
                {
                    body(cell + column, place + column);
                }
            }
        }
        [[nodiscard]] Total total(const Block &block) const;
        float solve(Block block);
        [[nodiscard]] Halves split(const Block &block, const Total &total, const Channels &mean);
        // The cost of the cells in m_tried: error and priced bytes.
        struct Fitted
        {
            float cost = 0.0F;
            int32_t error = 0;
        };
        Fitted fit_shapes(const Block &block, const Pair &colors, float price);
        void try_two_colors(const Block &block, const Total &total, Halves colors, float price, Choice &best);
        void store(const Block &block, const Area &area);

        const CellTools &m_tools; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
        bool m_erases;
        Tile m_tile;
        Limits m_limits;
        // How far each quadrant's sum is from the block's mean, for each channel.
        static constexpr size_t QUADRANTS = 4;
        std::array<std::array<int16_t, MOST_CELLS * QUADRANTS>, 3> m_apart{};
        // Of what is on screen: the error, and the most a color is off.
        std::array<float, MOST_CELLS> m_kept{};
        std::array<int32_t, MOST_CELLS> m_off{};
        // The shapes of a block's two-colored version: the best so far, and the one being tried.
        std::array<uint8_t, MOST_CELLS> m_chosen{};
        std::array<uint8_t, MOST_CELLS> m_tried{};
        // For the colors as they are and swapped: the best shape, and whether the path to it swaps there.
        std::array<std::array<Match, MOST_CELLS>, 2> m_matches{};
        std::array<std::array<bool, MOST_CELLS>, 2> m_swaps{};
    };
} // namespace blocks
