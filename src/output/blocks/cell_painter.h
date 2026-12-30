#pragma once

#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"
#include "src/output/blocks/cell_fit.h"
#include "src/output/blocks/cell_writer.h"
#include "src/output/blocks/pair_set.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace blocks
{
    // What a frame may give up to save bytes.
    struct Limits
    {
        float byte = 0.0F; // the squared error one byte is worth; 0 draws every cell at its best
        int32_t off = 0;   // the most a channel of a color that stays may be off, in codes
    };

    // What stands still is seen for longer, so a frame gives up less there: this share after `age` frames.
    [[nodiscard]] inline float still_share(uint32_t age) noexcept
    {
        constexpr uint32_t LONGEST = 15;
        return 1.0F / static_cast<float>(1 + std::min(age, LONGEST));
    }

    // Everything about the terminal and the CPU that cells need.
    struct CellTools
    {
        const Characters *characters = nullptr;
        ShapeRules rules;
        Kernels kernels{};
        ColorCodes codes{ ColorMode::TrueColor };
    };

    // Draws one cell after the other, or leaves them as they are where the change is not worth its bytes.
    class CellPainter
    {
      public:
        CellPainter(const CellTools &tools, CellWriter &writer) : m_tools(tools), m_writer(writer) {}

        void paint(const CellSums &sums, const Fit &fit, uint32_t row, uint32_t column, Limits limits, Cell &shown);

        // For a terminal that draws a new pair of character and colors slowly. One has to save more
        // than `price`. `shown` is the cell's place on a screen of `columns` by `rows`.
        void paint_known(
            const CellSums &sums,
            const Fit &fit,
            uint32_t row,
            uint32_t column,
            Limits limits,
            float price,
            Cell *shown,
            uint32_t columns,
            uint32_t rows,
            PairSet &known
        );

      private:
        // A shape without MIRROR in two colors.
        struct Picture
        {
            uint32_t shape = BLANK;
            Channels fore{};
            Channels back{};
            Code fore_code = 0;
            Code back_code = 0;
            int32_t error = 0;
        };

        struct Kept
        {
            bool fore = false;
            bool back = false;
            [[nodiscard]] int count() const noexcept { return (fore ? 1 : 0) + (back ? 1 : 0); }
        };

        [[nodiscard]] Picture flat(const CellSums &sums) const;
        [[nodiscard]] Picture best(const CellSums &sums, const Fit &fit) const;
        [[nodiscard]] Picture best_fixed(const CellSums &sums, const Fit &fit) const;
        [[nodiscard]] Picture picture_of(const CellSums &sums, const Cell &cell) const;
        [[nodiscard]] static bool same(const Cell &cell, const Picture &picture);
        [[nodiscard]] int32_t off(const CellSums &sums, const Picture &picture) const;
        [[nodiscard]] int32_t off(const Channels &mean, const Channels &color) const;
        [[nodiscard]] bool good_enough(
            const CellSums &sums, const Picture &offer, const Picture &wanted, Limits limits, float bytes
        ) const;
        bool
        reuse_colors(const CellSums &sums, float fresh_cost, uint32_t row, uint32_t column, Limits limits, Cell &shown);
        [[nodiscard]] Kept
        kept_colors(const CellSums &sums, const Picture &picture, bool mirrored, Limits limits) const;
        void draw(const Picture &picture, bool mirrored, Kept kept, uint32_t row, uint32_t column, Cell &shown);

        // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
        const CellTools &m_tools;
        CellWriter &m_writer;
        // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)
    };
} // namespace blocks
