#pragma once

#include "src/output/blocks/block_glyphs.h"

#include <array>
#include <cstddef>
#include <cstdint>

// The arithmetic behind the choice of a cell's character. Squared errors are summed over the 32 samples
// of a cell and three channels, in sRGB codes, and fit 32 bits with room for the 128 cells of an area.
namespace blocks
{
    // Red, green, blue and a zero, since kernels take four channels at once.
    using Channels = std::array<int16_t, 4>;

    struct alignas(16) CellSums
    {
        std::array<Channels, SHAPES> fore; // over the samples of each shape
        Channels total;
        int32_t square; // of every sample, over all channels
        int32_t unused; // keeps the padding out of comparisons
    };

    // The samples of a row of cells.
    struct Samples
    {
        const uint8_t *rgba = nullptr;
        size_t stride = 0;
        bool coarse = false; // 2x4 per cell, each standing for four
    };

    // Which shapes a kernel may pick, from a set of characters.
    struct ShapeRules
    {
        // Turns the squared distance of the two regions' sums into the error the shape saves.
        std::array<float, SHAPES> gain{};
        // Added to the error of a shape and of its complement: 0, or more than any error.
        std::array<int32_t, SHAPES> own{};
        std::array<int32_t, SHAPES> mirrored{};
        // The shapes that may be picked, lowest first.
        std::array<uint8_t, SHAPES> shapes{};
        uint32_t count = 0;
        // Only the lower and the left half, which take less time than a vector of shapes.
        bool halves_only = false;
    };
    [[nodiscard]] ShapeRules shape_rules(const Characters &characters) noexcept;

    // The best shape when both regions get the mean of their samples.
    struct Fit
    {
        // The error each shape of the set saves against one color. Not set for the others.
        std::array<float, SHAPES> gains{};
        int32_t shape = BLANK;
    };

    // The best shape in two given colors, MIRROR included.
    struct Match
    {
        int32_t shape = BLANK;
        int32_t error = 0;
    };

    struct Pair
    {
        Channels fore;
        Channels back;
    };

    struct Kernels
    {
        void (*sum)(const Samples &samples, size_t cells, CellSums *out) noexcept;
        // Only what `halves_only` needs. The sums of the other shapes are not set.
        void (*sum_halves)(const Samples &samples, size_t cells, CellSums *out) noexcept;
        void (*fit)(const CellSums *sums, size_t cells, const ShapeRules &rules, Fit *out) noexcept;
        // A character has to save more than `character_cost` against a blank.
        void (*match)(
            const CellSums *sums,
            size_t cells,
            const ShapeRules &rules,
            const Pair &colors,
            int32_t character_cost,
            Match *out,
            Match *swapped // the same with the two colors swapped, unless null
        ) noexcept;
    };

    // The kernels of the level Highway picks: call it inside simd::at.
    [[nodiscard]] Kernels dispatched_kernels();
} // namespace blocks
