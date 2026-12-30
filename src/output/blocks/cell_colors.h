#pragma once

#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_fit.h"
#include "src/output/blocks/cell_writer.h"
#include "src/terminal/color.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

// Colors of cells and how far they are from the image. All in whole sRGB codes, so that a cell comes out
// the same wherever it is computed.
namespace blocks
{
    // What a cell shows, in the colors it was drawn with.
    struct Cell
    {
        // Nothing is known about it.
        static constexpr uint8_t UNDRAWN = 0xFF;

        uint32_t fore : 24 = 0; // equal to back for a blank
        uint32_t shape : 8 = UNDRAWN;
        uint32_t back = 0;

        [[nodiscard]] bool operator==(const Cell &other) const noexcept
        {
            return fore == other.fore && shape == other.shape && back == other.back;
        }
        [[nodiscard]] bool drawn() const noexcept { return shape != UNDRAWN; }
        // The same picture without MIRROR.
        [[nodiscard]] Cell plain() const noexcept
        {
            if (!drawn() || shape < MIRROR)
            {
                return *this;
            }
            return { .fore = back & 0xFFFFFFU, .shape = static_cast<uint8_t>(shape - MIRROR), .back = fore };
        }
    };

    // What a cell's samples were in the last image.
    struct Seen
    {
        static constexpr uint32_t LONGEST = 0xFF;

        uint32_t hash : 24 = 0;
        uint32_t age : 8 = 0; // for how many images they have been the same, at most LONGEST
    };

    [[nodiscard]] inline Cell make_cell(int shape, Code fore, Code back) noexcept
    {
        return { .fore = (shape == BLANK ? back : fore) & 0xFFFFFFU,
                 .shape = static_cast<uint8_t>(shape),
                 .back = back };
    }

    [[nodiscard]] inline int32_t dot(const Channels &a, const Channels &b) noexcept
    {
        return (int32_t{ a[0] } * b[0]) + (int32_t{ a[1] } * b[1]) + (int32_t{ a[2] } * b[2]);
    }

    // The largest difference of a channel.
    [[nodiscard]] inline int32_t farthest(const Channels &a, const Channels &b) noexcept
    {
        return std::max({ std::abs(a[0] - b[0]), std::abs(a[1] - b[1]), std::abs(a[2] - b[2]) });
    }

    [[nodiscard]] inline int32_t distance(const Channels &a, const Channels &b) noexcept
    {
        const std::array<int32_t, 3> apart = { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
        return (apart[0] * apart[0]) + (apart[1] * apart[1]) + (apart[2] * apart[2]);
    }

    [[nodiscard]] inline Channels minus(const Channels &a, const Channels &b) noexcept
    {
        return { static_cast<int16_t>(a[0] - b[0]), static_cast<int16_t>(a[1] - b[1]),
                 static_cast<int16_t>(a[2] - b[2]), 0 };
    }

    // The mean of `count` samples of one cell, a multiple of 4.
    [[nodiscard]] inline Channels mean(const Channels &sum, uint32_t count) noexcept
    {
        // Exact for the sums a cell can have, up to 32 * 255.
        constexpr uint32_t BITS = 20;
        static constexpr auto INVERSES = []
        {
            std::array<uint32_t, (SAMPLES / 4) + 1> table{};
            for (uint32_t i = 1; i < table.size(); i++)
            {
                table[i] = ((uint32_t{ 1 } << BITS) + (4 * i) - 1) / (4 * i);
            }
            return table;
        }();
        const uint32_t inverse = INVERSES[count / 4];
        const auto divided = [&](int16_t channel)
        { return static_cast<int16_t>(((static_cast<uint32_t>(channel) + (count / 2)) * inverse) >> BITS); };
        return { divided(sum[0]), divided(sum[1]), divided(sum[2]), 0 };
    }

    // A cell's two regions under a shape without MIRROR.
    struct Regions
    {
        Channels fore_sum;
        Channels back_sum;
        int32_t fore_count;
        int32_t back_count;

        Regions(const CellSums &sums, uint32_t shape) noexcept
            : fore_sum(sums.fore[shape]), back_sum(minus(sums.total, fore_sum)), fore_count(COVERED[shape]),
              back_count(SAMPLES - fore_count)
        {
        }
        // Black for the empty foreground of a blank.
        [[nodiscard]] Channels fore() const noexcept
        {
            return fore_count == 0 ? Channels{} : mean(fore_sum, static_cast<uint32_t>(fore_count));
        }
        [[nodiscard]] Channels back() const noexcept { return mean(back_sum, static_cast<uint32_t>(back_count)); }
        [[nodiscard]] int32_t error(const CellSums &sums, const Channels &fore, const Channels &back) const noexcept
        {
            return sums.square - (2 * (dot(fore, fore_sum) + dot(back, back_sum))) + (fore_count * dot(fore, fore)) +
                   (back_count * dot(back, back));
        }
    };

    // The kernel's answer for the reduced set, sooner than a call of it for one cell.
    [[nodiscard]] inline Match match_half(const CellSums &sums, const Pair &colors, int32_t character_cost) noexcept
    {
        const int32_t blank =
            sums.square - (2 * dot(colors.back, sums.total)) + (SAMPLES * dot(colors.back, colors.back));
        const int32_t covered = COVERED[LOWER_HALF] * (dot(colors.fore, colors.fore) - dot(colors.back, colors.back));
        const Channels apart = minus(colors.fore, colors.back);
        const int32_t lower = blank + covered - (2 * dot(apart, sums.fore[LOWER_HALF]));
        const int32_t left = blank + covered - (2 * dot(apart, sums.fore[LEFT_HALF]));
        const int32_t least = std::min(lower, left);
        if (least >= blank - character_cost)
        {
            return { .shape = BLANK, .error = blank };
        }
        return { .shape = lower <= left ? LOWER_HALF : LEFT_HALF, .error = least };
    }

    // No shape in the two colors has less error: whatever each sample gets, a channel's sum stays between
    // the ones of either color alone.
    [[nodiscard]] inline int32_t error_floor(const CellSums &sums, const Pair &colors) noexcept
    {
        int32_t squares = 0;
        for (size_t channel = 0; channel < 3; channel++)
        {
            // From the middle between the colors, all doubled.
            const int32_t middle = SAMPLES * (colors.fore[channel] + colors.back[channel]);
            const int32_t reach = SAMPLES * std::abs(colors.fore[channel] - colors.back[channel]);
            const int32_t beyond = std::max(std::abs((2 * sums.total[channel]) - middle) - reach, 0) / 2;
            squares += beyond * beyond;
        }
        return squares / SAMPLES;
    }

    // The error a shape saves against one color, when both of its regions have the mean of their samples.
    [[nodiscard]] inline float gain(const CellSums &sums, uint32_t shape, const ShapeRules &rules) noexcept
    {
        const int32_t eighths = COVERED[shape] / 4;
        int32_t apart = 0;
        for (size_t channel = 0; channel < 3; channel++)
        {
            const int32_t part = (8 * sums.fore[shape][channel]) - (eighths * sums.total[channel]);
            apart += part * part;
        }
        return static_cast<float>(apart) * rules.gain[shape];
    }

    // Between colors and what the terminal gets for them.
    class ColorCodes
    {
      public:
        explicit ColorCodes(ColorMode mode) : m_nearest(mode == ColorMode::TrueColor ? nullptr : quant256_lut().data())
        {
        }

        [[nodiscard]] bool indexed() const noexcept { return m_nearest != nullptr; }

        // The color itself, or the fixed one nearest in CIELAB.
        [[nodiscard]] Code code(const Channels &color) const noexcept
        {
            const Code packed = static_cast<Code>(color[0]) | (static_cast<Code>(color[1]) << 8U) |
                                (static_cast<Code>(color[2]) << 16U);
            return indexed() ? m_nearest[quant256_idx_packed(packed)] : packed;
        }

        [[nodiscard]] Channels channels(Code code) const noexcept
        {
            if (indexed())
            {
                return FIXED[(code - FIRST_FIXED) & 0xFFU];
            }
            return { static_cast<int16_t>(code & 0xFFU), static_cast<int16_t>((code >> 8U) & 0xFFU),
                     static_cast<int16_t>((code >> 16U) & 0xFFU), 0 };
        }

      private:
        static constexpr Code FIRST_FIXED = 16;
        static constexpr std::array<Channels, 256> FIXED = []
        {
            std::array<Channels, 256> table{};
            for (int i = 0; i < 240; i++)
            {
                const Color color = quant256_palette_entry(i);
                table[static_cast<size_t>(i)] = { color.r, color.g, color.b, 0 };
            }
            return table;
        }();

        const uint8_t *m_nearest;
    };
} // namespace blocks
