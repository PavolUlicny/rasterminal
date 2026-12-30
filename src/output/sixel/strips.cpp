#include "src/output/sixel/strips.h"

#include "src/output/palette/tracker.h"
#include "src/output/sixel/sixel.h"
#include "src/render/image.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <vector>

namespace sixel
{
    namespace
    {
        // Each strip brings its own registers, about 2 KB, so smaller ones cost too much.
        constexpr uint64_t LEAST_BYTES = 32768;
        constexpr uint32_t ROWS_APART = 3; // looks at every third row

        // About what a row of pixels takes in a picture at rest, in tenths of a byte. Fitted to renders of
        // many scenes, where it is within 1.5 times for most strips.
        constexpr uint64_t SHOWN = 1; // not the background
        constexpr uint64_t CHANGE = 7;
        constexpr uint64_t EDGE = 28; // on top of the change
        constexpr int EDGE_STEP = 24; // all channels together

        uint64_t tenths(const render::Image &image, uint32_t row, std::optional<uint32_t> background)
        {
            const uint8_t *const from = image.row(row);
            uint32_t shown = 0;
            uint32_t changes = 0;
            uint32_t edges = 0;
            for (uint32_t x = 1; x < image.width; x++)
            {
                const uint8_t *const left = from + (size_t{ x - 1 } * 4);
                const uint8_t *const right = left + 4;
                const int step =
                    std::abs(right[0] - left[0]) + std::abs(right[1] - left[1]) + std::abs(right[2] - left[2]);
                const uint32_t color = right[0] | uint32_t{ right[1] } << 8u | uint32_t{ right[2] } << 16u;
                shown += static_cast<uint32_t>(!background || color != *background);
                changes += static_cast<uint32_t>(step != 0);
                edges += static_cast<uint32_t>(step > EDGE_STEP);
            }
            return (shown * SHOWN) + (changes * CHANGE) + (edges * EDGE);
        }
    } // namespace

    std::vector<uint32_t> find_strips(const render::Image &image, const StripLimits &limits)
    {
        const uint32_t step = std::lcm(limits.cell, limits.pixel);
        // NOLINTNEXTLINE(clang-analyzer-core.DivideZero): neither a cell nor a pixel is empty
        const uint32_t steps = (limits.height + step - 1) / step;
        const std::optional<uint32_t> background = palette::find_background(image);
        std::vector<uint64_t> sizes(steps);
        for (uint32_t row = 0; row < image.height; row += ROWS_APART)
        {
            sizes[std::min(steps - 1, row * limits.pixel / step)] += tenths(image, row, background) * ROWS_APART / 10;
        }
        const uint64_t all = std::accumulate(sizes.begin(), sizes.end(), uint64_t{ 0 });
        const auto parts = static_cast<uint32_t>(std::clamp<uint64_t>(all / LEAST_BYTES, 1, limits.most));

        std::vector<uint32_t> starts{ 0 };
        uint64_t left = all; // without the finished strips
        uint64_t size = 0;   // of the one that is growing
        for (uint32_t i = 0; i < steps; i++)
        {
            const uint32_t top = i * step;
            const uint64_t share = left / (parts - static_cast<uint32_t>(starts.size()) + 1);
            // Whichever comes closer to an equal share, with this step or without it.
            if (i > 0 && starts.size() < parts && size + (sizes[i] / 2) >= share)
            {
                starts.push_back(top);
                left -= size;
                size = 0;
            }
            size += sizes[i];
        }
        // Terminals fill the last band of an image, which must not reach below the picture.
        const uint32_t whole = std::lcm(step, BAND_ROWS);
        while (starts.back() % BAND_ROWS != 0)
        {
            const uint32_t up = starts.back() / whole * whole;
            starts.pop_back();
            if (up > starts.back())
            {
                starts.push_back(up);
            }
        }
        return starts;
    }
} // namespace sixel
