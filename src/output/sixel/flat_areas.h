#pragma once

#include <cstddef>
#include <cstdint>

namespace sixel
{
    // Rows of RGBA bytes that may be changed, without gaps between them.
    struct Pixels
    {
        uint8_t *data = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;

        [[nodiscard]] uint8_t *at(uint32_t x, uint32_t y) const noexcept
        {
            return data + (((size_t{ y } * width) + x) * 4);
        }
    };

    struct Flattening
    {
        float limit = 0;    // how far a pixel's lightness may move on average, in codes
        uint32_t pixel = 1; // how many pixels of the screen one of the picture covers along a side
        uint32_t unit = 1;  // scales the sizes, for pictures with more pixels
    };

    // Gives each square of 12 units on the screen the largest pixels, 6, 4, 3 or 2 units a side, that
    // stay within the limit. So bytes go where there is detail. For the rows of squares in
    // [begin, end).
    void flatten(Pixels pixels, const Flattening &how, uint32_t begin, uint32_t end);

    // The side of a square in the picture's pixels.
    [[nodiscard]] constexpr uint32_t flat_square(const Flattening &how) noexcept
    {
        return 12 * how.unit / how.pixel;
    }
} // namespace sixel
