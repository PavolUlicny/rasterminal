#pragma once

// The loops over every byte of a picture that the PNG encoder runs once per CPU level.

#include <array>
#include <cstddef>
#include <cstdint>

namespace kitty
{
    // The values PNG has for them.
    enum class PngFilter : uint8_t
    {
        None,
        Sub,
        Up,
        Average,
        Paeth,
    };

    // By filter: the sum of the residuals' distances from zero.
    using FilterCosts = std::array<uint64_t, 5>;

    // Below, `row` and `above` are `size` bytes of pixels of `pixel_bytes` bytes each, and a residual
    // is what PNG stores for a byte: it minus the filter's prediction from the pixels to the left and
    // above, where what lies outside counts as 0.
    struct PngFilterKernels
    {
        // Drops the alpha of `pixels` pixels.
        void (*pack_rgb)(const uint8_t *rgba, size_t pixels, uint8_t *rgb) noexcept;
        // Every cost but None's.
        FilterCosts (*filter_costs)(const uint8_t *row, const uint8_t *above, size_t size, size_t pixel_bytes) noexcept;
        void (*filter)(
            PngFilter filter,
            const uint8_t *row,
            const uint8_t *above,
            size_t size,
            size_t pixel_bytes,
            uint8_t *residuals
        ) noexcept;
        // Bit i of the words is set where byte i is zero. Clears the bits behind the last byte.
        void (*find_zeros)(const uint8_t *bytes, size_t size, uint64_t *zeros) noexcept;
        uint32_t (*adler32)(const uint8_t *bytes, size_t size) noexcept;
    };

    // The largest amount by which rounding changes a channel.
    inline constexpr int ROUNDING = 1;
    // Rounding needs a neighbor that differs by this much in a channel, so that a gradient too slow
    // for it to hide in stays exact. The residuals it leaves are multiples of the same number, since
    // one of them is always ROUNDING away or less.
    inline constexpr int BUSY_DIFFERENCE = (2 * ROUNDING) + 1;

    // A row to round. The filter sees the rows above and the pixels to the left as the decoder will
    // have them.
    struct RoundedRow
    {
        const uint8_t *rgba = nullptr;  // the image's own pixels
        const uint8_t *busy = nullptr;  // from find_busy
        const uint8_t *above = nullptr; // the row above as it is shown
        uint8_t *shown = nullptr;       // out: this row as it is shown
        uint8_t *residuals = nullptr;   // out
    };

    // Each pixel waits for the one to its left, which leaves room to work on other rows.
    inline constexpr size_t PAETH_ROWS = 4;

    // The kernels of a row read a byte past the end of RGB pixels in `above`, and may set the one past
    // the end of `shown` and `residuals` to 0. Alpha is never rounded.
    struct PngRoundingKernels
    {
        // Sets busy[x] to 1 where a color channel of a neighbor to the left, right, above or below
        // differs by BUSY_DIFFERENCE or more, else to 0, and returns how many there are. Rows of
        // RGBA; at the picture's edge `above` or `below` is the row itself.
        size_t (*find_busy)(
            const uint8_t *row, const uint8_t *above, const uint8_t *below, size_t width, uint8_t *busy
        ) noexcept;
        // The filter Up with busy pixels rounded.
        void (*round_up)(const RoundedRow &row, size_t width, size_t pixel_bytes) noexcept;
        // The filter Paeth with busy pixels rounded, for 1 to PAETH_ROWS rows, each right below the
        // one before. With zeros above, that is Sub.
        void (*round_paeth)(const RoundedRow *rows, size_t count, size_t width, size_t pixel_bytes) noexcept;
    };

    // The kernels of the level Highway picks: call them inside simd::at.
    [[nodiscard]] PngFilterKernels dispatched_png_filters();
    [[nodiscard]] PngRoundingKernels dispatched_png_rounding();
} // namespace kitty
