#pragma once

// What repeats in the rows of a picture, told to a DeflateBlock.

#include "src/output/kitty/deflate.h"
#include "src/render/image.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kitty
{
    // Rows as PNG compresses them, one behind the other: each a filter type byte and the pixels.
    struct PngRows
    {
        const uint8_t *bytes = nullptr;
        size_t width = 0;
        size_t rows = 0;
        size_t pixel_bytes = 0;

        [[nodiscard]] size_t row_bytes() const noexcept { return (width * pixel_bytes) + 1; }
        [[nodiscard]] size_t size() const noexcept { return row_bytes() * rows; }
    };

    // Runs of zeros, which is what filters leave of flat areas. Other repeats are rare in filtered
    // rows. Bit i of `zeros` says that byte i of `size` is zero; the bits behind the last byte are
    // clear.
    void match_zero_runs(std::span<const uint64_t> zeros, size_t size, DeflateBlock &block);

    // Runs of a color, the pixels above, and the last places with the same two pixels or one. For
    // unfiltered rows of few colors.
    class PixelMatcher
    {
      public:
        void match(const PngRows &rows, DeflateBlock &block);

      private:
        static constexpr unsigned HASH_BITS = 12;
        using Places = std::array<uint32_t, size_t{ 1 } << HASH_BITS>;

        template <size_t PixelBytes> void match_pixels(const PngRows &rows, DeflateBlock &block);

        Places m_pairs{};
        Places m_singles{};
    };

    // The longest of the last places with the same four bytes. For rows of palette indices, which repeat
    // as texts do.
    class IndexMatcher
    {
      public:
        void match(const PngRows &rows, DeflateBlock &block);

      private:
        struct Found
        {
            size_t length = 0;
            size_t distance = 0;
        };

        [[nodiscard]] Found longest(const PngRows &rows, size_t at) const noexcept;
        void remember(const uint8_t *bytes, size_t at) noexcept;

        // Places plus one; 0 for none. Each leads to the one before it with the same hash.
        std::vector<uint32_t> m_last;
        std::vector<uint32_t> m_before;
    };

    // Whether pixels unlike their left and upper neighbors mostly have a color seen shortly before, in
    // a sample of the rows [begin, end).
    [[nodiscard]] bool repeats_colors(const render::Image &image, uint32_t begin, uint32_t end);
} // namespace kitty
