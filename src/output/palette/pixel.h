#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace palette
{
    // Pixel `x` of a row of RGBA bytes as 0x00BBGGRR.
    [[nodiscard]] inline uint32_t pixel_at(const uint8_t *row, size_t x) noexcept
    {
        uint32_t value = 0;
        std::memcpy(&value, row + (x * 4), sizeof value);
        if constexpr (std::endian::native == std::endian::big)
        {
            value = (value >> 24u) | ((value >> 8u) & 0xFF00u) | ((value << 8u) & 0xFF0000u);
        }
        return value & 0xFFFFFFu;
    }

    [[nodiscard]] constexpr uint32_t red(uint32_t pixel) noexcept
    {
        return pixel & 0xFFu;
    }
    [[nodiscard]] constexpr uint32_t green(uint32_t pixel) noexcept
    {
        return (pixel >> 8u) & 0xFFu;
    }
    [[nodiscard]] constexpr uint32_t blue(uint32_t pixel) noexcept
    {
        return (pixel >> 16u) & 0xFFu;
    }

    // Finds the pixels that differ from one color, which are few steps apart in a background.
    class OtherPixels
    {
      public:
        explicit OtherPixels(uint32_t pixel) noexcept : m_pixel(pixel)
        {
            const std::array<uint8_t, 4> one = { static_cast<uint8_t>(red(pixel)), static_cast<uint8_t>(green(pixel)),
                                                 static_cast<uint8_t>(blue(pixel)), 0 };
            const std::array<std::array<uint8_t, 4>, 2> two = { one, one };
            m_two = std::bit_cast<uint64_t>(two);
        }

        // The first of [begin, end), else `end`.
        [[nodiscard]] size_t first(const uint8_t *row, size_t begin, size_t end) const noexcept
        {
            while (begin + STEP <= end && !any(row + (begin * 4)))
            {
                begin += STEP;
            }
            while (begin < end && pixel_at(row, begin) == m_pixel)
            {
                begin++;
            }
            return begin;
        }

        // Behind the last of [begin, end), else `begin`.
        [[nodiscard]] size_t last(const uint8_t *row, size_t begin, size_t end) const noexcept
        {
            while (end >= begin + STEP && !any(row + ((end - STEP) * 4)))
            {
                end -= STEP;
            }
            while (end > begin && pixel_at(row, end - 1) == m_pixel)
            {
                end--;
            }
            return end;
        }

      private:
        static constexpr size_t STEP = 16;

        // Whether any of the STEP pixels is another.
        [[nodiscard]] bool any(const uint8_t *pixels) const noexcept
        {
            constexpr std::array<uint8_t, 8> COLORS = { 255, 255, 255, 0, 255, 255, 255, 0 };
            uint64_t differs = 0;
            for (size_t i = 0; i < STEP / 2; i++)
            {
                uint64_t value = 0;
                std::memcpy(&value, pixels + (i * sizeof value), sizeof value);
                differs |= value ^ m_two;
            }
            return (differs & std::bit_cast<uint64_t>(COLORS)) != 0;
        }

        uint32_t m_pixel;
        uint64_t m_two = 0; // the bytes of two such pixels, in the order of memory
    };
} // namespace palette
