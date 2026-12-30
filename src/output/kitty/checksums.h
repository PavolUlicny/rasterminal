#pragma once

#include <cstddef>
#include <cstdint>

namespace kitty
{
    // The CRC of a PNG chunk, continued from `crc`, which is 0 at the start.
    [[nodiscard]] uint32_t crc32(uint32_t crc, const uint8_t *bytes, size_t size) noexcept;

    inline constexpr uint32_t ADLER_BASE = 65521;
    inline constexpr uint32_t ADLER_START = 1;

    // The Adler-32 of two parts in a row from the checksum of each and the size of the second.
    [[nodiscard]] uint32_t adler_combine(uint32_t first, uint32_t second, size_t second_size) noexcept;
} // namespace kitty
