#include "src/output/kitty/checksums.h"

#include "src/output/kitty/little_endian.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace
{
    using CrcTable = std::array<std::array<uint32_t, 256>, 16>;

    // CRC_TABLE[n][b] is the CRC of byte b followed by n zero bytes, so sixteen look-ups that do not
    // wait for each other take sixteen bytes. miniz takes a byte at a time.
    constexpr CrcTable make_crc_table()
    {
        CrcTable table{};
        for (uint32_t byte = 0; byte < 256; byte++)
        {
            uint32_t crc = byte;
            for (int bit = 0; bit < 8; bit++)
            {
                crc = (crc >> 1u) ^ ((crc & 1u) != 0 ? 0xEDB88320u : 0u);
            }
            table[0][byte] = crc;
        }
        for (size_t zeros = 1; zeros < table.size(); zeros++)
        {
            for (size_t byte = 0; byte < 256; byte++)
            {
                const uint32_t crc = table[zeros - 1][byte];
                table[zeros][byte] = (crc >> 8u) ^ table[0][crc & 0xFFu];
            }
        }
        return table;
    }

    constexpr CrcTable CRC_TABLE = make_crc_table();
} // namespace

namespace kitty
{
    uint32_t crc32(uint32_t crc, const uint8_t *bytes, size_t size) noexcept
    {
        crc = ~crc;
        for (; size >= 16; size -= 16, bytes += 16)
        {
            const uint64_t first = load_little_endian(bytes) ^ crc;
            const uint64_t second = load_little_endian(bytes + 8);
            crc = 0;
            for (size_t i = 0; i < 8; i++)
            {
                crc ^= CRC_TABLE[15 - i][(first >> (8 * i)) & 0xFFu];
                crc ^= CRC_TABLE[7 - i][(second >> (8 * i)) & 0xFFu];
            }
        }
        for (; size > 0; size--, bytes++)
        {
            crc = (crc >> 8u) ^ CRC_TABLE[0][(crc ^ *bytes) & 0xFFu];
        }
        return ~crc;
    }

    uint32_t adler_combine(uint32_t first, uint32_t second, size_t second_size) noexcept
    {
        // 64 bits: size * low reaches 65520 * 65535.
        const uint64_t size = second_size % ADLER_BASE;
        const uint64_t low = first & 0xFFFFu;
        const uint64_t sum1 = (low + (second & 0xFFFFu) + ADLER_BASE - 1u) % ADLER_BASE;
        const uint64_t sum2 = ((size * low) + (first >> 16u) + (second >> 16u) + ADLER_BASE - size) % ADLER_BASE;
        return static_cast<uint32_t>(sum1 | (sum2 << 16u));
    }
} // namespace kitty
