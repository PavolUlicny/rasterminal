#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace kitty
{
    // Eight bytes as a number whose lowest byte comes first in memory, as deflate orders its bits.
    [[nodiscard]] inline uint64_t load_little_endian(const uint8_t *from) noexcept
    {
        uint64_t value = 0;
        if constexpr (std::endian::native == std::endian::little)
        {
            std::memcpy(&value, from, sizeof value);
        }
        else
        {
            for (size_t i = 0; i < sizeof value; i++)
            {
                value |= uint64_t{ from[i] } << (8 * i);
            }
        }
        return value;
    }

    inline void store_little_endian(uint8_t *to, uint64_t value) noexcept
    {
        if constexpr (std::endian::native == std::endian::little)
        {
            std::memcpy(to, &value, sizeof value);
        }
        else
        {
            for (size_t i = 0; i < sizeof value; i++)
            {
                to[i] = static_cast<uint8_t>(value >> (8 * i));
            }
        }
    }
} // namespace kitty
