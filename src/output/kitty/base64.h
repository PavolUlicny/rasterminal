#pragma once

#include <cstddef>
#include <cstdint>

namespace kitty
{
    // Characters for `bytes` bytes, padding included.
    [[nodiscard]] constexpr size_t base64_length(size_t bytes) noexcept
    {
        return (bytes + 2) / 3 * 4;
    }

    // Writes base64_length(size) characters. The same ones as append_base64 (kitty_query.h), which
    // is for short texts.
    using Base64Encoder = void (*)(const uint8_t *from, size_t size, char *to) noexcept;

    // The encoder of the level Highway picks: call it inside simd::at.
    [[nodiscard]] Base64Encoder dispatched_base64();
} // namespace kitty
