#pragma once

#include <cstddef>
#include <cstdint>

namespace render
{
    // A finished frame: sRGB-encoded RGBA8 with straight alpha, rows top to bottom. The pixels
    // belong to the backend that returned the image and stay valid until its next `render` or
    // `upload` call or its destruction. On the GPU backend they are the persistently mapped
    // readback buffer, so presenters read them in place and never copy a frame.
    struct Image
    {
        uint32_t width = 0;
        uint32_t height = 0;
        size_t stride = 0; // bytes from one row to the next; at least width * 4
        const uint8_t *pixels = nullptr;
        bool has_alpha = false; // false: every alpha is 255, so a presenter may send RGB

        [[nodiscard]] const uint8_t *row(uint32_t y) const noexcept { return pixels + (y * stride); }
    };
} // namespace render
