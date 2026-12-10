#pragma once

#include "src/render/image.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// An RGBA8 image for presenter tests. Rows may carry padding past width * 4, filled with a
// byte no test paints, so a presenter that reads the padding as pixels shows up.
struct TestImage
{
    uint32_t width = 0;
    uint32_t height = 0;
    size_t stride = 0;
    bool alpha = false;
    std::vector<uint8_t> bytes;

    static constexpr uint8_t PADDING = 0xEE;

    TestImage(uint32_t w, uint32_t h, size_t row_padding = 0)
        : width(w), height(h), stride((static_cast<size_t>(w) * 4u) + row_padding), bytes(stride * h, PADDING)
    {
        fill(0, 0, 0);
    }

    void set(uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255)
    {
        uint8_t *p = bytes.data() + (y * stride) + (static_cast<size_t>(x) * 4u);
        p[0] = r;
        p[1] = g;
        p[2] = b;
        p[3] = a;
    }

    void fill(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255)
    {
        const std::array<uint8_t, 4> pixel = { r, g, b, a };
        for (size_t y = 0; y < height; y++)
        {
            uint8_t *row = bytes.data() + (y * stride);
            for (size_t x = 0; x < width; x++)
            {
                std::memcpy(row + (x * 4u), pixel.data(), pixel.size());
            }
        }
    }

    [[nodiscard]] const uint8_t *at(uint32_t x, uint32_t y) const
    {
        return bytes.data() + (y * stride) + (static_cast<size_t>(x) * 4u);
    }

    [[nodiscard]] render::Image view() const { return { width, height, stride, bytes.data(), alpha }; }
};
