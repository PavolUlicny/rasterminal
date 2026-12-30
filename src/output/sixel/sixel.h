#pragma once

// The sixel protocol: registers, the start of an image and its end.

#include "src/terminal/cielab.h"
#include "src/terminal/color.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace sixel
{
    // The pixel rows one line of characters stands for.
    inline constexpr uint32_t BAND_ROWS = 6;

    // The most registers an image uses.
    inline constexpr uint32_t MAX_REGISTERS = 255;

    // A register's channels go from 0 to 100. Rounding to the nearest keeps 0 and 255 exact.
    [[nodiscard]] constexpr uint32_t channel_pct(uint8_t code) noexcept
    {
        return ((uint32_t{ code } * 100u) + 127u) / 255u;
    }

    // The code a percentage stands for. Terminals round on their own and may differ by one.
    [[nodiscard]] constexpr uint8_t channel_from_pct(uint32_t pct) noexcept
    {
        return static_cast<uint8_t>(((pct * 255u) + 50u) / 100u);
    }

    // The nearest color a register can have.
    [[nodiscard]] Color register_color(Lab color) noexcept;

    // `#register;2;r;g;b` in percent.
    void append_register(std::string &out, uint32_t index, Color color);

    // An opaque image: what no pixel covers gets the color of register 0.
    void append_header(std::string &out, uint32_t width, uint32_t height);
    inline constexpr std::string_view FOOTER = "\033\\";
} // namespace sixel
