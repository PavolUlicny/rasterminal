#pragma once

// The colors a picture is shown with, fitted in CIELAB. Nothing here knows how the colors reach the
// terminal.

#include "src/terminal/cielab.h"
#include "src/terminal/color.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace palette
{
    // One less than a byte has values, since the mapping needs one for no color.
    inline constexpr size_t MAX_COLORS = 255;

    // The green codes of a pixel and those two to each side differ by at most this in a smooth area.
    // Sampling and mapping have to agree on it.
    inline constexpr uint32_t SMOOTH_RANGE = 2;

    // Colors as arrays per coordinate, which the compiler's vectors want.
    struct LabColors
    {
        std::array<float, MAX_COLORS> L{};
        std::array<float, MAX_COLORS> a{};
        std::array<float, MAX_COLORS> b{};

        [[nodiscard]] Lab operator[](size_t index) const noexcept { return { L[index], a[index], b[index] }; }
    };

    struct Palette
    {
        std::vector<Color> colors;
        LabColors lab;                      // the same
        std::optional<uint32_t> background; // the pixels that get color 0, and nothing else does

        // The first color other pixels may take.
        [[nodiscard]] size_t first() const noexcept { return background ? 1 : 0; }
    };

    // The color to show for a point in CIELAB: the nearest one the output can express.
    using Round = Color (*)(Lab);

    [[nodiscard]] inline float squared_distance(Lab x, Lab y) noexcept
    {
        const float L = x.L - y.L;
        const float a = x.a - y.a;
        const float b = x.b - y.b;
        return (L * L) + (a * a) + (b * b);
    }

    // srgb_to_linear for every code.
    [[nodiscard]] const std::array<float, 256> &linear_light() noexcept;

    // The linear light of a code between two whole ones, and its slope there.
    struct LinearLight
    {
        float value;
        float slope;
    };
    [[nodiscard]] inline LinearLight linear_light_at(float code) noexcept
    {
        const std::array<float, 256> &table = linear_light();
        const size_t below = std::min(static_cast<size_t>(code), size_t{ 254 });
        const float slope = table[below + 1] - table[below];
        return { .value = table[below] + (slope * (code - static_cast<float>(below))), .slope = slope };
    }

    [[nodiscard]] Lab lab_of_pixel(uint32_t pixel) noexcept;
} // namespace palette
