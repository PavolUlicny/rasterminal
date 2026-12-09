#pragma once

#include <cstdint>
#include <vector>

// The color-difference metric of the parity and reference comparisons (PLAN 9.3).
namespace parity
{
    struct Rgba8View
    {
        uint32_t width = 0;
        uint32_t height = 0;
        const uint8_t *pixels = nullptr; // sRGB RGBA8, straight alpha, tightly packed rows
    };

    struct Limits
    {
        double mean = 0.0;
        double p99 = 0.0;
        double share = 0.0; // of pixels with a difference above 20, as a fraction
    };

    struct DiffStats
    {
        bool identical = false; // every byte equal, alpha included
        double mean = 0.0;
        double p99 = 0.0;
        double max = 0.0;
        double share = 0.0;
    };

    // Per-pixel CIE76 differences and their summary. Sizes must match (checked by the caller).
    // When either image has an alpha below 255, each pixel is compared composited over black and
    // over white, and the larger difference counts. `per_pixel`, when given, receives the
    // differences in row order.
    [[nodiscard]] DiffStats compare(const Rgba8View &a, const Rgba8View &b, std::vector<float> *per_pixel);

    [[nodiscard]] bool within(const DiffStats &stats, const Limits &limits);

    inline constexpr Limits PARITY_LIMITS{ .mean = 0.2, .p99 = 2.0, .share = 0.0003 };
    inline constexpr Limits REFERENCE_LIMITS{ .mean = 0.3, .p99 = 3.0, .share = 0.0005 };
} // namespace parity
