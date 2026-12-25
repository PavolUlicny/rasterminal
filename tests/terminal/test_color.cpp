#include "src/terminal/color.h"
#include "tests/test.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// quantize_256: nearest CIELAB entry through the 64^3 LUT
// Results use cube/ramp indices 16..255, with exact palette colours fixed to themselves.

namespace
{
    // The 240 addressable xterm-256 palette RGB values, indexed 0..239 (palette index 16 + j).
    Color palette_entry(int j)
    {
        if (j < 216)
        {
            auto val = [](int l) { return static_cast<uint8_t>(l == 0 ? 0 : 55 + (40 * l)); };
            return { val(j / 36), val((j / 6) % 6), val(j % 6) };
        }
        const auto v = static_cast<uint8_t>(8 + (10 * (j - 216)));
        return { v, v, v };
    }

    // Independent double-precision CIELAB (D65) reference for validating the float LUT builder.
    void cielab_ref(double r8, double g8, double b8, double out[3])
    {
        auto lin = [](double v)
        {
            v /= 255.0;
            return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
        };
        const double r = lin(r8);
        const double g = lin(g8);
        const double b = lin(b8);
        const double x = ((0.4124564 * r) + (0.3575761 * g) + (0.1804375 * b)) / 0.95047;
        const double y = (0.2126729 * r) + (0.7151522 * g) + (0.0721750 * b);
        const double z = ((0.0193339 * r) + (0.1191920 * g) + (0.9503041 * b)) / 1.08883;
        auto f = [](double t) { return t > 216.0 / 24389.0 ? std::cbrt(t) : (((24389.0 / 27.0) * t) + 16.0) / 116.0; };
        const double fx = f(x);
        const double fy = f(y);
        const double fz = f(z);
        out[0] = (116.0 * fy) - 16.0;
        out[1] = 500.0 * (fx - fy);
        out[2] = 200.0 * (fy - fz);
    }
} // namespace

TEST(color, quantize_256_grey_ramp_exact)
{
    // Exact ramp values map to 232+k; 160 instead maps to ramp 158.
    ASSERT_EQ(static_cast<int>(quantize_256({ 8, 8, 8 })), 232);
    ASSERT_EQ(static_cast<int>(quantize_256({ 238, 238, 238 })), 255);
    ASSERT_EQ(static_cast<int>(quantize_256({ 160, 160, 160 })), 247);
}

TEST(color, quantize_256_grey_beats_cube)
{
    // A near-grey colour is perceptually nearest the ramp (grey 128 here, via the centre-nearest
    // scan: this colour's cell (32,32,31) holds no palette entry, so the exact overwrite is not
    // what decides it).
    ASSERT_EQ(static_cast<int>(quantize_256({ 130, 128, 126 })), 244);
}

TEST(color, quantize_256_cube_beats_grey)
{
    // A saturated colour is perceptually nearest a cube cell, (175,0,0) here.
    ASSERT_EQ(static_cast<int>(quantize_256({ 200, 50, 50 })), 124);
}

TEST(color, quantize_256_dark_colors_keep_hue)
{
    // CIELAB keeps dark green and brown chromatic where squared RGB chose grey.
    // Their runner-up margin is at least 0.47 deltaE, well above float noise.
    ASSERT_EQ(static_cast<int>(quantize_256({ 60, 90, 60 })), 65); // cube (95,135,95), green
    ASSERT_EQ(static_cast<int>(quantize_256({ 90, 55, 40 })), 95); // cube (135,95,95), rust
}

TEST(color, quantize_256_palette_exact_idempotent)
{
    // Every addressable palette colour must map to itself (the builder's exact-cell override):
    // palette-exact pixels, backgrounds above all, must never wash to a neighbouring entry.
    for (int j = 0; j < 240; ++j)
    {
        ASSERT_EQ(static_cast<int>(quantize_256(palette_entry(j))), 16 + j);
    }
}

TEST(color, quant256_idx_packed_matches_color_form)
{
    // Both forms only shift and mask, so every value of one channel between neighbours of all
    // zeros and all ones shows a bit that lands in the wrong place. The reserved top byte is ignored.
    for (uint32_t channel = 0; channel < 3; channel++)
    {
        for (const uint32_t others : { 0x000000u, 0xFFFFFFu })
        {
            for (uint32_t value = 0; value < 256; value++)
            {
                const uint32_t shift = 8 * channel;
                const uint32_t packed = (others & ~(0xFFu << shift)) | (value << shift);
                const Color c{ static_cast<uint8_t>(packed), static_cast<uint8_t>(packed >> 8u),
                               static_cast<uint8_t>(packed >> 16u) };
                ASSERT_EQ(quant256_idx_packed(packed), quant256_idx(c));
                ASSERT_EQ(quant256_idx_packed(packed | 0xFF000000u), quant256_idx(c));
            }
        }
    }
}

TEST(color, quant256_palette_entry_matches_reference)
{
    // The exported table (color.h) against this file's independent copy of the xterm formulas:
    // 256-color output and the quantizer's exact round trips depend on the export, so a drift
    // here would shift every palette colour while the quantizer tests stay green.
    ASSERT_TRUE(quant256_palette_entry(0) == Color(0, 0, 0));
    ASSERT_TRUE(quant256_palette_entry(215) == Color(255, 255, 255));
    ASSERT_TRUE(quant256_palette_entry(216) == Color(8, 8, 8));
    ASSERT_TRUE(quant256_palette_entry(239) == Color(238, 238, 238));
    for (int j = 0; j < 240; ++j)
    {
        ASSERT_TRUE(quant256_palette_entry(j) == palette_entry(j));
    }
}

TEST(color, quantize_256_matches_cielab_reference)
{
    // Exhaustively compare all 64^3 cells with independent double-precision CIELAB.
    // Compare distances rather than indices so float-vs-double near-ties remain stable.
    double pal_lab[240][3];
    for (int j = 0; j < 240; ++j)
    {
        const Color p = palette_entry(j);
        cielab_ref(p.r, p.g, p.b, pal_lab[j]);
    }
    std::vector<int> owner(QUANT256_LUT_SIZE, -1); // cell -> contained palette entry (0..239)
    for (int j = 0; j < 240; ++j)
    {
        owner[quant256_idx(palette_entry(j))] = j;
    }

    const auto &lut = quant256_lut();
    for (int r = 0; r < 64; ++r)
    {
        for (int g = 0; g < 64; ++g)
        {
            for (int b = 0; b < 64; ++b)
            {
                const size_t idx =
                    (static_cast<size_t>(r) << 12u) | (static_cast<size_t>(g) << 6u) | static_cast<size_t>(b);
                const int chosen = static_cast<int>(lut[idx]) - 16;
                ASSERT_TRUE(chosen >= 0 && chosen < 240);
                if (owner[idx] >= 0)
                {
                    ASSERT_EQ(chosen, owner[idx]);
                    continue;
                }
                double c[3];
                cielab_ref((4.0 * r) + 1.5, (4.0 * g) + 1.5, (4.0 * b) + 1.5, c);
                auto sq = [&c](const double p[3])
                {
                    const double dl = p[0] - c[0];
                    const double da = p[1] - c[1];
                    const double db = p[2] - c[2];
                    return (dl * dl) + (da * da) + (db * db);
                };
                double best = std::numeric_limits<double>::max();
                for (const auto &p : pal_lab)
                {
                    best = std::min(best, sq(p));
                }
                ASSERT_TRUE(sq(pal_lab[chosen]) <= best + 1e-2);
            }
        }
    }
}
