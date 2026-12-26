#pragma once

// Texel encodings and mip chains of prepared images.

#include "src/platform/compiler.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prep
{
    [[nodiscard]] size_t texel_size(TexelFormat format);

    // The exact piecewise sRGB decode, not a gamma approximation.
    [[nodiscard]] float srgb_to_linear(float encoded);

    // Where each 8-bit sRGB code from 1 up starts in linear light: the decoded midpoint between it
    // and the code below.
    [[nodiscard]] const std::array<float, 255> &srgb8_steps();

    // The nearest 8-bit sRGB code of a linear value: the number of srgb8_steps() at most `linear`.
    // Non-finite values become 0.
    [[nodiscard]] uint8_t srgb8(float linear);

    // The largest finite half.
    inline constexpr float HALF_MAX = 65504.0f;

    // Round to nearest even; overflow becomes infinity.
    [[nodiscard]] uint16_t float_to_half(float value);
    [[nodiscard]] float half_to_float(uint16_t half);

    // [0, 1] to 8 bits, rounding to nearest; non-finite values become 0.
    [[nodiscard]] uint8_t unorm8(float value);

    // Sets `levels` to the full chain from width by height down to 1 by 1, each level
    // max(1, floor(previous / 2)) on each side, and sizes `texels` to hold it (one layer) with
    // the RGBA8 tail, zeroed. A non-empty `top` holds level 0's texels and becomes `texels`,
    // extended past them with zeros, in place when its capacity allows.
    void lay_out_levels(PreparedImage &image, uint32_t width, uint32_t height, std::vector<uint8_t> top = {});

    struct MipOptions
    {
        // RGBA8 only: R, G and B are sRGB-encoded. They are filtered in linear and encoded back.
        bool srgb = false;
        // RGBA8 only: R, G and B encode a unit vector as n * 0.5 + 0.5, renormalized per texel.
        bool normal = false;
        // Above 0: each level's alpha is scaled so the fraction of texels at or above this
        // cutoff matches level 0's.
        float coverage_cutoff = 0.0f;
    };

    // Fills levels 1 and up from level 0, which `image` holds after lay_out_levels. Box filter,
    // straight (not premultiplied) alpha, every channel filtered linearly. The pool runs rows of
    // large levels; the bytes do not depend on it.
    void generate_mips(PreparedImage &image, const MipOptions &options, platform::ThreadPool *pool);

    // Texels per range when rows run on the pool. Texture jobs run a few at a time
    // (prepare_textures), so one image's rows must spread over the pool: against 65536 this took
    // 45 ms off Sponza's startup.
    inline constexpr size_t ROW_CHUNK_TEXELS = 16384;

    // One copy of the body serves both ways for_rows runs it, so the bytes do not depend on the pool.
    template <class Body> RASTERMINAL_ONE_COPY void row_range(const Body &body, size_t begin, size_t end)
    {
        body(begin, end);
    }

    // Calls body(first_row, end_row) over [0, rows), on the pool when the rows hold enough texels
    // to be worth splitting.
    template <class Body> void for_rows(platform::ThreadPool *pool, uint32_t rows, uint32_t width, const Body &body)
    {
        const size_t grain = std::max<size_t>(1, ROW_CHUNK_TEXELS / std::max<uint32_t>(width, 1));
        if (pool == nullptr || rows <= grain)
        {
            row_range(body, 0, rows);
            return;
        }
        pool->parallel_for(rows, grain, [&](size_t begin, size_t end, size_t) { row_range(body, begin, end); });
    }
} // namespace prep
