#pragma once

// Where the composite's samples end up: the output image, the tables that encode it, and the planes
// that hold blocks across tile edges.

#include "src/render/cpu/data/tile.h"

#include <bit>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // An sRGB encode to integer codes as a lookup that gives the code of the level's own formula for
    // every float. A display value clamps to [floor, 1], below which every code is 0, and its bits
    // less floor's pick a bucket by their upper bits and an offset by the low `bucket_bits`. Entry
    // b holds the code at the bucket's start shifted left by CODE_SHIFT and, below that, the offset
    // of the first value one code higher, or 2^bucket_bits when the bucket has none: buckets are
    // narrow enough to hold at most one boundary. The last bucket holds 1 alone.
    struct CodeTable
    {
        float floor; // a power of two
        uint32_t bucket_bits;

        [[nodiscard]] constexpr size_t buckets() const noexcept
        {
            return ((std::bit_cast<uint32_t>(1.0f) - std::bit_cast<uint32_t>(floor)) >> bucket_bits) + 1;
        }
    };
    inline constexpr uint32_t CODE_SHIFT = 17;

    // The composite's 8-bit encode_unorm8 (Kernels::fill_encode_table): 13 binades of 128 buckets.
    inline constexpr CodeTable ENCODE_TABLE = { .floor = 0x1p-13f, .bucket_bits = 16 };
    inline constexpr float ENCODE_FLOOR = ENCODE_TABLE.floor;
    inline constexpr size_t ENCODE_BUCKETS = ENCODE_TABLE.buckets();
    // The fields of FXAA's encoded word (Output::encoded; Kernels::fill_word_tables), each
    // floor(srgb_encode(saturate(x)) * top + 0.5): the 11-bit red and green with top 2047 in 16
    // binades of 1024 buckets, the 10-bit blue with top 1023 in 15 binades of 512. Each floor lies
    // below its field's first boundary.
    inline constexpr CodeTable WORD_RG_TABLE = { .floor = 0x1p-16f, .bucket_bits = 13 };
    inline constexpr CodeTable WORD_B_TABLE = { .floor = 0x1p-15f, .bucket_bits = 14 };
    // A word table entry with WORD_EXACT marks a bucket that one step cannot describe, because the
    // level's srgb_encode puts a code out of order next to a boundary; the encode takes its lanes'
    // codes from the formula.
    inline constexpr int32_t WORD_EXACT = 0x10000;
    static_assert(WORD_RG_TABLE.bucket_bits < 16 && WORD_B_TABLE.bucket_bits < 16);
    static_assert(ENCODE_BUCKETS == (13 * 128) + 1 && WORD_RG_TABLE.buckets() == (16 * 1024) + 1);

    // The blue-noise texture dithering reads, NOISE_SIZE texels square, repeated across the output
    // image from its top-left pixel.
    inline constexpr uint32_t NOISE_SIZE = 64;

    // The largest supersample factor (render pixels per output pixel along each axis).
    inline constexpr uint32_t MAX_SUPERSAMPLE = 4;
    // Factors 1, 2 and 4 tile the render tiles with whole blocks. Factor 3 does not: a tile edge
    // at render x = TILE_SIZE k is a block edge only where k is a multiple of 3, so the blocks
    // across the other edges are averaged from seam planes once every tile is done.
    inline constexpr uint32_t SEAM_FACTOR = 3;
    static_assert(TILE_SIZE % 4 == 0 && TILE_SIZE % SEAM_FACTOR != 0);
    // The samples of one seam block.
    inline constexpr uint32_t SEAM_SAMPLES = SEAM_FACTOR * SEAM_FACTOR;

    // The seams among the edges between `tiles` tiles in a row or column.
    constexpr uint32_t seam_count(uint32_t tiles) noexcept
    {
        return tiles <= 1 ? 0 : tiles - 1 - ((tiles - 1) / SEAM_FACTOR);
    }

    // The seam at the tile edge at render coordinate TILE_SIZE `edge`, which must not be a
    // multiple of SEAM_FACTOR, and the edge of a seam.
    constexpr uint32_t seam_of_edge(uint32_t edge) noexcept
    {
        return edge - (edge / SEAM_FACTOR) - 1;
    }
    constexpr uint32_t edge_of_seam(uint32_t seam) noexcept
    {
        return seam + (seam / (SEAM_FACTOR - 1)) + 1;
    }

    // Where the composite's samples end up: the render is `supersample` times the output per axis,
    // and each output pixel averages its block of supersample x supersample render samples.
    struct Output
    {
        uint32_t supersample = 1;
        uint32_t width = 0; // output pixels
        uint32_t height = 0;
        uint8_t *pixels = nullptr; // RGBA8 rows, sRGB-encoded, straight alpha
        size_t stride = 0;
        const int32_t *encode_table = nullptr; // ENCODE_BUCKETS entries
        // Look::dither: the noise texels, row-major, each one word with R in the low byte and A
        // in the high one; null leaves the output undithered.
        const int32_t *noise = nullptr;
        // The composite's samples are premultiplied color and coverage rather than display color.
        bool transparent = false;
        // With FXAA, the average (or at supersample 1 without `alpha`, the composite) writes each
        // output pixel's encoded color here (r in bits 0 to 10, g in 11 to 21 and b in 22 to 31,
        // as floor(e * 2047 + 0.5) and floor(e * 1023 + 0.5)), rows of `width`, and with a
        // transparent background its final alpha code to `alpha`; FXAA reads them and writes
        // `pixels`. Null without FXAA, as are the tables of the word's fields (WORD_RG_TABLE and
        // WORD_B_TABLE).
        int32_t *encoded = nullptr;
        uint8_t *alpha = nullptr;
        const int32_t *word_rg_table = nullptr;
        const int32_t *word_b_table = nullptr;
        // At SEAM_FACTOR, the samples of the blocks that straddle a tile edge, laid out so that a
        // tile writes its share of a seam as one run per channel. Seam column s holds channels * 9
        // * height floats from seam_columns + s times that many, seam row s as many with `width`
        // from seam_rows. Of a seam's blocks, near = (TILE_SIZE edge_of_seam(s)) % SEAM_FACTOR
        // render columns (rows) lie before its edge: one plane of those per channel c (r, g, b,
        // then alpha when transparent), then one of the rest per channel. A column's plane holds
        // its render columns for one render row after another, a row's plane its render rows of
        // the render width. Blocks on both a seam column and a seam row are in the columns. Null at
        // other factors.
        float *seam_columns = nullptr;
        float *seam_rows = nullptr;
    };
} // namespace render::cpu
