#pragma once

// The post kernels of post_isa.cpp, and the encode and dither shade_isa.cpp's composite shares
// with them (tasks/4.7-aa-common.md 3.1 to 3.5). Include it inside a per-ISA source's level
// namespace after shared_math.h, raster.h, shading.h and isa.h; kernels_isa.cpp exports the
// kernels through that level's table.

void RASTERMINAL_KERNEL_CALL
average_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &samples) noexcept;
void RASTERMINAL_KERNEL_CALL average_seam(const Output &output, uint32_t seam, bool row) noexcept;
void RASTERMINAL_KERNEL_CALL fxaa_tile(const Output &output, uint32_t x, uint32_t y) noexcept;
void RASTERMINAL_KERNEL_CALL fill_word_tables(int32_t *rg, int32_t *b) noexcept;

namespace post
{
    // RGBA8 pixels from color and alpha codes, one word each in memory order.
    inline simd::i32x8
    pack(const simd::i32x8 &r, const simd::i32x8 &g, const simd::i32x8 &b, const simd::i32x8 &alpha) noexcept
    {
        if constexpr (std::endian::native == std::endian::little)
        {
            return r | (g << 8) | (b << 16) | (alpha << 24);
        }
        else
        {
            return (r << 24) | (g << 16) | (b << 8) | alpha;
        }
    }

    // Where `value` falls in a table of shape `Shape` (CodeTable): its offset from the floor and
    // its bucket's entry. NaN clamps to the floor and takes code 0, as saturate gives it 0.
    struct TableBucket
    {
        simd::i32x8 offset;
        simd::i32x8 entry;
    };

    template <const CodeTable &Shape>
    inline TableBucket table_bucket(const int32_t *table, const simd::f32x8 &value) noexcept
    {
        const simd::f32x8 clamped = simd::min(simd::max(value, simd::f32x8(Shape.floor)), simd::f32x8(1.0f));
        const simd::i32x8 offset = simd::as_i32(clamped) - std::bit_cast<int32_t>(Shape.floor);
        return { offset, simd::gather(table, offset >> static_cast<int>(Shape.bucket_bits)) };
    }

    template <const CodeTable &Shape> inline simd::i32x8 bucket_code(const TableBucket &bucket) noexcept
    {
        const simd::i32x8 code = bucket.entry >> static_cast<int>(CODE_SHIFT);
        const auto low = static_cast<int32_t>((1U << Shape.bucket_bits) - 1U);
        const auto next = static_cast<int32_t>((1U << CODE_SHIFT) - 1U);
        return simd::select((bucket.offset & low) >= (bucket.entry & next), code + 1, code);
    }

    // wide::encode_unorm8 by Output::encode_table.
    inline simd::i32x8 encode_unorm8(const int32_t *table, const simd::f32x8 &display) noexcept
    {
        return bucket_code<ENCODE_TABLE>(table_bucket<ENCODE_TABLE>(table, display));
    }

    // FXAA's encoded words from the formula, floor(srgb_encode(saturate(x)) * top + 0.5) per field.
    // Defined in post_isa.cpp alone: inline here, it changed GCC's inlining in shade_isa.cpp.
    simd::i32x8 exact_word(const wide::real3 &color) noexcept;

    // FXAA's encoded words (Output::encoded) of encoded colors `color`, from the tables but for
    // lanes in WORD_EXACT buckets.
    inline simd::i32x8 encoded_word(const Output &o, const wide::real3 &color) noexcept
    {
        const TableBucket r = table_bucket<WORD_RG_TABLE>(o.word_rg_table, color.x);
        const TableBucket g = table_bucket<WORD_RG_TABLE>(o.word_rg_table, color.y);
        const TableBucket b = table_bucket<WORD_B_TABLE>(o.word_b_table, color.z);
        const simd::i32x8 word = bucket_code<WORD_RG_TABLE>(r) | (bucket_code<WORD_RG_TABLE>(g) << 11) |
                                 (bucket_code<WORD_B_TABLE>(b) << 22);
        const simd::m32x8 exact = ((r.entry | g.entry | b.entry) & WORD_EXACT) != simd::i32x8(0);
        return simd::any(exact) ? simd::select(exact, exact_word(color), word) : word;
    }

    // Channel `shift` / 8 of noise texels as the dither reads it.
    inline simd::f32x8 noise_channel(const simd::i32x8 &texels, int shift) noexcept
    {
        return simd::to_f32((texels >> shift) & 0xff);
    }
} // namespace post
