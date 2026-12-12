#pragma once

// The post kernels of post_isa.cpp, and the encode and dither shade_isa.cpp's composite shares
// with them (tasks/4.7-aa-common.md 3.1 to 3.5). Include it inside a per-ISA source's level
// namespace after shared_math.h, raster.h, shading.h and isa.h; kernels_isa.cpp exports the
// kernels through that level's table.

void RASTERMINAL_KERNEL_CALL
average_tile(const ShadeFrame &frame, const TileJob &tile, const TileRadiance &samples) noexcept;
void RASTERMINAL_KERNEL_CALL average_seam(const Output &output, uint32_t seam, bool row) noexcept;
void RASTERMINAL_KERNEL_CALL fxaa_tile(const Output &output, uint32_t x, uint32_t y) noexcept;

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

    // wide::encode_unorm8 by Output::encode_table. NaN clamps to ENCODE_FLOOR and takes code 0, as
    // saturate gives it 0.
    inline simd::i32x8 encode_unorm8(const int32_t *table, const simd::f32x8 &display) noexcept
    {
        const simd::f32x8 clamped = simd::min(simd::max(display, simd::f32x8(ENCODE_FLOOR)), simd::f32x8(1.0f));
        const simd::i32x8 offset = simd::as_i32(clamped) - std::bit_cast<int32_t>(ENCODE_FLOOR);
        const simd::i32x8 entry = simd::gather(table, offset >> 16);
        const simd::i32x8 code = entry >> 17;
        return simd::select((offset & 0xffff) >= (entry & 0x1ffff), code + 1, code);
    }

    // The noise texels under output pixels (x, y).
    inline simd::i32x8 noise_at(const int32_t *noise, const simd::i32x8 &x, const simd::i32x8 &y) noexcept
    {
        static_assert(NOISE_SIZE == 64);
        return simd::gather(noise, ((y & 63) << 6) | (x & 63));
    }

    // Channel `shift` / 8 of noise texels as the dither reads it.
    inline simd::f32x8 noise_channel(const simd::i32x8 &texels, int shift) noexcept
    {
        return simd::to_f32((texels >> shift) & 0xff);
    }

    // An averaged block's encoded output (3.1, 3.2): FXAA off, its RGBA8 pixel; on, its encoded
    // word, with its alpha code beside it.
    struct Finished
    {
        simd::i32x8 word;
        simd::i32x8 alpha;
    };

    // Finishes the blocks of output pixels (x, y) from the sums of their samples in 3.2's order:
    // display color, or premultiplied color and coverage when transparent.
    inline Finished finish_blocks(
        const Output &o,
        const wide::real3 &sum,
        const simd::f32x8 &sum_alpha,
        const simd::i32x8 &x,
        const simd::i32x8 &y
    ) noexcept
    {
        const simd::f32x8 scale(1.0f / static_cast<float>(o.supersample * o.supersample));
        wide::real3 color = sum * scale;
        simd::i32x8 alpha(255);
        if (o.transparent)
        {
            const simd::f32x8 mean = sum_alpha * scale;
            const simd::m32x8 visible = mean >= (1.0f / 255.0f);
            const simd::f32x8 divisor = simd::select(visible, sum_alpha, simd::f32x8(1.0f));
            color = wide::select(visible, sum / divisor, wide::real3(0.0f));
            alpha = simd::trunc_to_i32(
                simd::select(visible, wide::floor((wide::saturate(mean) * 255.0f) + 0.5f), simd::f32x8(0.0f))
            );
        }
        if (o.encoded != nullptr)
        {
            const auto field = [](const simd::f32x8 &value, float top)
            { return simd::trunc_to_i32(wide::floor((wide::srgb_encode(wide::saturate(value)) * top) + 0.5f)); };
            return { field(color.x, 2047.0f) | (field(color.y, 2047.0f) << 11) | (field(color.z, 1023.0f) << 22),
                     alpha };
        }
        if (o.noise == nullptr)
        {
            return { pack(
                         encode_unorm8(o.encode_table, color.x), encode_unorm8(o.encode_table, color.y),
                         encode_unorm8(o.encode_table, color.z), alpha
                     ),
                     alpha };
        }
        const simd::i32x8 texels = noise_at(o.noise, x, y);
        const auto channel = [&](const simd::f32x8 &value, int shift)
        { return simd::trunc_to_i32(wide::encode_unorm8_dithered(value, noise_channel(texels, shift))); };
        return { pack(channel(color.x, 0), channel(color.y, 8), channel(color.z, 16), alpha), alpha };
    }

    // Stores the first `count` lanes of `finished` at output pixels x0 to x0 + count - 1 of row y:
    // pixels without FXAA, the encoded and alpha planes with it.
    inline void store_row(const Output &o, uint32_t x0, uint32_t y, uint32_t count, const Finished &finished) noexcept
    {
        alignas(32) int32_t words[8];
        simd::store(words, finished.word);
        if (o.encoded == nullptr)
        {
            std::memcpy(o.pixels + (size_t{ y } * o.stride) + (size_t{ x0 } * 4), words, size_t{ count } * 4);
            return;
        }
        std::memcpy(o.encoded + (size_t{ y } * o.width) + x0, words, size_t{ count } * 4);
        if (o.alpha != nullptr)
        {
            alignas(32) int32_t alpha[8];
            simd::store(alpha, finished.alpha);
            uint8_t *out = o.alpha + (size_t{ y } * o.width) + x0;
            for (uint32_t l = 0; l < count; ++l)
            {
                out[l] = static_cast<uint8_t>(alpha[l]);
            }
        }
    }
} // namespace post
