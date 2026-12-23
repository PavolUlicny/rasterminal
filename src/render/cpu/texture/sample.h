#if defined(RT_TEXTURE_SAMPLE_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_TEXTURE_SAMPLE_H
#undef RT_TEXTURE_SAMPLE_H
#else
#define RT_TEXTURE_SAMPLE_H
#endif

// The filters of the CPU's textures, LANES texels at a time. RGBA8 is filtered in integers
// (simd/texel.h), several images with one footprint at once, and each lane may read images of its own.
// 16-bit and float images are filtered in floats, one image at a time for all lanes.
// Needs: data/materials.h, src/platform/compiler.h, src/prep/material.h, src/prep/prepared_scene.h, <array>

#include "src/render/cpu/texture/footprint.h" // IWYU pragma: export
#include "src/render/cpu/texture/half.h"      // IWYU pragma: export

namespace texture
{
    // The most images one call filters.
    inline constexpr size_t MAX_IMAGES = SHADE_SLOTS;

    // The texels at `c` of `count` RGBA8 images that share sizes and a sampler. words(i) gives image i:
    // a function of the lane that returns its words. Bit i of `srgb` decodes image i from sRGB, as the
    // GPU's sRGB views do.
    template <class Images, class Words>
    RASTERMINAL_NOINLINE void sample_rgba8(
        const prep::Sampler &sampler,
        const Images &images,
        const Coords &c,
        size_t count,
        uint32_t srgb,
        const Words &words,
        wide::real4 *out
    ) noexcept
    {
        std::array<simd::LinearSum, MAX_IMAGES> linear;
        std::array<simd::SrgbSum, MAX_IMAGES> decoded;
        const auto decodes = [srgb](size_t i) { return ((srgb >> i) & 1U) != 0; };
        for (size_t i = 0; i < count; ++i)
        {
            decodes(i) ? decoded[i].clear() : linear[i].clear();
        }
        const uint32_t all = (1U << count) - 1;
        for_quads(
            sampler, images, c,
            [&](const simd::TexelQuad &quad) SIMD_LAMBDA
            {
                if ((srgb & all) != all)
                {
                    const simd::LinearSum::Weights weights(quad);
                    for (size_t i = 0; i < count; ++i)
                    {
                        if (!decodes(i))
                        {
                            linear[i].add(words(i), quad, weights);
                        }
                    }
                }
                if ((srgb & all) != 0)
                {
                    const simd::SrgbSum::Weights weights(quad);
                    for (size_t i = 0; i < count; ++i)
                    {
                        if (decodes(i))
                        {
                            decoded[i].add(words(i), quad, weights);
                        }
                    }
                }
            }
        );
        for (size_t i = 0; i < count; ++i)
        {
            f32v v[4];
            decodes(i) ? decoded[i].result(v) : linear[i].result(v);
            out[i] = { v[0], v[1], v[2], v[3] };
        }
    }

    // Channel `channel`, R to A, of the texels at `c` of an RGBA8 image, as stored. words(l) gives lane
    // l's words.
    template <class Images, class Words>
    RASTERMINAL_NOINLINE f32v sample_channel(
        const prep::Sampler &sampler, const Images &images, const Coords &c, prep::Channel channel, const Words &words
    ) noexcept
    {
        simd::ChannelSum sum(static_cast<int>(channel));
        for_quads(sampler, images, c, [&](const simd::TexelQuad &quad) SIMD_LAMBDA { sum.add(words, quad); });
        return sum.result();
    }

    // The texels `at` of an image in any format but RGBA8.
    template <prep::TexelFormat Format> wide::real4 fetch(const int32_t *words, const i32v &at) noexcept
    {
        if constexpr (Format == prep::TexelFormat::RGBA32F)
        {
            const i32v first = at * 4;
            return { simd::as_f32(simd::gather(words, first)), simd::as_f32(simd::gather(words, first + 1)),
                     simd::as_f32(simd::gather(words, first + 2)), simd::as_f32(simd::gather(words, first + 3)) };
        }
        else
        {
            const simd::Pair<i32v> two = simd::gather_pair(words, at * 2);
            const simd::Pair<i32v> rg = simd::unpack16(two.first);
            const simd::Pair<i32v> ba = simd::unpack16(two.second);
            if constexpr (Format == prep::TexelFormat::RGBA16F)
            {
                return { half_to_float(rg.first), half_to_float(rg.second), half_to_float(ba.first),
                         half_to_float(ba.second) };
            }
            else
            {
                constexpr float scale = 1.0f / 65535.0f;
                return { simd::to_f32(rg.first) * scale, simd::to_f32(rg.second) * scale,
                         simd::to_f32(ba.first) * scale, simd::to_f32(ba.second) * scale };
            }
        }
    }

    // The texels at `c` of an image in format Format.
    template <prep::TexelFormat Format>
    RASTERMINAL_NOINLINE wide::real4
    sample_float(const ShadeTexture &image, const int32_t *words, const Coords &c) noexcept
    {
        wide::real4 sum(0.0f);
        for_quads(
            image.sampler, OneImage(image), c,
            [&](const simd::TexelQuad &quad) SIMD_LAMBDA
            {
                const f32v right = simd::to_f32(quad.across) * (1.0f / 256.0f);
                const f32v left = 1.0f - right;
                // Texels of weight 0 stay out: they may be infinite.
                const auto add = [&](const i32v &at, const f32v &weight) SIMD_LAMBDA
                {
                    const m32v some = weight > 0.0f;
                    const wide::real4 texel = fetch<Format>(words, at);
                    sum.x = sum.x + simd::select(some, texel.x * weight, f32v(0.0f));
                    sum.y = sum.y + simd::select(some, texel.y * weight, f32v(0.0f));
                    sum.z = sum.z + simd::select(some, texel.z * weight, f32v(0.0f));
                    sum.w = sum.w + simd::select(some, texel.w * weight, f32v(0.0f));
                };
                const auto row = [&](const i32v &first, const i32v &second, const f32v &weight) SIMD_LAMBDA
                {
                    add(first, weight * left);
                    add(quad.any_split ? simd::select(quad.split, second, first + 1) : first + 1, weight * right);
                };
                row(quad.top, quad.top_right, simd::to_f32(quad.high));
                row(quad.bottom, quad.bottom_right, simd::to_f32(quad.low));
            }
        );
        constexpr float scale = 1.0f / simd::TEXEL_ONE;
        return { sum.x * scale, sum.y * scale, sum.z * scale, sum.w * scale };
    }

    // The texels at `c` of the image whose words are `words` and whose sampler, format and levels are
    // `image`'s. `srgb` decodes RGBA8 color. 16-bit images read as sRGB were decoded to linear by prep.
    inline wide::real4
    sample_image(const ShadeTexture &image, const int32_t *words, const Coords &c, bool srgb) noexcept
    {
        switch (image.format)
        {
        case prep::TexelFormat::RGBA8:
        {
            wide::real4 out;
            sample_rgba8(
                image.sampler, OneImage(image), c, 1, srgb ? 1U : 0U,
                [words](size_t /*i*/) { return [words](int /*lane*/) { return words; }; }, &out
            );
            return out;
        }
        case prep::TexelFormat::RGBA16:
            return sample_float<prep::TexelFormat::RGBA16>(image, words, c);
        case prep::TexelFormat::RGBA16F:
            return sample_float<prep::TexelFormat::RGBA16F>(image, words, c);
        case prep::TexelFormat::RGBA32F:
            break;
        }
        return sample_float<prep::TexelFormat::RGBA32F>(image, words, c);
    }
} // namespace texture

#endif
