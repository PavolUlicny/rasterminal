#include "src/import/decode/image_decode.h"

#include "src/import/byte_reader.h"
#include "src/import/decode/dds.h"
#include "src/import/decode/exr.h"
#include "src/import/decode/ktx2.h"
#include "src/import/decode/webp.h"
#include "src/scene/image.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Radiance HDR decodes in decode_radiance.
#define STBI_NO_HDR
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace importer
{
    namespace
    {
        // stb_image widens one channel to gray and two to gray with alpha.
        scene::SourceChannels stb_channels(int channels) noexcept
        {
            switch (channels)
            {
            case 1:
                return scene::SourceChannels::Gray;
            case 2:
                return scene::SourceChannels::GrayAlpha;
            case 3:
                return scene::SourceChannels::RGB;
            default:
                return scene::SourceChannels::RGBA;
            }
        }

        constexpr uint8_t kKtx2Identifier[] = {
            0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A
        };

        bool has_ktx2_identifier(const uint8_t *data, size_t size)
        {
            return size >= sizeof(kKtx2Identifier) && std::memcmp(data, kKtx2Identifier, sizeof(kKtx2Identifier)) == 0;
        }

        bool has_webp_header(const uint8_t *data, size_t size)
        {
            return size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0;
        }

        // Worker threads have no exception boundary, so even reporting OOM must not throw.
        void set_oom(std::string &error) noexcept
        {
            try
            {
                error = "out of memory";
            }
            catch (const std::bad_alloc &)
            {
                error.clear();
            }
        }

        // Netpbm's whitespace, as C's isspace in the C locale.
        constexpr bool is_pnm_space(uint8_t c) noexcept
        {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
        }

        bool is_binary_pnm(const uint8_t *data, size_t size)
        {
            return size >= 3 && data[0] == 'P' && (data[1] == '5' || data[1] == '6') &&
                   (is_pnm_space(data[2]) || data[2] == '#');
        }

        // Binary PGM (P5) and PPM (P6). stb_image copies 16-bit samples, which Netpbm stores
        // big-endian, in file order and leaves a maxval below the format's maximum unscaled, so
        // these decode here: samples scale to the full 8- or 16-bit range.
        bool decode_pnm(const uint8_t *data, size_t size, scene::Image &image, std::string &error)
        {
            const size_t channels = data[1] == '6' ? 3 : 1;
            size_t at = 2;
            // A comment runs from '#' up to, not over, the line end.
            const auto skip_comment = [&]
            {
                while (at < size && data[at] != '\n' && data[at] != '\r')
                {
                    at++;
                }
            };
            const auto skip_space = [&]
            {
                while (at < size)
                {
                    if (data[at] == '#')
                    {
                        skip_comment();
                    }
                    else if (is_pnm_space(data[at]))
                    {
                        at++;
                    }
                    else
                    {
                        return;
                    }
                }
            };
            const auto number = [&](uint32_t &value)
            {
                skip_space();
                value = 0;
                const size_t start = at;
                while (at < size && data[at] >= '0' && data[at] <= '9' && at - start < 9)
                {
                    value = (value * 10) + static_cast<uint32_t>(data[at] - '0');
                    at++;
                }
                return at > start && (at == size || data[at] < '0' || data[at] > '9');
            };
            uint32_t width = 0;
            uint32_t height = 0;
            uint32_t maxval = 0;
            if (!number(width) || !number(height) || !number(maxval) || width == 0 || height == 0 || maxval == 0 ||
                maxval > 65535)
            {
                error = "PNM header is not valid";
                return false;
            }
            // Exactly one whitespace byte separates the maxval from the raster, and a comment may
            // come between them, as libnetpbm reads it: the comment's line end is that byte.
            if (at < size && data[at] == '#')
            {
                skip_comment();
            }
            if (at >= size || !is_pnm_space(data[at]))
            {
                error = "PNM header is not valid";
                return false;
            }
            at++;

            const size_t sample_bytes = maxval > 255 ? 2 : 1;
            size_t pixels = 0;
            size_t raster = 0;
            size_t out_bytes = 0;
            if (!checked_mul(static_cast<size_t>(width), height, pixels) ||
                !checked_mul(pixels, channels * sample_bytes, raster) ||
                !checked_mul(pixels, 4 * sample_bytes, out_bytes))
            {
                error = "image too large";
                return false;
            }
            if (size - at < raster)
            {
                error = "PNM data truncated";
                return false;
            }

            // On 32-bit hosts the output can pass what a vector holds, where resize would throw
            // length_error rather than bad_alloc.
            std::vector<uint8_t> out;
            if (out_bytes > out.max_size())
            {
                error = "image too large";
                return false;
            }
            try
            {
                out.resize(out_bytes);
            }
            catch (const std::bad_alloc &)
            {
                set_oom(error);
                return false;
            }
            const uint8_t *in = data + at;
            const uint32_t full = sample_bytes == 2 ? 65535 : 255;
            for (size_t p = 0; p < pixels; p++)
            {
                uint32_t rgb[3] = {};
                for (size_t c = 0; c < channels; c++)
                {
                    const uint8_t *sample = in + (((p * channels) + c) * sample_bytes);
                    const uint32_t value = sample_bytes == 2 ? ((uint32_t{ sample[0] } << 8U) | sample[1]) : sample[0];
                    if (value > maxval)
                    {
                        error = "PNM sample " + std::to_string(value) + " exceeds maxval " + std::to_string(maxval);
                        return false;
                    }
                    rgb[c] = ((value * full) + (maxval / 2)) / maxval;
                }
                const uint32_t texel[4] = { rgb[0], channels == 3 ? rgb[1] : rgb[0], channels == 3 ? rgb[2] : rgb[0],
                                            full };
                for (size_t c = 0; c < 4; c++)
                {
                    if (sample_bytes == 2)
                    {
                        const auto component = static_cast<uint16_t>(texel[c]);
                        std::memcpy(out.data() + (((p * 4) + c) * 2), &component, sizeof(component));
                    }
                    else
                    {
                        out[(p * 4) + c] = static_cast<uint8_t>(texel[c]);
                    }
                }
            }

            image.format = sample_bytes == 2 ? scene::PixelFormat::RGBA16 : scene::PixelFormat::RGBA8;
            image.levels.clear();
            image.levels.push_back(scene::ImageLevel{ width, height, std::move(out) });
            image.source_channels = channels == 3 ? scene::SourceChannels::RGB : scene::SourceChannels::Gray;
            image.declared_space = scene::ColorSpace::Unknown;
            return true;
        }

        // The bytes of the chain prep builds on a decoded level: every level down to 1 by 1 and
        // the 4-byte RGBA8 tail (prep::lay_out_levels). With this capacity prep extends the
        // decoded buffer in place instead of copying level 0 into a new one.
        size_t chain_capacity(uint32_t width, uint32_t height, size_t texel_bytes)
        {
            size_t total = 4;
            for (;;)
            {
                total += size_t{ width } * height * texel_bytes;
                if (width == 1 && height == 1)
                {
                    return total;
                }
                width = std::max(1u, width / 2);
                height = std::max(1u, height / 2);
            }
        }

        // A level of `width` by `height` texels of `texel_bytes`, with room for the chain prep
        // builds on it. On 32-bit hosts a chain past max_size would throw length_error, so it gets
        // no room.
        std::vector<uint8_t> level_buffer(uint32_t width, uint32_t height, size_t texel_bytes)
        {
            std::vector<uint8_t> pixels;
            const size_t capacity = chain_capacity(width, height, texel_bytes);
            if (capacity <= pixels.max_size())
            {
                pixels.reserve(capacity);
            }
            return pixels;
        }

        bool starts_with(std::span<const uint8_t> bytes, std::string_view text)
        {
            return bytes.size() >= text.size() && std::memcmp(bytes.data(), text.data(), text.size()) == 0;
        }

        bool same(std::span<const uint8_t> bytes, std::string_view text)
        {
            return bytes.size() == text.size() && starts_with(bytes, text);
        }

        // stb_image's test, the newline included.
        bool is_radiance(const uint8_t *data, size_t size)
        {
            const std::span<const uint8_t> bytes(data, size);
            return starts_with(bytes, "#?RADIANCE\n") || starts_with(bytes, "#?RGBE\n");
        }

        // Radiance HDR's resolution line, "-Y height +X width" (rows top to bottom, columns left
        // to right; stb_image reads no other orientation). Each number as strtol reads it: blanks,
        // an optional plus, digits. Anything after the width is ignored, as stb_image ignores it.
        bool radiance_resolution(std::span<const uint8_t> line, uint32_t &width, uint32_t &height)
        {
            size_t at = 0;
            const auto literal = [&](std::string_view text)
            {
                if (!starts_with(line.subspan(at), text))
                {
                    return false;
                }
                at += text.size();
                return true;
            };
            // Nine digits cannot overflow, and more are past stb_image's limit, 1 << 24.
            const auto number = [&](uint32_t &value)
            {
                while (at < line.size() && (line[at] == ' ' || (line[at] >= '\t' && line[at] <= '\r')))
                {
                    at++;
                }
                if (at < line.size() && line[at] == '+')
                {
                    at++;
                }
                const size_t start = at;
                value = 0;
                while (at < line.size() && line[at] >= '0' && line[at] <= '9' && at - start < 9)
                {
                    value = (value * 10) + static_cast<uint32_t>(line[at] - '0');
                    at++;
                }
                return at > start && (at == line.size() || line[at] < '0' || line[at] > '9');
            };
            if (!literal("-Y ") || !number(height))
            {
                return false;
            }
            while (at < line.size() && line[at] == ' ')
            {
                at++;
            }
            return literal("+X ") && number(width);
        }

        // RGBE to float as stb_image converts it, c * 2^(e - 136), exact for every byte pair: the
        // smallest nonzero product, 2^-135, is a float subnormal. e = 0 is black.
        const std::array<float, 256> &rgbe_scales()
        {
            static const std::array<float, 256> table = []
            {
                std::array<float, 256> out{};
                for (int e = 1; e < 256; ++e)
                {
                    out[static_cast<size_t>(e)] = std::ldexp(1.0f, e - 136);
                }
                return out;
            }();
            return table;
        }

        // Radiance RGBE (.hdr), to the floats stb_image gives for every file it reads correctly.
        // Scanlines are all flat RGBE or, for widths 8 to 32767, all run-length encoded by channel;
        // as in stb_image, the first scanline decides, and the old-style repeat markers are not
        // read. Fails where stb_image would read zeros past the end of the file, a run past the
        // end of a scanline, or a later scanline that is not run-length encoded.
        bool decode_radiance(const uint8_t *data, size_t size, scene::Image &image, std::string &error)
        {
            const uint8_t *at = data;
            const uint8_t *const end = data + size;
            const auto next_line = [&](std::span<const uint8_t> &line)
            {
                const auto *newline =
                    static_cast<const uint8_t *>(std::memchr(at, '\n', static_cast<size_t>(end - at)));
                if (newline == nullptr)
                {
                    return false;
                }
                line = std::span<const uint8_t>(at, newline);
                at = newline + 1;
                return true;
            };
            std::span<const uint8_t> line;
            bool rgbe = false;
            next_line(line); // the signature, which is_radiance checked
            for (;;)
            {
                if (!next_line(line))
                {
                    error = "Radiance HDR header is not valid";
                    return false;
                }
                if (line.empty())
                {
                    break;
                }
                rgbe = rgbe || same(line, "FORMAT=32-bit_rle_rgbe");
            }
            uint32_t width = 0;
            uint32_t height = 0;
            if (!rgbe || !next_line(line) || !radiance_resolution(line, width, height) || width == 0 || height == 0)
            {
                error = "Radiance HDR header is not valid";
                return false;
            }
            // stb_image's limits: each side at most 1 << 24, and the RGBA float bytes within an int.
            // Dividing keeps the test exact where size_t is 32 bits and the product would wrap.
            constexpr uint32_t MAX_SIDE = 1U << 24U;
            constexpr uint32_t MAX_PIXELS = (INT_MAX / 4) / 4;
            if (width > MAX_SIDE || height > MAX_SIDE || height > MAX_PIXELS / width)
            {
                error = "image too large";
                return false;
            }
            const size_t pixels = size_t{ width } * height;
            const auto remaining = [&] { return static_cast<size_t>(end - at); };
            const auto marked = [&] { return remaining() >= 4 && at[0] == 2 && at[1] == 2 && (at[2] & 0x80U) == 0; };
            const bool flat = width < 8 || width >= 32768 || !marked();
            // The fewest bytes the data can take, checked before the image is allocated so that a
            // short file cannot claim gigabytes first: 4 per flat pixel, or per run-length
            // scanline its 4-byte mark and each channel in runs of at most 127, 2 bytes each.
            const size_t least = flat ? pixels * 4 : size_t{ height } * (4 + (8 * ((size_t{ width } + 126) / 127)));
            if (remaining() < least)
            {
                error = "Radiance HDR data truncated";
                return false;
            }

            std::vector<uint8_t> out = level_buffer(width, height, 4 * sizeof(float));
            out.resize(pixels * 4 * sizeof(float));
            const std::array<float, 256> &scales = rgbe_scales();
            uint8_t *texel = out.data();
            const auto store = [&](uint8_t r, uint8_t g, uint8_t b, uint8_t e)
            {
                const float scale = scales[e];
                const std::array<float, 4> rgba = { static_cast<float>(r) * scale, static_cast<float>(g) * scale,
                                                    static_cast<float>(b) * scale, 1.0f };
                std::memcpy(texel, rgba.data(), sizeof(rgba));
                texel += sizeof(rgba);
            };
            if (flat)
            {
                for (size_t i = 0; i < pixels; ++i, at += 4)
                {
                    store(at[0], at[1], at[2], at[3]);
                }
            }
            else
            {
                // One plane per channel: R, G, B, E.
                std::vector<uint8_t> planes(size_t{ width } * 4);
                for (uint32_t y = 0; y < height; ++y)
                {
                    if (remaining() < 4)
                    {
                        error = "Radiance HDR data truncated";
                        return false;
                    }
                    if (!marked())
                    {
                        error = "Radiance HDR scanline " + std::to_string(y) + " is not run-length encoded";
                        return false;
                    }
                    if (((uint32_t{ at[2] } << 8U) | at[3]) != width)
                    {
                        error = "Radiance HDR scanline " + std::to_string(y) + " is not as wide as the image";
                        return false;
                    }
                    at += 4;
                    for (size_t c = 0; c < 4; ++c)
                    {
                        uint8_t *plane = planes.data() + (c * width);
                        for (uint32_t x = 0; x < width;)
                        {
                            if (remaining() < 2)
                            {
                                error = "Radiance HDR data truncated";
                                return false;
                            }
                            const bool run = *at > 128;
                            const uint32_t count = run ? *at - 128U : *at;
                            at++;
                            if (count == 0 || count > width - x)
                            {
                                error = "Radiance HDR scanline " + std::to_string(y) +
                                        (count == 0 ? " has an empty run" : " has a run past its end");
                                return false;
                            }
                            if (run)
                            {
                                std::memset(plane + x, *at, count);
                                at++;
                            }
                            else
                            {
                                if (remaining() < count)
                                {
                                    error = "Radiance HDR data truncated";
                                    return false;
                                }
                                std::memcpy(plane + x, at, count);
                                at += count;
                            }
                            x += count;
                        }
                    }
                    for (uint32_t x = 0; x < width; ++x)
                    {
                        store(
                            planes[x], planes[width + x], planes[(2 * size_t{ width }) + x],
                            planes[(3 * size_t{ width }) + x]
                        );
                    }
                }
            }

            std::vector<scene::ImageLevel> levels;
            levels.push_back(scene::ImageLevel{ width, height, std::move(out) });
            image.format = scene::PixelFormat::RGBA32F;
            image.levels = std::move(levels);
            image.source_channels = scene::SourceChannels::RGB;
            image.declared_space = scene::ColorSpace::Unknown;
            return true;
        }

        bool decode_stb(const uint8_t *data, size_t size, scene::Image &image, std::string &error)
        {
            if (size > static_cast<size_t>(INT_MAX))
            {
                error = "image too large";
                return false;
            }
            const int input_size = static_cast<int>(size);

            int w = 0;
            int h = 0;
            int channels = 0;
            scene::PixelFormat format = scene::PixelFormat::RGBA8;
            size_t component_size = sizeof(uint8_t);
            void *decoded = nullptr;
            if (stbi_is_16_bit_from_memory(data, input_size))
            {
                decoded = stbi_load_16_from_memory(data, input_size, &w, &h, &channels, 4);
                format = scene::PixelFormat::RGBA16;
                component_size = sizeof(uint16_t);
            }
            else
            {
                decoded = stbi_load_from_memory(data, input_size, &w, &h, &channels, 4);
            }
            if (decoded == nullptr)
            {
                error = std::string("stb_image: ") + stbi_failure_reason();
                return false;
            }

            size_t byte_count = 0;
            if (!checked_mul(static_cast<size_t>(w), static_cast<size_t>(h), byte_count) ||
                !checked_mul(byte_count, 4, byte_count) || !checked_mul(byte_count, component_size, byte_count))
            {
                stbi_image_free(decoded);
                error = "image too large";
                return false;
            }

            // 16-bit and float components are copied in host order, as image.h requires.
            std::vector<uint8_t> pixels;
            try
            {
                pixels = level_buffer(static_cast<uint32_t>(w), static_cast<uint32_t>(h), 4 * component_size);
                const auto *bytes = static_cast<const uint8_t *>(decoded);
                pixels.assign(bytes, bytes + byte_count);
            }
            catch (const std::bad_alloc &)
            {
                stbi_image_free(decoded);
                set_oom(error);
                return false;
            }
            stbi_image_free(decoded);

            std::vector<scene::ImageLevel> levels;
            levels.push_back(scene::ImageLevel{ static_cast<uint32_t>(w), static_cast<uint32_t>(h), std::move(pixels) }
            );
            image.format = format;
            image.levels = std::move(levels);
            // stb counts a PNG tRNS colour key as one more channel, so a keyed RGB PNG reads as
            // RGBA and a keyed gray PNG as GrayAlpha. It skips PNG's sRGB, gAMA and iCCP chunks,
            // so no PNG declares a space; an untagged PNG is sRGB by convention anyway.
            image.source_channels = stb_channels(channels);
            image.declared_space = scene::ColorSpace::Unknown;
            return true;
        }
    } // namespace

    bool decode_image(const uint8_t *data, size_t size, scene::Image &image, std::string &error)
    {
        try
        {
            if (data == nullptr || size == 0)
            {
                error = "empty image data";
                return false;
            }

            if (has_ktx2_identifier(data, size))
            {
                return decode_ktx2(data, size, image, error);
            }

            if (has_webp_header(data, size))
            {
                std::vector<uint8_t> rgba;
                int w = 0;
                int h = 0;
                uint8_t source_channels = 0;
                if (!decode_webp_rgba(data, size, rgba, w, h, &source_channels))
                {
                    error = "WebP did not decode";
                    return false;
                }
                std::vector<scene::ImageLevel> levels;
                levels.push_back(scene::ImageLevel{ static_cast<uint32_t>(w), static_cast<uint32_t>(h),
                                                    std::move(rgba) });
                image.format = scene::PixelFormat::RGBA8;
                image.levels = std::move(levels);
                image.source_channels = source_channels == 4 ? scene::SourceChannels::RGBA : scene::SourceChannels::RGB;
                image.declared_space = scene::ColorSpace::Unknown;
                return true;
            }

            if (is_dds(data, size))
            {
                return decode_dds(data, size, image, error);
            }

            if (is_exr(data, size))
            {
                return decode_exr(data, size, image, error);
            }

            if (is_binary_pnm(data, size))
            {
                return decode_pnm(data, size, image, error);
            }

            if (is_radiance(data, size))
            {
                return decode_radiance(data, size, image, error);
            }

            return decode_stb(data, size, image, error);
        }
        catch (const std::bad_alloc &)
        {
            set_oom(error);
            return false;
        }
    }
} // namespace importer
