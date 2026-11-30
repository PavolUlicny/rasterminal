#include "src/import/decode/image_decode.h"

#include "src/import/byte_reader.h"
#include "src/import/decode/dds.h"
#include "src/import/decode/ktx2.h"
#include "src/import/decode/webp.h"
#include "src/scene/image.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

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

        bool is_binary_pnm(const uint8_t *data, size_t size)
        {
            return size >= 3 && data[0] == 'P' && (data[1] == '5' || data[1] == '6') &&
                   (data[2] == ' ' || data[2] == '\t' || data[2] == '\n' || data[2] == '\r' || data[2] == '#');
        }

        // Binary PGM (P5) and PPM (P6). stb_image copies 16-bit samples, which Netpbm stores
        // big-endian, in file order and leaves a maxval below the format's maximum unscaled, so
        // these decode here: samples scale to the full 8- or 16-bit range.
        bool decode_pnm(const uint8_t *data, size_t size, scene::Image &image, std::string &error)
        {
            const size_t channels = data[1] == '6' ? 3 : 1;
            size_t at = 2;
            const auto skip_space = [&]
            {
                while (at < size)
                {
                    if (data[at] == '#')
                    {
                        while (at < size && data[at] != '\n' && data[at] != '\r')
                        {
                            at++;
                        }
                    }
                    else if (data[at] == ' ' || data[at] == '\t' || data[at] == '\n' || data[at] == '\r' ||
                             data[at] == '\v' || data[at] == '\f')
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
                maxval > 65535 || at >= size)
            {
                error = "PNM header is not valid";
                return false;
            }
            at++; // the one whitespace byte before the raster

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

            std::vector<uint8_t> out;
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
            return true;
        }

        bool decode_stb(const uint8_t *data, size_t size, scene::Image &image, std::string &error)
        {
            if (size > static_cast<size_t>(INT_MAX))
            {
                error = "image too large";
                return false;
            }
            const int length = static_cast<int>(size);

            int w = 0;
            int h = 0;
            int channels = 0;
            scene::PixelFormat format = scene::PixelFormat::RGBA8;
            size_t component_size = sizeof(uint8_t);
            void *decoded = nullptr;
            if (stbi_is_hdr_from_memory(data, length))
            {
                decoded = stbi_loadf_from_memory(data, length, &w, &h, &channels, 4);
                format = scene::PixelFormat::RGBA32F;
                component_size = sizeof(float);
            }
            else if (stbi_is_16_bit_from_memory(data, length))
            {
                decoded = stbi_load_16_from_memory(data, length, &w, &h, &channels, 4);
                format = scene::PixelFormat::RGBA16;
                component_size = sizeof(uint16_t);
            }
            else
            {
                decoded = stbi_load_from_memory(data, length, &w, &h, &channels, 4);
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
                pixels.resize(byte_count);
            }
            catch (const std::bad_alloc &)
            {
                stbi_image_free(decoded);
                set_oom(error);
                return false;
            }
            std::memcpy(pixels.data(), decoded, byte_count);
            stbi_image_free(decoded);

            std::vector<scene::ImageLevel> levels;
            levels.push_back(scene::ImageLevel{ static_cast<uint32_t>(w), static_cast<uint32_t>(h), std::move(pixels) }
            );
            image.format = format;
            image.levels = std::move(levels);
            image.source_channels = stb_channels(channels);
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
                return true;
            }

            if (is_dds(data, size))
            {
                return decode_dds(data, size, image, error);
            }

            if (is_binary_pnm(data, size))
            {
                return decode_pnm(data, size, image, error);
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
