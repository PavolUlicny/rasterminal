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

            return decode_stb(data, size, image, error);
        }
        catch (const std::bad_alloc &)
        {
            set_oom(error);
            return false;
        }
    }
} // namespace importer
