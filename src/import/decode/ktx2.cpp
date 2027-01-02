#include "src/import/decode/ktx2.h"

#include "src/import/byte_reader.h"
#include "src/scene/image.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "basisu_transcoder.h"

namespace importer
{
    namespace
    {
        // The transcoder builds global tables once; texture decoding is multithreaded.
        void ensure_basisu_init()
        {
            static std::once_flag init_flag;
            std::call_once(init_flag, []() { basist::basisu_transcoder_init(/*use_simd_if_available=*/true); });
        }

        // Transcode one level of layer 0, face 0 to row-major RGBA8. Zero pitch and rows
        // make basisu crop block-aligned data to the original dimensions. `alpha` reports
        // whether the source stores an alpha channel.
        bool transcode_level(basist::ktx2_transcoder &transcoder, uint32_t level, scene::ImageLevel &out, bool &alpha)
        {
            basist::ktx2_image_level_info info{};
            if (!transcoder.get_image_level_info(info, level, /*layer=*/0, /*face=*/0))
            {
                return false;
            }

            const uint32_t width = info.m_orig_width;
            const uint32_t height = info.m_orig_height;
            if (width == 0 || height == 0)
            {
                return false;
            }

            // A UASTC level holds exactly 16 bytes per 4x4 block, so one that states another size
            // is malformed; checking that first keeps a short file from sizing the output. Without
            // supercompression both of its lengths state that size. ETC1S codes runs, so a small
            // level can decode to a large image and has no such bound.
            if (transcoder.is_uastc())
            {
                const basist::ktx2_level_index &index = transcoder.get_level_index()[level];
                const bool supercompressed = transcoder.get_header().m_supercompression_scheme != basist::KTX2_SS_NONE;
                const uint64_t needed = uint64_t{ info.m_num_blocks_x } * info.m_num_blocks_y * 16;
                if (index.m_uncompressed_byte_length.get_uint64() != needed ||
                    (!supercompressed && index.m_byte_length.get_uint64() != needed))
                {
                    return false;
                }
            }

            // Keep buffer-size safety independent of basisu's current 16384-pixel dimension cap.
            size_t pixel_count = 0;
            size_t byte_count = 0;
            if (!checked_mul(width, height, pixel_count) || pixel_count > UINT32_MAX ||
                !checked_mul(pixel_count, 4, byte_count))
            {
                return false;
            }

            // Compressed input does not bound decoded size. Convert OOM into a load failure.
            std::vector<uint8_t> rgba;
            try
            {
                rgba.resize(byte_count);
            }
            catch (const std::bad_alloc &)
            {
                return false;
            }

            const bool ok = transcoder.transcode_image_level(
                level, /*layer=*/0, /*face=*/0, rgba.data(), static_cast<uint32_t>(pixel_count),
                basist::transcoder_texture_format::cTFRGBA32
            );
            if (!ok)
            {
                return false;
            }

            out.width = width;
            out.height = height;
            out.pixels = std::move(rgba);
            alpha = info.m_alpha_flag;
            return true;
        }

        // What the transcoded RGBA holds, from the data format descriptor's channel ids. basisu
        // writes two-channel data, UASTC RRRG and ETC1S RRR and GGG slices, as (R, R, R, G);
        // the scene's RG layout wants (R, G, 0, 1).
        enum class Layout : uint8_t
        {
            Rgb,
            Rgba,
            Gray,
            GrayAlpha,
            RgInAlpha,
            Rg,
        };

        Layout channel_layout(const basist::ktx2_transcoder &transcoder, bool alpha)
        {
            const basist::ktx2_df_channel_id first = transcoder.get_dfd_channel_id0();
            if (transcoder.is_etc1s())
            {
                const bool two = transcoder.get_dfd_total_samples() == 2;
                if (first == basist::KTX2_DF_CHANNEL_ETC1S_RRR)
                {
                    if (!two)
                    {
                        return Layout::Gray;
                    }
                    return transcoder.get_dfd_channel_id1() == basist::KTX2_DF_CHANNEL_ETC1S_GGG ? Layout::RgInAlpha
                                                                                                 : Layout::GrayAlpha;
                }
                return two ? Layout::Rgba : Layout::Rgb;
            }
            if (transcoder.is_uastc())
            {
                switch (first)
                {
                case basist::KTX2_DF_CHANNEL_UASTC_RGBA:
                    return Layout::Rgba;
                case basist::KTX2_DF_CHANNEL_UASTC_RRR:
                    return Layout::Gray;
                case basist::KTX2_DF_CHANNEL_UASTC_RRRG:
                    return Layout::RgInAlpha;
                case basist::KTX2_DF_CHANNEL_UASTC_RG:
                    return Layout::Rg;
                default:
                    return Layout::Rgb;
                }
            }
            return alpha ? Layout::Rgba : Layout::Rgb;
        }

        scene::SourceChannels source_channels(Layout layout) noexcept
        {
            switch (layout)
            {
            case Layout::Rgba:
                return scene::SourceChannels::RGBA;
            case Layout::Gray:
                return scene::SourceChannels::Gray;
            case Layout::GrayAlpha:
                return scene::SourceChannels::GrayAlpha;
            case Layout::RgInAlpha:
            case Layout::Rg:
                return scene::SourceChannels::RG;
            case Layout::Rgb:
                break;
            }
            return scene::SourceChannels::RGB;
        }

        void apply_layout(Layout layout, scene::ImageLevel &level) noexcept
        {
            // ETC1S blocks carry chroma even in an RRR slice, so a gray texel can transcode with
            // unequal channels; red is the one the slice stores.
            if (layout == Layout::Gray || layout == Layout::GrayAlpha)
            {
                for (size_t i = 0; i + 3 < level.pixels.size(); i += 4)
                {
                    level.pixels[i + 1] = level.pixels[i];
                    level.pixels[i + 2] = level.pixels[i];
                }
                return;
            }
            if (layout != Layout::RgInAlpha && layout != Layout::Rg)
            {
                return;
            }
            for (size_t i = 0; i + 3 < level.pixels.size(); i += 4)
            {
                if (layout == Layout::RgInAlpha)
                {
                    level.pixels[i + 1] = level.pixels[i + 3];
                }
                level.pixels[i + 2] = 0;
                level.pixels[i + 3] = 255;
            }
        }

        // KTXorientation says which way x and y run: "r" or "l", then "d" or "u". The scene's
        // images start at the top-left, as "rd", the default and glTF's requirement, stores them.
        void apply_orientation(const basist::ktx2_transcoder &transcoder, scene::ImageLevel &level)
        {
            const auto *orientation = transcoder.find_key("KTXorientation");
            if (orientation == nullptr)
            {
                return;
            }
            const bool flip_x = !orientation->empty() && (*orientation)[0] == 'l';
            const bool flip_y = orientation->size() > 1 && (*orientation)[1] == 'u';
            const size_t row = static_cast<size_t>(level.width) * 4;
            uint8_t *pixels = level.pixels.data();
            if (flip_y)
            {
                for (size_t y = 0; y < level.height / 2; y++)
                {
                    std::swap_ranges(
                        pixels + (y * row), pixels + ((y + 1) * row), pixels + ((level.height - 1 - y) * row)
                    );
                }
            }
            if (flip_x)
            {
                for (size_t y = 0; y < level.height; y++)
                {
                    uint8_t *line = pixels + (y * row);
                    for (size_t x = 0; x < level.width / 2; x++)
                    {
                        std::swap_ranges(line + (x * 4), line + ((x + 1) * 4), line + ((level.width - 1 - x) * 4));
                    }
                }
            }
        }

        constexpr const char *kNotBasis = "KTX2 without Basis Universal compression is not supported";

        // Basis Universal data leaves the header's vkFormat at 0, VK_FORMAT_UNDEFINED.
        bool states_vulkan_format(const uint8_t *data, size_t size)
        {
            constexpr size_t kFormat = sizeof(basist::g_ktx2_file_identifier);
            return size >= kFormat + 4 && std::memcmp(data, basist::g_ktx2_file_identifier, kFormat) == 0 &&
                   std::any_of(data + kFormat, data + kFormat + 4, [](uint8_t byte) { return byte != 0; });
        }
    } // namespace

    bool decode_ktx2(const void *data, size_t size, scene::Image &image, std::string &error)
    {
        // The transcoder accepts only a uint32_t input size.
        if (!data || size == 0 || size > static_cast<size_t>(UINT32_MAX))
        {
            error = "KTX2 input is empty or too large";
            return false;
        }

        ensure_basisu_init();

        basist::ktx2_transcoder transcoder;
        if (!transcoder.init(data, static_cast<uint32_t>(size)))
        {
            error =
                states_vulkan_format(static_cast<const uint8_t *>(data), size) ? kNotBasis : "not a valid KTX2 file";
            return false;
        }
        // The transcoder also reads BC1 to BC7, which store their channels in other ways than the
        // layouts below.
        if (transcoder.is_bc())
        {
            error = kNotBasis;
            return false;
        }
        if (transcoder.get_faces() > 1)
        {
            error = "KTX2 cube maps are not supported";
            return false;
        }
        if (transcoder.get_layers() > 1)
        {
            error = "KTX2 texture arrays are not supported";
            return false;
        }
        if (!transcoder.start_transcoding())
        {
            error = "not a valid KTX2 file";
            return false;
        }
        if (transcoder.is_hdr())
        {
            error = "HDR KTX2 is not supported";
            return false;
        }

        const uint32_t level_count = std::max(uint32_t{ 1 }, transcoder.get_levels());
        std::vector<scene::ImageLevel> decoded;
        bool alpha = false;
        for (uint32_t level = 0; level < level_count; level++)
        {
            scene::ImageLevel image_level;
            bool level_alpha = false;
            if (!transcode_level(transcoder, level, image_level, level_alpha))
            {
                error = "KTX2 level " + std::to_string(level) + " did not transcode";
                return false;
            }
            if (level == 0)
            {
                alpha = level_alpha;
            }
            decoded.push_back(std::move(image_level));
        }

        const Layout layout = channel_layout(transcoder, alpha);
        for (scene::ImageLevel &level : decoded)
        {
            apply_layout(layout, level);
            apply_orientation(transcoder, level);
        }
        image.format = scene::PixelFormat::RGBA8;
        image.levels = std::move(decoded);
        image.source_channels = source_channels(layout);
        image.declared_space = transcoder.get_dfd_transfer_func() == basist::KTX2_KHR_DF_TRANSFER_SRGB
                                   ? scene::ColorSpace::SRGB
                                   : scene::ColorSpace::Linear;
        return true;
    }
} // namespace importer
