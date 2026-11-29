#include "src/import/decode/ktx2.h"

#include "src/import/byte_reader.h"
#include "src/scene/image.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
            std::call_once(init_flag, []() { basist::basisu_transcoder_init(); });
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
    } // namespace

    bool decode_ktx2_rgba(const void *data, size_t size, std::vector<uint8_t> &out_rgba, int &w, int &h)
    {
        // The transcoder accepts only a uint32_t input size.
        if (!data || size == 0 || size > static_cast<size_t>(UINT32_MAX))
        {
            return false;
        }

        ensure_basisu_init();

        basist::ktx2_transcoder transcoder;
        if (!transcoder.init(data, static_cast<uint32_t>(size)))
        {
            return false;
        }
        if (!transcoder.start_transcoding())
        {
            return false;
        }

        scene::ImageLevel level;
        bool alpha = false;
        if (!transcode_level(transcoder, /*level=*/0, level, alpha))
        {
            return false;
        }

        out_rgba = std::move(level.pixels);
        w = static_cast<int>(level.width);
        h = static_cast<int>(level.height);
        return true;
    }

    bool decode_ktx2_levels(
        const void *data,
        size_t size,
        std::vector<scene::ImageLevel> &levels,
        uint8_t &source_channels,
        std::string &error
    )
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
            error = "not a valid KTX2 file";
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

        levels = std::move(decoded);
        source_channels = alpha ? 4 : 3;
        return true;
    }
} // namespace importer
