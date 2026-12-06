#include "src/import/decode/webp.h"

#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <mutex>
#endif

// This must resolve from vendor/libwebp; a project src/webp/ directory would shadow it.
#include "src/webp/decode.h"
#include "src/webp/types.h"

namespace importer
{
#ifdef _WIN32
    namespace
    {
        // libwebp initializes its DSP function tables lazily on first decode, and guards that
        // with a pthread mutex only (cpu.h leaves Windows out), so Windows decodes take turns.
        std::mutex decode_mutex;
    } // namespace
#endif

    bool decode_webp_rgba(
        const void *data, size_t size, std::vector<uint8_t> &out_rgba, int &w, int &h, uint8_t *source_channels
    )
    {
        if (!data || size == 0)
        {
            return false;
        }

        const auto *bytes = static_cast<const uint8_t *>(data);

        // The header gives the size and says whether the image is animated.
        WebPBitstreamFeatures features{};
        if (WebPGetFeatures(bytes, size, &features) != VP8_STATUS_OK)
        {
            return false;
        }

        // EXT_texture_webp permits only still images.
        if (features.has_animation)
        {
            return false;
        }

        const int width = features.width;
        const int height = features.height;
        if (width <= 0 || height <= 0)
        {
            return false;
        }

        // A header alone may claim 16383 x 16383, so the canvas is allocated only once the frame
        // headers parse. libwebp parses them before it checks the caller's buffer, so a dry run
        // with no buffer fails with INVALID_PARAM exactly when the frame is readable. Decoding
        // into our own buffer then keeps one canvas in memory rather than libwebp's and a copy.
        // WebP's 14-bit sides keep the byte count far below SIZE_MAX even on 32-bit hosts.
        WebPDecoderConfig config;
        if (WebPInitDecoderConfig(&config) == 0)
        {
            return false;
        }
        config.output.colorspace = MODE_RGBA;
        config.output.is_external_memory = 1;
        const size_t canvas_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
        std::vector<uint8_t> rgba;
        {
#ifdef _WIN32
            const std::lock_guard<std::mutex> lock(decode_mutex);
#endif
            if (WebPDecode(bytes, size, &config) != VP8_STATUS_INVALID_PARAM)
            {
                return false;
            }
            // Worker decode has no exception boundary, so turn OOM into a load failure.
            try
            {
                rgba.resize(canvas_bytes);
            }
            catch (const std::bad_alloc &)
            {
                return false;
            }
            if (WebPDecodeRGBAInto(bytes, size, rgba.data(), canvas_bytes, width * 4) == nullptr)
            {
                return false;
            }
        }

        out_rgba = std::move(rgba);
        w = width;
        h = height;
        if (source_channels != nullptr)
        {
            *source_channels = features.has_alpha != 0 ? 4 : 3;
        }
        return true;
    }
} // namespace importer
