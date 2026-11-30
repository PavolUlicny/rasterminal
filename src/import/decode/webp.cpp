#include "src/import/decode/webp.h"

#include <cstddef>
#include <cstdint>
#include <memory>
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

        // libwebp allocates the canvas itself once the frame headers parse, so a header alone
        // claiming 16383 x 16383 costs nothing. WebP's 14-bit sides keep the byte count far below
        // SIZE_MAX even on 32-bit hosts.
        uint8_t *decoded = nullptr;
        int decoded_width = 0;
        int decoded_height = 0;
        {
#ifdef _WIN32
            const std::lock_guard<std::mutex> lock(decode_mutex);
#endif
            decoded = WebPDecodeRGBA(bytes, size, &decoded_width, &decoded_height);
        }
        if (decoded == nullptr)
        {
            return false;
        }
        const std::unique_ptr<uint8_t, void (*)(void *)> owned(decoded, WebPFree);
        if (decoded_width != width || decoded_height != height)
        {
            return false;
        }

        // Worker decode has no exception boundary, so turn OOM into a load failure.
        const size_t out_size = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
        std::vector<uint8_t> rgba;
        try
        {
            rgba.assign(decoded, decoded + out_size);
        }
        catch (const std::bad_alloc &)
        {
            return false;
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
