#include "src/import/decode/exr.h"

#include "src/import/byte_reader.h"
#include "src/scene/image.h"
#include "src/scene/types.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <tinyexr.h>

namespace importer
{
    namespace
    {
        constexpr uint8_t EXR_MAGIC[] = { 0x76, 0x2f, 0x31, 0x01 };

        // tinyexr's messages are heap strings the caller frees.
        void take_message(const char *message, const char *fallback, std::string &error)
        {
            error = message != nullptr ? std::string("tinyexr: ") + message : std::string(fallback);
            FreeEXRErrorMessage(message);
        }

        class Header
        {
          public:
            Header() { InitEXRHeader(&m_header); }
            ~Header() { FreeEXRHeader(&m_header); }
            Header(const Header &) = delete;
            Header &operator=(const Header &) = delete;
            Header(Header &&) = delete;
            Header &operator=(Header &&) = delete;

            [[nodiscard]] EXRHeader *get() noexcept { return &m_header; }

          private:
            EXRHeader m_header{};
        };

        struct Shape
        {
            uint32_t width = 0;
            uint32_t height = 0;
            size_t bytes = 0;
            scene::SourceChannels channels = scene::SourceChannels::Unknown;
        };

        bool named(const char *name, const char *wanted)
        {
            return std::strcmp(name, wanted) == 0;
        }

        // Checked before LoadEXRFromMemory, which reinterprets UINT channels as float and leaks
        // its image when R, G or B is missing.
        bool read_shape(const uint8_t *data, size_t size, Shape &shape, std::string &error)
        {
            EXRVersion version{};
            const int parsed = ParseEXRVersionFromMemory(&version, data, size);
            if (parsed != TINYEXR_SUCCESS)
            {
                error = "tinyexr: EXR version field is not valid (code " + std::to_string(parsed) + ")";
                return false;
            }
            Header owner;
            const EXRHeader &header = *owner.get();
            const char *message = nullptr;
            if (ParseEXRHeaderFromMemory(owner.get(), &version, data, size, &message) != TINYEXR_SUCCESS)
            {
                take_message(message, "tinyexr: EXR header is not valid", error);
                return false;
            }
            bool r = false;
            bool g = false;
            bool b = false;
            bool a = false;
            for (int c = 0; c < header.num_channels; ++c)
            {
                const char *name = header.channels[c].name;
                const bool rgba = named(name, "R") || named(name, "G") || named(name, "B") || named(name, "A");
                if ((rgba || header.num_channels == 1) && header.pixel_types[c] == TINYEXR_PIXELTYPE_UINT)
                {
                    error = std::string("EXR channel ") + name + " is UINT; only half and float channels decode";
                    return false;
                }
                r = r || named(name, "R");
                g = g || named(name, "G");
                b = b || named(name, "B");
                a = a || named(name, "A");
            }
            if (header.num_channels == 1)
            {
                shape.channels = scene::SourceChannels::Gray;
            }
            else if (r && g && b)
            {
                shape.channels = a ? scene::SourceChannels::RGBA : scene::SourceChannels::RGB;
            }
            else
            {
                error = "EXR has no R, G and B channels";
                return false;
            }
            const int64_t width = int64_t{ header.data_window.max_x } - header.data_window.min_x + 1;
            const int64_t height = int64_t{ header.data_window.max_y } - header.data_window.min_y + 1;
            if (width <= 0 || height <= 0 || width > UINT32_MAX || height > UINT32_MAX)
            {
                error = "EXR data window is not valid";
                return false;
            }
            shape.width = static_cast<uint32_t>(width);
            shape.height = static_cast<uint32_t>(height);
            if (!checked_mul(shape.width, shape.height, shape.bytes) ||
                !checked_mul(shape.bytes, 4 * sizeof(float), shape.bytes))
            {
                error = "image too large";
                return false;
            }
            return true;
        }
    } // namespace

    bool is_exr(const uint8_t *data, size_t size) noexcept
    {
        return size >= sizeof(EXR_MAGIC) && std::memcmp(data, EXR_MAGIC, sizeof(EXR_MAGIC)) == 0;
    }

    bool decode_exr(const uint8_t *data, size_t size, scene::Image &image, std::string &error)
    {
        try
        {
            Shape shape;
            if (!read_shape(data, size, shape, error))
            {
                return false;
            }
            std::vector<uint8_t> pixels;
            if (shape.bytes > pixels.max_size())
            {
                error = "image too large";
                return false;
            }

            float *rgba = nullptr;
            int width = 0;
            int height = 0;
            const char *message = nullptr;
            if (LoadEXRFromMemory(&rgba, &width, &height, data, size, &message) != TINYEXR_SUCCESS)
            {
                take_message(message, "tinyexr: EXR did not decode", error);
                return false;
            }
            // tinyexr allocates the pixels with malloc and has no function to free them.
            // NOLINTNEXTLINE(cppcoreguidelines-no-malloc, hicpp-no-malloc, cppcoreguidelines-owning-memory)
            const auto release = [](float *p) { std::free(p); };
            const std::unique_ptr<float, decltype(release)> owned(rgba, release);
            if (rgba == nullptr || !std::cmp_equal(width, shape.width) || !std::cmp_equal(height, shape.height))
            {
                error = "tinyexr: EXR did not decode";
                return false;
            }
            // Sized only now: a header alone can claim gigabytes that tinyexr then finds missing.
            pixels.resize(shape.bytes);
            std::memcpy(pixels.data(), rgba, shape.bytes);
            if (shape.channels == scene::SourceChannels::Gray)
            {
                // tinyexr copies the one channel into alpha too; gray images are opaque (image.h).
                const float one = 1.0f;
                for (size_t at = 3 * sizeof(float); at < shape.bytes; at += 4 * sizeof(float))
                {
                    std::memcpy(pixels.data() + at, &one, sizeof(one));
                }
            }

            std::vector<scene::ImageLevel> levels;
            levels.push_back(scene::ImageLevel{ shape.width, shape.height, std::move(pixels) });
            image.format = scene::PixelFormat::RGBA32F;
            image.levels = std::move(levels);
            image.source_channels = shape.channels;
            image.declared_space = scene::ColorSpace::Unknown;
            return true;
        }
        catch (const std::bad_alloc &)
        {
            try
            {
                error = "out of memory";
            }
            catch (const std::bad_alloc &)
            {
                error.clear();
            }
            return false;
        }
    }
} // namespace importer
