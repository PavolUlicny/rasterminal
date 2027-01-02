#include "src/import/decode/exr.h"

#include "src/import/byte_reader.h"
#include "src/scene/image.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <exr.h>

namespace importer
{
    namespace
    {
        constexpr uint8_t EXR_MAGIC[] = { 0x76, 0x2f, 0x31, 0x01 };
        constexpr size_t TEXEL_BYTES = 4 * sizeof(float);

        struct CloseReader
        {
            void operator()(exr_reader *reader) const noexcept { exr_reader_close(reader); }
        };
        using Reader = std::unique_ptr<exr_reader, CloseReader>;

        struct Shape
        {
            uint32_t width = 0;
            uint32_t height = 0;
            size_t bytes = 0;
            scene::SourceChannels channels = scene::SourceChannels::Unknown;
            // The file's channel for R, G, B and A; -1 when the image has no A.
            std::array<int32_t, 4> sources = { -1, -1, -1, -1 };
        };

        bool fail(exr_result result, std::string &error)
        {
            error = std::string("tinyexr: ") + exr_result_string(result);
            return false;
        }

        // The name of a compression this build of tinyexr does not decode, or null.
        const char *undecoded_compression(exr_compression compression)
        {
            switch (compression)
            {
            case EXR_COMPRESSION_DWAA:
                return "DWAA";
            case EXR_COMPRESSION_DWAB:
                return "DWAB";
            case EXR_COMPRESSION_HTJ2K256:
            case EXR_COMPRESSION_HTJ2K32:
                return "HTJ2K";
            case EXR_COMPRESSION_ZSTD:
                return "Zstandard";
            default:
                return nullptr;
            }
        }

        bool find_channels(const exr_header &header, Shape &shape, std::string &error)
        {
            constexpr std::array<const char *, 4> names = { "R", "G", "B", "A" };
            for (int32_t c = 0; c < header.num_channels; ++c)
            {
                for (size_t i = 0; i < names.size(); ++i)
                {
                    if (std::strcmp(header.channels[c].name, names.at(i)) == 0)
                    {
                        shape.sources.at(i) = c;
                    }
                }
            }
            if (header.num_channels == 1)
            {
                shape.sources = { 0, 0, 0, -1 };
                shape.channels = scene::SourceChannels::Gray;
            }
            else if (shape.sources[0] >= 0 && shape.sources[1] >= 0 && shape.sources[2] >= 0)
            {
                shape.channels = shape.sources[3] >= 0 ? scene::SourceChannels::RGBA : scene::SourceChannels::RGB;
            }
            else
            {
                error = "EXR has no R, G and B channels";
                return false;
            }
            for (const int32_t source : shape.sources)
            {
                if (source < 0)
                {
                    continue;
                }
                const exr_channel &channel = header.channels[source];
                if (channel.pixel_type == EXR_PIXEL_UINT)
                {
                    error =
                        std::string("EXR channel ") + channel.name + " is UINT; only half and float channels decode";
                    return false;
                }
                if (channel.x_sampling != 1 || channel.y_sampling != 1)
                {
                    error = std::string("EXR channel ") + channel.name + " is subsampled";
                    return false;
                }
            }
            return true;
        }

        bool read_shape(const exr_header &header, Shape &shape, std::string &error)
        {
            if (header.part_type == EXR_PART_DEEP_SCANLINE || header.part_type == EXR_PART_DEEP_TILED)
            {
                error = "deep EXR files are not supported";
                return false;
            }
            if (const char *name = undecoded_compression(header.compression))
            {
                error = std::string("EXR compression ") + name + " is not supported";
                return false;
            }
            if (!find_channels(header, shape, error))
            {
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
                !checked_mul(shape.bytes, TEXEL_BYTES, shape.bytes))
            {
                error = "image too large";
                return false;
            }
            return true;
        }

        // Memory for one decoded block. It grows without clearing: a block's size comes from the
        // header, which can claim gigabytes that the file does not hold.
        template <class T> class Scratch
        {
          public:
            [[nodiscard]] T *get(size_t count)
            {
                if (count > m_count)
                {
                    m_data = std::make_unique_for_overwrite<T[]>(count); // NOLINT(modernize-avoid-c-arrays)
                    m_count = count;
                }
                return m_data.get();
            }

          private:
            std::unique_ptr<T[]> m_data; // NOLINT(modernize-avoid-c-arrays)
            size_t m_count = 0;
        };

        // Decodes the blocks of level 0 into `pixels`.
        bool read_pixels(
            exr_reader *reader,
            const exr_header &header,
            const Shape &shape,
            std::vector<uint8_t> &pixels,
            std::string &error
        )
        {
            uint32_t blocks = 0;
            if (const exr_result result = exr_reader_num_blocks(reader, 0, &blocks); result != EXR_SUCCESS)
            {
                return fail(result, error);
            }
            const size_t row_bytes = size_t{ shape.width } * TEXEL_BYTES;
            pixels.reserve(shape.bytes);

            Scratch<uint8_t> block_buffer;
            Scratch<uint16_t> half_buffer;
            Scratch<float> channel_buffer;
            for (uint32_t index = 0; index < blocks; ++index)
            {
                exr_block_info block{};
                if (const exr_result result = exr_reader_block_info(reader, 0, index, &block); result != EXR_SUCCESS)
                {
                    return fail(result, error);
                }
                // The blocks of level 0 come first.
                if (block.level_x != 0 || block.level_y != 0)
                {
                    break;
                }
                uint8_t *const data = block_buffer.get(block.uncompressed_size);
                if (const exr_result result = exr_reader_decode_block(reader, 0, index, data, block.uncompressed_size);
                    result != EXR_SUCCESS)
                {
                    return fail(result, error);
                }

                const auto left = static_cast<size_t>(int64_t{ block.x0 } - header.data_window.min_x);
                const auto top = static_cast<size_t>(int64_t{ block.y0 } - header.data_window.min_y);
                const auto width = static_cast<size_t>(block.width);
                const auto height = static_cast<size_t>(block.height);
                // Blocks come from top to bottom, so memory follows the data that did decode.
                pixels.resize(std::max(pixels.size(), (top + height) * row_bytes));

                const size_t count = width * height;
                float *const values = channel_buffer.get(count);
                for (size_t c = 0; c < shape.sources.size(); ++c)
                {
                    const int32_t source = shape.sources.at(c);
                    if (source < 0)
                    {
                        std::fill_n(values, count, 1.0f);
                    }
                    else if (c == 0 || source != shape.sources.at(c - 1))
                    {
                        const bool half = header.channels[source].pixel_type == EXR_PIXEL_HALF;
                        void *const samples =
                            half ? static_cast<void *>(half_buffer.get(count)) : static_cast<void *>(values);
                        const exr_result result = exr_block_extract_channel(
                            &header, &block, data, block.uncompressed_size, source, samples,
                            count * (half ? sizeof(uint16_t) : sizeof(float))
                        );
                        if (result != EXR_SUCCESS)
                        {
                            return fail(result, error);
                        }
                        if (half)
                        {
                            exr_half_to_float(static_cast<const uint16_t *>(samples), values, count);
                        }
                    }
                    for (size_t y = 0; y < height; ++y)
                    {
                        const float *const from = values + (y * width);
                        uint8_t *const to =
                            pixels.data() + ((top + y) * row_bytes) + (left * TEXEL_BYTES) + (c * sizeof(float));
                        for (size_t x = 0; x < width; ++x)
                        {
                            std::memcpy(to + (x * TEXEL_BYTES), from + x, sizeof(float));
                        }
                    }
                }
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
            exr_reader *opened = nullptr;
            exr_result result = exr_reader_open_memory(data, size, nullptr, &opened);
            const Reader reader(opened);
            if (result == EXR_SUCCESS)
            {
                result = exr_reader_parse_header(reader.get());
            }
            if (result != EXR_SUCCESS)
            {
                return fail(result, error);
            }
            if (exr_reader_num_parts(reader.get()) != 1)
            {
                error = "multi-part EXR files are not supported";
                return false;
            }
            const exr_header &header = *exr_reader_part_header(reader.get(), 0);
            Shape shape;
            if (!read_shape(header, shape, error))
            {
                return false;
            }
            std::vector<uint8_t> pixels;
            if (shape.bytes > pixels.max_size())
            {
                error = "image too large";
                return false;
            }
            if (!read_pixels(reader.get(), header, shape, pixels, error))
            {
                return false;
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
