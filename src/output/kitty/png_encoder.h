#pragma once

#include "src/output/buffer.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/color.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace kitty
{
    enum class PngPixels : uint8_t
    {
        Exact,
        // Pixels that differ from a neighbor by 3 or more in a color may be off by 1 of 255, which
        // makes files about a sixth smaller. The same image always gives the same pixels.
        Rounded,
    };

    // Rows of numbers of colors, one byte each, at most 256 colors.
    struct IndexedImage
    {
        uint32_t width = 0;
        uint32_t height = 0;
        const uint8_t *indices = nullptr;
        std::span<const Color> colors;
    };

    // Writes frames as PNG files for direct transmission: RGB, RGBA when the image has alpha,
    // or a palette.
    // The pool compresses bands of rows, each into its own IDAT chunk. The bytes depend on the
    // image alone. Buffers persist across frames.
    class PngEncoder
    {
      public:
        explicit PngEncoder(platform::ThreadPool *pool);
        ~PngEncoder();
        PngEncoder(const PngEncoder &) = delete;
        PngEncoder &operator=(const PngEncoder &) = delete;
        PngEncoder(PngEncoder &&) = delete;
        PngEncoder &operator=(PngEncoder &&) = delete;

        // The file, valid until the next call. The image must not be empty.
        [[nodiscard]] std::span<const uint8_t> encode(const render::Image &image, PngPixels pixels);
        [[nodiscard]] std::span<const uint8_t> encode(const IndexedImage &image);

      private:
        class Worker;
        struct Band
        {
            size_t chunk_size = 0;
            uint32_t adler = 0;
            uint32_t crc = 0; // of the chunk so far
        };

        struct Format
        {
            uint32_t width = 0;
            uint32_t height = 0;
            size_t pixel_bytes = 0;
            uint8_t color_type = 0; // PNG's number
            std::span<const Color> colors;
        };
        // compress(worker, begin, end, to, adler) writes the rows [begin, end) as deflate blocks to `to`
        // and returns their end.
        template <class Compress>
        [[nodiscard]] std::span<const uint8_t> write(const Format &format, const Compress &compress);

        platform::ThreadPool *m_pool;
        std::vector<std::unique_ptr<Worker>> m_workers; // one per pool slot, made on first use
        output::detail::ByteBuffer m_chunks;            // the bands' chunks, at equal distances
        std::vector<Band> m_bands;
        std::vector<size_t> m_places; // of the chunks in the file
        output::detail::ByteBuffer m_file;
    };
} // namespace kitty
