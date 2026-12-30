#pragma once

#include "src/output/buffer.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace kitty
{
    // Writes frames as PNG files for direct transmission: RGB, or RGBA when the image has alpha.
    // The pool compresses bands of rows, each into its own IDAT chunk. The bytes depend on the
    // image alone. Buffers and compressors persist across frames.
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
        [[nodiscard]] std::span<const uint8_t> encode(const render::Image &image);

      private:
        struct Worker;

        platform::ThreadPool *m_pool;
        std::vector<std::unique_ptr<Worker>> m_workers; // one per pool slot, made on first use
        output::detail::ByteBuffer m_bands;
        std::vector<size_t> m_band_length;
        std::vector<uint32_t> m_band_adler;
        output::detail::ByteBuffer m_file;
    };
} // namespace kitty
