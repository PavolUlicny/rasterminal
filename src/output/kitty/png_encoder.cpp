#include "src/output/kitty/png_encoder.h"

#include "src/output/buffer.h"
#include "src/output/parallel.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"

#include "miniz.h" // deflate and the checksums; the build sets its configuration

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>

namespace
{
    // Below this one band is sub-millisecond, and more would only cost size: each ends in a sync
    // flush and starts without the bytes before it to refer to.
    constexpr size_t MIN_SPLIT_BYTES = size_t{ 1 } << 20u;
    constexpr size_t MIN_BAND_BYTES = size_t{ 64 } << 10u;
    // The band count follows the frame size alone, so the bytes do not depend on the pool. 64 is
    // four bands per worker on a 16-thread machine, enough to balance bands that compress
    // unevenly.
    constexpr size_t MAX_BANDS = 64;

    // Level 1 captures most of a frame's redundancy at a fraction of the default's time.
    constexpr int DEFLATE_LEVEL = 1;

    // Before and after a chunk's data: length and type, then the CRC of type and data.
    constexpr size_t CHUNK_HEAD = 8;
    constexpr size_t CHUNK_TAIL = 4;

    constexpr std::array<uint8_t, 8> SIGNATURE = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n' };
    // CMF and FLG for deflate with a 32 KB window; 0x7801 % 31 == 0, as zlib requires.
    constexpr std::array<uint8_t, 2> ZLIB_HEAD = { 0x78, 0x01 };

    void put_u32(uint8_t *to, uint32_t value) noexcept
    {
        to[0] = static_cast<uint8_t>(value >> 24u);
        to[1] = static_cast<uint8_t>(value >> 16u);
        to[2] = static_cast<uint8_t>(value >> 8u);
        to[3] = static_cast<uint8_t>(value);
    }

    // Closes the chunk at `chunk`, whose `length` data bytes are in place. Returns its size.
    size_t finish_chunk(uint8_t *chunk, const char (&type)[5], size_t length) noexcept
    {
        put_u32(chunk, static_cast<uint32_t>(length));
        std::memcpy(chunk + 4, type, 4);
        put_u32(chunk + CHUNK_HEAD + length, static_cast<uint32_t>(mz_crc32(MZ_CRC32_INIT, chunk + 4, length + 4)));
        return CHUNK_HEAD + length + CHUNK_TAIL;
    }

    template <size_t N>
    size_t put_chunk(uint8_t *to, const char (&type)[5], const std::array<uint8_t, N> &data) noexcept
    {
        std::ranges::copy(data, to + CHUNK_HEAD);
        return finish_chunk(to, type, N);
    }

    // zlib's adler32_combine, absent from miniz, avoids a second pass over the frame.
    constexpr uint32_t ADLER_BASE = 65521u;
    uint32_t adler_combine(uint32_t a1, uint32_t a2, size_t len2) noexcept
    {
        // uint64_t throughout: rem * low reaches 65520 * 65535, which overflows 32 bits.
        const uint64_t rem = len2 % ADLER_BASE;
        const uint64_t low = a1 & 0xFFFFu;
        const uint64_t sum1 = (low + (a2 & 0xFFFFu) + ADLER_BASE - 1u) % ADLER_BASE;
        const uint64_t sum2 = ((rem * low) + (a1 >> 16u) + (a2 >> 16u) + ADLER_BASE - rem) % ADLER_BASE;
        return static_cast<uint32_t>(sum1 | (sum2 << 16u));
    }

    // Rows [y0, y1) as PNG holds them: filter type 0, then the pixels.
    void stage_rows(const render::Image &image, uint32_t y0, uint32_t y1, uint8_t *to)
    {
        for (uint32_t y = y0; y < y1; y++)
        {
            const uint8_t *from = image.row(y);
            *to++ = 0;
            if (image.has_alpha)
            {
                const size_t bytes = size_t{ image.width } * 4u;
                std::memcpy(to, from, bytes);
                to += bytes;
                continue;
            }
            for (uint32_t x = 0; x < image.width; x++)
            {
                to[0] = from[0];
                to[1] = from[1];
                to[2] = from[2];
                to += 3;
                from += 4;
            }
        }
    }
} // namespace

namespace kitty
{
    // About 300 KB for the compressor alone, so not on a pool thread's stack.
    struct PngEncoder::Worker
    {
        tdefl_compressor compressor{};
        output::detail::ByteBuffer rows;
    };

    PngEncoder::PngEncoder(platform::ThreadPool *pool) : m_pool(pool), m_workers(output::detail::slot_count(pool)) {}
    PngEncoder::~PngEncoder() = default;

    std::span<const uint8_t> PngEncoder::encode(const render::Image &image)
    {
        const size_t row_bytes = (size_t{ image.width } * (image.has_alpha ? 4u : 3u)) + 1u;
        const size_t raw_bytes = row_bytes * image.height;
        const size_t want = raw_bytes < MIN_SPLIT_BYTES ? 1u : std::min(MAX_BANDS, raw_bytes / MIN_BAND_BYTES);
        const size_t band_rows = (image.height + want - 1) / want;
        const size_t bands = (image.height + band_rows - 1) / band_rows;
        // mz_compressBound covers rows that do not compress; the rest is the chunk around them, the
        // zlib header of the first band, the sync flush marker and slack.
        const size_t band_bytes = row_bytes * band_rows;
        const size_t stride = mz_compressBound(static_cast<mz_ulong>(band_bytes)) + 64u;
        uint8_t *const blocks = m_bands.reserve(stride * bands);
        m_band_length.resize(bands);
        m_band_adler.resize(bands);

        const auto band_begin = [&](size_t band)
        { return static_cast<uint32_t>(std::min<size_t>(image.height, band * band_rows)); };
        const auto encode_band = [&](size_t band, size_t slot)
        {
            std::unique_ptr<Worker> &worker = m_workers[slot];
            if (!worker)
            {
                worker = std::make_unique<Worker>();
            }
            const uint32_t y0 = band_begin(band);
            const uint32_t y1 = band_begin(band + 1);
            const size_t length = row_bytes * (y1 - y0);
            uint8_t *const rows = worker->rows.reserve(length);
            stage_rows(image, y0, y1, rows);
            m_band_adler[band] = static_cast<uint32_t>(mz_adler32(MZ_ADLER32_INIT, rows, length));

            uint8_t *const chunk = blocks + (stride * band);
            const size_t head = band == 0 ? ZLIB_HEAD.size() : 0u;
            std::copy_n(ZLIB_HEAD.begin(), head, chunk + CHUNK_HEAD);
            // Negative window bits: raw deflate, since all bands share one zlib header.
            const auto flags =
                static_cast<int>(tdefl_create_comp_flags_from_zip_params(DEFLATE_LEVEL, -15, MZ_DEFAULT_STRATEGY));
            size_t taken = length;
            const size_t room = stride - CHUNK_HEAD - head - CHUNK_TAIL;
            size_t written = room;
            const bool started =
                tdefl_init(&worker->compressor, nullptr, nullptr, flags) == TDEFL_STATUS_OKAY &&
                tdefl_compress(
                    &worker->compressor, rows, &taken, chunk + CHUNK_HEAD + head, &written, TDEFL_SYNC_FLUSH
                ) == TDEFL_STATUS_OKAY;
            // miniz may report OKAY with a flush tail still pending when the output is full.
            if (!started || taken != length || written == room)
            {
                throw std::runtime_error("cannot compress a frame");
            }
            m_band_length[band] = finish_chunk(chunk, "IDAT", head + written);
        };
        output::detail::for_ranges(
            m_pool, bands, 1,
            [&](size_t begin, size_t end, size_t slot)
            {
                for (size_t band = begin; band < end; band++)
                {
                    encode_band(band, slot);
                }
            }
        );

        size_t total = 128; // everything but the bands, with room to spare
        uint32_t adler = MZ_ADLER32_INIT;
        for (size_t band = 0; band < bands; band++)
        {
            total += m_band_length[band];
            adler = adler_combine(adler, m_band_adler[band], row_bytes * (band_begin(band + 1) - band_begin(band)));
        }

        uint8_t *const file = m_file.reserve(total);
        size_t at = SIGNATURE.size();
        std::ranges::copy(SIGNATURE, file);
        std::array<uint8_t, 13> header = {};
        put_u32(header.data(), image.width);
        put_u32(header.data() + 4, image.height);
        header[8] = 8;                       // bits per channel
        header[9] = image.has_alpha ? 6 : 2; // RGBA or RGB
        at += put_chunk(file + at, "IHDR", header);
        at += put_chunk(file + at, "sRGB", std::array<uint8_t, 1>{ 0 }); // perceptual intent
        for (size_t band = 0; band < bands; band++)
        {
            std::memcpy(file + at, blocks + (stride * band), m_band_length[band]);
            at += m_band_length[band];
        }
        // An empty last block (BFINAL=1, BTYPE=fixed, end of block) and the checksum.
        std::array<uint8_t, 6> tail = { 0x03, 0x00 };
        put_u32(tail.data() + 2, adler);
        at += put_chunk(file + at, "IDAT", tail);
        at += put_chunk(file + at, "IEND", std::array<uint8_t, 0>{});
        return { file, at };
    }
} // namespace kitty
