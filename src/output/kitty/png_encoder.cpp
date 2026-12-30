#include "src/output/kitty/png_encoder.h"

#include "src/output/buffer.h"
#include "src/output/kitty/checksums.h"
#include "src/output/kitty/deflate.h"
#include "src/output/kitty/png_kernels.h"
#include "src/output/kitty/png_matchers.h"
#include "src/output/parallel.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/simd/levels.h"
#include "src/terminal/color.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

namespace
{
    using kitty::PngFilter;

    // Large enough that a band's Huffman codes and its first row, which has less to be predicted from,
    // cost little, and small enough that the codes fit what is in it.
    constexpr size_t BAND_BYTES = size_t{ 128 } << 10u;
    // Of palette indices, which take longer for each byte. The files stayed as large as with 128 KB.
    constexpr size_t INDEX_BAND_BYTES = size_t{ 64 } << 10u;
    // The band count follows the frame size alone, so the bytes do not depend on the pool. 64 is
    // four bands per worker on a 16-thread machine, enough to balance bands that compress
    // unevenly.
    constexpr size_t MAX_BANDS = 64;
    constexpr size_t MIN_BAND_ROWS = 8;

    // Rows with fewer busy pixels, 1 in so many, are not worth rounding.
    constexpr size_t FEW_BUSY = 50;

    // A band smaller than this part of its rows is flat, and unfiltered rows cannot win much there.
    constexpr size_t FLAT_PART = 64;

    // Before and after a chunk's data: length and type, then the CRC of type and data.
    constexpr size_t CHUNK_LENGTH = 4;
    constexpr size_t CHUNK_HEAD = 8;
    constexpr size_t CHUNK_TAIL = 4;

    constexpr std::array<uint8_t, 8> SIGNATURE = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n' };
    // CMF and FLG for deflate with a 32 KB window; 0x7801 % 31 == 0, as zlib requires.
    constexpr std::array<uint8_t, 2> ZLIB_HEAD = { 0x78, 0x01 };
    constexpr size_t ZLIB_TAIL = 4; // the Adler-32

    constexpr std::array<uint8_t, 4> IDAT = { 'I', 'D', 'A', 'T' };
    using IhdrData = std::array<uint8_t, 13>;
    using SrgbData = std::array<uint8_t, 1>;
    using IendData = std::array<uint8_t, 0>;
    constexpr size_t CHUNK_FRAME = CHUNK_HEAD + CHUNK_TAIL;
    constexpr size_t PALETTE_ENTRY = 3;
    constexpr size_t FILE_HEAD = SIGNATURE.size() + CHUNK_FRAME + IhdrData().size() + CHUNK_FRAME + SrgbData().size();
    constexpr size_t FILE_TAIL = CHUNK_FRAME + IendData().size();

    void put_u32(uint8_t *to, uint32_t value) noexcept
    {
        to[0] = static_cast<uint8_t>(value >> 24u);
        to[1] = static_cast<uint8_t>(value >> 16u);
        to[2] = static_cast<uint8_t>(value >> 8u);
        to[3] = static_cast<uint8_t>(value);
    }

    // Returns the end.
    uint8_t *put_chunk(uint8_t *to, const char (&type)[5], std::span<const uint8_t> data)
    {
        put_u32(to, static_cast<uint32_t>(data.size()));
        std::memcpy(to + CHUNK_LENGTH, type, 4);
        std::ranges::copy(data, to + CHUNK_HEAD);
        put_u32(to + CHUNK_HEAD + data.size(), kitty::crc32(0, to + CHUNK_LENGTH, 4 + data.size()));
        return to + CHUNK_FRAME + data.size();
    }

    PngFilter cheapest(const kitty::FilterCosts &costs) noexcept
    {
        const auto cost = [&costs](PngFilter filter)
        {
            const uint64_t sum = costs[static_cast<size_t>(filter)];
            // Terminals undo these two pixel by pixel, which takes them several times as long.
            const bool slow = filter == PngFilter::Average || filter == PngFilter::Paeth;
            return slow ? sum + (sum / 10) : sum;
        };
        PngFilter best = PngFilter::Up;
        for (const PngFilter filter : { PngFilter::Sub, PngFilter::Paeth, PngFilter::Average })
        {
            if (cost(filter) < cost(best))
            {
                best = filter;
            }
        }
        return best;
    }
} // namespace

namespace kitty
{
    // Compresses one band at a time.
    class PngEncoder::Worker
    {
      public:
        Worker()
            : m_filters(simd::at(simd::level(), dispatched_png_filters)),
              m_rounding(simd::at(simd::level(), dispatched_png_rounding))
        {
        }

        // Writes the band [begin, end) as deflate blocks and returns their end. `to` has room for the
        // band's stored_size and DEFLATE_SLACK.
        uint8_t *compress(
            const render::Image &image, uint32_t begin, uint32_t end, PngPixels pixels, uint8_t *to, uint32_t &adler
        );
        // The same for rows of numbers.
        uint8_t *compress(const IndexedImage &image, uint32_t begin, uint32_t end, uint8_t *to, uint32_t &adler);

      private:
        // How a rounded band treats a row.
        struct RowPlan
        {
            PngFilter filter = PngFilter::None;
            bool rounded = false;
        };

        // Rows [begin, end) as unfiltered PNG rows.
        void pack(const render::Image &image, uint32_t begin, uint32_t end, uint8_t *to) const;
        void filter_exact(const render::Image &image, uint32_t begin, uint32_t end);
        void filter_rounded(const render::Image &image, uint32_t begin, uint32_t end);

        PngFilterKernels m_filters;
        PngRoundingKernels m_rounding;
        PngRows m_rows; // the band's residuals
        output::detail::ByteBuffer m_pixels;
        output::detail::ByteBuffer m_residuals;
        output::detail::ByteBuffer m_above; // zeros above the first row
        output::detail::ByteBuffer m_busy;
        std::vector<RowPlan> m_plans;
        std::vector<uint64_t> m_zeros;
        PixelMatcher m_matcher;
        IndexMatcher m_index_matcher;
        DeflateBlock m_filtered;
        DeflateBlock m_plain;
    };

    void PngEncoder::Worker::pack(const render::Image &image, uint32_t begin, uint32_t end, uint8_t *to) const
    {
        for (uint32_t y = begin; y < end; y++)
        {
            *to++ = static_cast<uint8_t>(PngFilter::None);
            if (image.has_alpha)
            {
                std::memcpy(to, image.row(y), size_t{ image.width } * 4);
            }
            else
            {
                m_filters.pack_rgb(image.row(y), image.width, to);
            }
            to += m_rows.row_bytes() - 1;
        }
    }

    void PngEncoder::Worker::filter_exact(const render::Image &image, uint32_t begin, uint32_t end)
    {
        const size_t row_bytes = m_rows.row_bytes();
        uint8_t *const pixels = m_pixels.reserve(row_bytes * (m_rows.rows + 1));
        if (begin > 0)
        {
            pack(image, begin - 1, begin, pixels);
        }
        else
        {
            std::memset(pixels, 0, row_bytes);
        }
        pack(image, begin, end, pixels + row_bytes);
        uint8_t *to = m_residuals.reserve(m_rows.size());
        for (size_t i = 0; i < m_rows.rows; i++, to += row_bytes)
        {
            const uint8_t *above = pixels + (i * row_bytes) + 1;
            const uint8_t *row = above + row_bytes;
            const PngFilter filter = cheapest(m_filters.filter_costs(row, above, row_bytes - 1, m_rows.pixel_bytes));
            to[0] = static_cast<uint8_t>(filter);
            m_filters.filter(filter, row, above, row_bytes - 1, m_rows.pixel_bytes, to + 1);
        }
    }

    void PngEncoder::Worker::filter_rounded(const render::Image &image, uint32_t begin, uint32_t end)
    {
        const size_t row_bytes = m_rows.row_bytes();
        const size_t width = m_rows.width;
        // The rounding kernels set a byte behind each row, the next row's filter type or one more.
        uint8_t *const pixels = m_pixels.reserve(m_rows.size() + 1);
        uint8_t *const residuals = m_residuals.reserve(m_rows.size() + 1);
        uint8_t *const busy = m_busy.reserve(width * m_rows.rows);
        uint8_t *const zeros = m_above.reserve(row_bytes);
        std::memset(zeros, 0, row_bytes);
        pack(image, begin, end, pixels);

        // The filters are chosen by the image's own rows, before any is rounded.
        m_plans.resize(m_rows.rows);
        for (size_t i = 0; i < m_rows.rows; i++)
        {
            const uint32_t y = begin + static_cast<uint32_t>(i);
            const size_t count = m_rounding.find_busy(
                image.row(y), image.row(y > 0 ? y - 1 : y), image.row(y + 1 < image.height ? y + 1 : y), width,
                busy + (i * width)
            );
            const uint8_t *row = pixels + (i * row_bytes) + 1;
            RowPlan &plan = m_plans[i];
            plan.rounded = count * FEW_BUSY >= width;
            // How the row above the band gets rounded is another worker's business, so the first row
            // does not look at it.
            plan.filter =
                i == 0 ? PngFilter::Sub
                       : cheapest(m_filters.filter_costs(row, row - row_bytes, row_bytes - 1, m_rows.pixel_bytes));
            if (plan.rounded && i > 0 && plan.filter != PngFilter::Up)
            {
                plan.filter = PngFilter::Paeth;
            }
        }

        // From here on `pixels` turns into what the terminal will show, row by row.
        const auto above = [&](size_t i) { return i > 0 ? pixels + ((i - 1) * row_bytes) + 1 : zeros; };
        const auto rounded_row = [&](size_t i)
        {
            return RoundedRow{ .rgba = image.row(begin + static_cast<uint32_t>(i)),
                               .busy = busy + (i * width),
                               .above = above(i),
                               .shown = pixels + (i * row_bytes) + 1,
                               .residuals = residuals + (i * row_bytes) + 1 };
        };
        const auto goes_by_paeth = [&](size_t i)
        { return i < m_rows.rows && m_plans[i].rounded && m_plans[i].filter != PngFilter::Up; };
        for (size_t i = 0; i < m_rows.rows; i++)
        {
            if (goes_by_paeth(i))
            {
                std::array<RoundedRow, PAETH_ROWS> rows;
                size_t count = 0;
                for (; count < rows.size() && goes_by_paeth(i + count); count++)
                {
                    rows[count] = rounded_row(i + count);
                }
                m_rounding.round_paeth(rows.data(), count, width, m_rows.pixel_bytes);
                i += count - 1;
            }
            else if (m_plans[i].rounded)
            {
                m_rounding.round_up(rounded_row(i), width, m_rows.pixel_bytes);
            }
            else
            {
                m_filters.filter(
                    m_plans[i].filter, pixels + (i * row_bytes) + 1, above(i), row_bytes - 1, m_rows.pixel_bytes,
                    residuals + (i * row_bytes) + 1
                );
            }
        }
        for (size_t i = 0; i < m_rows.rows; i++)
        {
            residuals[i * row_bytes] = static_cast<uint8_t>(m_plans[i].filter);
        }
    }

    uint8_t *PngEncoder::Worker::compress(
        const render::Image &image, uint32_t begin, uint32_t end, PngPixels pixels, uint8_t *to, uint32_t &adler
    )
    {
        const bool last = end == image.height;
        m_rows = { .width = image.width, .rows = end - begin, .pixel_bytes = image.has_alpha ? 4u : 3u };
        const size_t size = m_rows.size();
        if (pixels == PngPixels::Rounded)
        {
            filter_rounded(image, begin, end);
        }
        else
        {
            filter_exact(image, begin, end);
        }
        m_rows.bytes = m_residuals.data();

        m_zeros.resize((size + 63) / 64);
        m_filters.find_zeros(m_rows.bytes, size, m_zeros.data());
        m_filtered.clear();
        match_zero_runs(m_zeros, size, m_filtered);
        const size_t filtered_size = m_filtered.plan({ m_rows.bytes, size }, last);

        const size_t stored = stored_size(size);
        const bool try_plain = filtered_size > size / FLAT_PART && repeats_colors(image, begin, end);
        if (try_plain || filtered_size >= stored)
        {
            // The image's own pixels, since rounding turns equal colors into different ones.
            uint8_t *const bytes = m_pixels.data();
            pack(image, begin, end, bytes);
            PngRows plain = m_rows;
            plain.bytes = bytes;
            size_t plain_size = stored;
            if (try_plain)
            {
                m_plain.clear();
                m_matcher.match(plain, m_plain);
                plain_size = m_plain.plan({ bytes, size }, last);
            }
            if (std::min(plain_size, stored) <= filtered_size)
            {
                adler = m_filters.adler32(bytes, size);
                return plain_size < stored ? m_plain.write({ bytes, size }, to)
                                           : write_stored({ bytes, size }, last, to);
            }
        }
        adler = m_filters.adler32(m_rows.bytes, size);
        return m_filtered.write({ m_rows.bytes, size }, to);
    }

    uint8_t *
    PngEncoder::Worker::compress(const IndexedImage &image, uint32_t begin, uint32_t end, uint8_t *to, uint32_t &adler)
    {
        const bool last = end == image.height;
        m_rows = { .width = image.width, .rows = end - begin, .pixel_bytes = 1 };
        const size_t size = m_rows.size();
        uint8_t *const bytes = m_pixels.reserve(size);
        for (uint32_t y = begin; y < end; y++)
        {
            uint8_t *const row = bytes + ((y - begin) * m_rows.row_bytes());
            row[0] = static_cast<uint8_t>(PngFilter::None);
            std::memcpy(row + 1, image.indices + (size_t{ y } * image.width), image.width);
        }
        m_rows.bytes = bytes;
        adler = m_filters.adler32(bytes, size);
        m_plain.clear();
        m_index_matcher.match(m_rows, m_plain);
        return m_plain.plan({ bytes, size }, last) < stored_size(size) ? m_plain.write({ bytes, size }, to)
                                                                       : write_stored({ bytes, size }, last, to);
    }

    PngEncoder::PngEncoder(platform::ThreadPool *pool) : m_pool(pool), m_workers(output::detail::slot_count(pool)) {}
    PngEncoder::~PngEncoder() = default;

    std::span<const uint8_t> PngEncoder::encode(const render::Image &image, PngPixels pixels)
    {
        const Format format{ .width = image.width,
                             .height = image.height,
                             .pixel_bytes = image.has_alpha ? 4u : 3u,
                             .color_type = static_cast<uint8_t>(image.has_alpha ? 6 : 2),
                             .colors = {} };
        return write(
            format, [&](Worker &worker, uint32_t begin, uint32_t end, uint8_t *to, uint32_t &adler)
            { return worker.compress(image, begin, end, pixels, to, adler); }
        );
    }

    std::span<const uint8_t> PngEncoder::encode(const IndexedImage &image)
    {
        const Format format{
            .width = image.width, .height = image.height, .pixel_bytes = 1, .color_type = 3, .colors = image.colors
        };
        return write(
            format, [&](Worker &worker, uint32_t begin, uint32_t end, uint8_t *to, uint32_t &adler)
            { return worker.compress(image, begin, end, to, adler); }
        );
    }

    template <class Compress> std::span<const uint8_t> PngEncoder::write(const Format &format, const Compress &compress)
    {
        const size_t row_bytes = (size_t{ format.width } * format.pixel_bytes) + 1u;
        const size_t band_bytes = format.pixel_bytes == 1 ? INDEX_BAND_BYTES : BAND_BYTES;
        const size_t want = std::clamp(row_bytes * format.height / band_bytes, size_t{ 1 }, MAX_BANDS);
        const size_t band_rows = std::max(MIN_BAND_ROWS, (format.height + want - 1) / want);
        const size_t bands = (format.height + band_rows - 1) / band_rows;
        const size_t stride = CHUNK_HEAD + ZLIB_HEAD.size() + stored_size(row_bytes * band_rows) + DEFLATE_SLACK;
        uint8_t *const chunks = m_chunks.reserve(stride * bands);
        m_bands.resize(bands);

        const auto band_begin = [&](size_t band)
        { return static_cast<uint32_t>(std::min<size_t>(format.height, band * band_rows)); };
        output::detail::for_ranges(
            m_pool, bands, 1,
            [&](size_t band, size_t /*end*/, size_t slot)
            {
                std::unique_ptr<Worker> &worker = m_workers[slot];
                if (!worker)
                {
                    worker = std::make_unique<Worker>();
                }
                uint8_t *const chunk = chunks + (stride * band);
                std::ranges::copy(IDAT, chunk + CHUNK_LENGTH);
                uint8_t *end = chunk + CHUNK_HEAD;
                if (band == 0)
                {
                    end = std::ranges::copy(ZLIB_HEAD, end).out;
                }
                Band &result = m_bands[band];
                end = compress(*worker, band_begin(band), band_begin(band + 1), end, result.adler);
                result.chunk_size = static_cast<size_t>(end - chunk);
                result.crc = crc32(0, chunk + CHUNK_LENGTH, result.chunk_size - CHUNK_LENGTH);
            }
        );

        uint32_t adler = ADLER_START;
        for (size_t band = 0; band < bands; band++)
        {
            const size_t rows = band_begin(band + 1) - band_begin(band);
            adler = adler_combine(adler, m_bands[band].adler, row_bytes * rows);
        }
        // The slack behind the last band has room for it.
        static_assert(ZLIB_TAIL <= DEFLATE_SLACK);
        Band &last = m_bands.back();
        uint8_t *const stream_end = chunks + (stride * (bands - 1)) + last.chunk_size;
        put_u32(stream_end, adler);
        last.crc = crc32(last.crc, stream_end, ZLIB_TAIL);
        last.chunk_size += ZLIB_TAIL;

        m_places.resize(bands + 1);
        const size_t palette_bytes = format.colors.size() * PALETTE_ENTRY;
        m_places[0] = FILE_HEAD + (palette_bytes == 0 ? 0 : CHUNK_FRAME + palette_bytes);
        for (size_t band = 0; band < bands; band++)
        {
            m_places[band + 1] = m_places[band] + m_bands[band].chunk_size + CHUNK_TAIL;
        }
        const size_t file_size = m_places[bands] + FILE_TAIL;
        uint8_t *const file = m_file.reserve(file_size);

        IhdrData header = {};
        put_u32(header.data(), format.width);
        put_u32(header.data() + 4, format.height);
        header[8] = 8; // bits per channel, or of a number
        header[9] = format.color_type;
        uint8_t *to = std::ranges::copy(SIGNATURE, file).out;
        to = put_chunk(to, "IHDR", header);
        to = put_chunk(to, "sRGB", SrgbData{ 0 }); // perceptual intent
        if (palette_bytes != 0)
        {
            std::array<uint8_t, 256 * PALETTE_ENTRY> entries{};
            for (size_t i = 0; i < format.colors.size(); i++)
            {
                const Color color = format.colors[i];
                std::ranges::copy(std::array{ color.r, color.g, color.b }, entries.data() + (i * PALETTE_ENTRY));
            }
            put_chunk(to, "PLTE", std::span(entries).first(palette_bytes));
        }
        output::detail::for_ranges(
            m_pool, bands, 1,
            [&](size_t band, size_t /*end*/, size_t /*slot*/)
            {
                const Band &from = m_bands[band];
                uint8_t *const chunk = file + m_places[band];
                std::memcpy(chunk, chunks + (stride * band), from.chunk_size);
                put_u32(chunk, static_cast<uint32_t>(from.chunk_size - CHUNK_HEAD));
                put_u32(chunk + from.chunk_size, from.crc);
            }
        );
        put_chunk(file + m_places[bands], "IEND", IendData{});
        return { file, file_size };
    }
} // namespace kitty
