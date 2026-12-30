#include "src/output/kitty/kitty_presenter.h"

#include "src/output/buffer.h"
#include "src/output/escape.h"
#include "src/output/kitty/kitty.h"
#include "src/output/parallel.h"
#include "src/output/presenter.h"
#include "src/platform/shared_memory.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"
#include "src/terminal/capabilities.h"

#include "miniz.h" // zlib deflate for direct transmission; the build sets its configuration

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace output
{
    namespace
    {
        // Object names rotate so a frame the terminal has not read yet is not overwritten. This
        // is slack, not backpressure: a stalled terminal may drop a frame before the next one.
        constexpr unsigned SHM_RING = 4;

        void shm_ring_name(char *buf, size_t cap, unsigned slot)
        {
            std::snprintf(buf, cap, "/rasterminal-%lu-%u", platform::process_id(), slot);
        }

        // Below this, splitting rows across the pool costs more than the copy it saves.
        constexpr size_t MIN_PARALLEL_PIXELS = size_t{ 1 } << 18u;

        // Below this one zlib stream is sub-millisecond, and chunks would only add framing: each
        // ends in a sync flush and loses its back-reference window.
        constexpr size_t MIN_CHUNKED_BYTES = size_t{ 1 } << 20u;
        constexpr size_t MIN_CHUNK_BYTES = size_t{ 64 } << 10u;
        // The chunk count follows the frame size alone, so the bytes do not depend on the pool.
        // 64 is what four chunks per worker gave on the 16-thread machine where the present path
        // was measured: enough to balance chunks of uneven compressibility.
        constexpr size_t MAX_CHUNKS = 64;

        // Level 1 captures most of a frame's redundancy at a fraction of the default's time.
        constexpr int DEFLATE_LEVEL = 1;

        // zlib's adler32_combine, absent from miniz, avoids a second pass over the frame.
        constexpr uint32_t ADLER_BASE = 65521u;
        // uint64_t throughout: rem * sum1 reaches 65520 * 65535, which overflows 32 bits.
        uint32_t adler_combine(uint32_t a1, uint32_t a2, size_t len2) noexcept
        {
            const uint64_t rem = len2 % ADLER_BASE;
            uint64_t sum1 = a1 & 0xFFFFu;
            uint64_t sum2 = (rem * sum1) % ADLER_BASE;
            sum1 += (a2 & 0xFFFFu) + ADLER_BASE - 1u;
            sum2 += ((a1 >> 16u) & 0xFFFFu) + ((a2 >> 16u) & 0xFFFFu) + ADLER_BASE - rem;
            if (sum1 >= ADLER_BASE)
            {
                sum1 -= ADLER_BASE;
            }
            if (sum1 >= ADLER_BASE)
            {
                sum1 -= ADLER_BASE;
            }
            if (sum2 >= (uint64_t{ ADLER_BASE } << 1u))
            {
                sum2 -= (uint64_t{ ADLER_BASE } << 1u);
            }
            if (sum2 >= ADLER_BASE)
            {
                sum2 -= ADLER_BASE;
            }
            return static_cast<uint32_t>(sum1 | (sum2 << 16u));
        }

        class KittyPresenter final : public Presenter
        {
          public:
            KittyPresenter(bool shared_memory, platform::ThreadPool *pool)
                : m_pool(pool), m_shared_memory(shared_memory), m_compressors(detail::slot_count(pool))
            {
            }

            ~KittyPresenter() override
            {
                // Reclaims frames the terminal never read and stale objects of this process.
                for (unsigned slot = 0; slot < SHM_RING; slot++)
                {
                    char name[64];
                    shm_ring_name(name, sizeof name, slot);
                    platform::shm_frame_remove(name);
                }
            }

            KittyPresenter(const KittyPresenter &) = delete;
            KittyPresenter &operator=(const KittyPresenter &) = delete;
            KittyPresenter(KittyPresenter &&) = delete;
            KittyPresenter &operator=(KittyPresenter &&) = delete;

            [[nodiscard]] PixelSize render_size(terminal::CellRect area, terminal::CellMetrics cell) const override
            {
                if (cell.width == 0 || cell.height == 0)
                {
                    return {};
                }
                return { area.cols * cell.width, area.rows * cell.height };
            }

            void encode(
                const render::Image &image, terminal::CellRect area, terminal::CellMetrics cell, std::string &out
            ) override;

            void forget(bool cut) override
            {
                m_forgotten = true;
                m_cut = m_cut || cut;
            }

            bool set_pixel_limit(PixelSize /*limit*/) override { return false; }

            void withdraw(std::string &out) override { remove_image(out); }
            [[nodiscard]] std::string_view emergency_removal() const override { return kitty::CUT_AND_DELETE_IMAGE; }

            // Shared memory sends RGBA as the image holds it, so dithering costs nothing there.
            // Direct transmission deflates it, and blue-noise dithering about doubled those bytes
            // per frame on glTF sample models and grew a plain gradient about 80 to 90 times.
            [[nodiscard]] Traits traits() const override
            {
                return { .keeps_alpha = true, .needs_cell_size = true, .dithers = m_shared_memory };
            }

            [[nodiscard]] PixelSize pixels_per_cell(terminal::CellMetrics cell) const override
            {
                return { cell.width, cell.height };
            }

            [[nodiscard]] const EncodeStats &stats() const override { return m_stats; }

          private:
            void remove_image(std::string &out)
            {
                // A transmission cut short leaves the terminal waiting for more chunks, and
                // Ghostty keeps partial uploads across deletes: finish it, then delete.
                if (m_cut)
                {
                    out += kitty::FINISH_TRANSMISSION;
                }
                if (m_cut || m_shown)
                {
                    out += kitty::DELETE_IMAGE;
                }
                m_shown = false;
                m_cut = false;
            }
            bool transmit_shm(const render::Image &image, terminal::CellRect area, std::string &out);
            void transmit_direct(const render::Image &image, terminal::CellRect area, std::string &out);
            // The payload for direct transmission as contiguous rows: the image itself when its
            // rows are already packed RGBA, else a staging copy.
            const uint8_t *stage(const render::Image &image, size_t bytes_per_pixel);
            // A zlib stream of `len` bytes in m_z; 0 when compression failed.
            size_t deflate(const uint8_t *src, size_t len);
            size_t deflate_chunks(const uint8_t *src, size_t len, size_t chunks);

            platform::ThreadPool *m_pool;
            bool m_shared_memory;
            unsigned m_shm_seq = 0;
            // An image this presenter sent may still be on screen.
            bool m_shown = false;
            bool m_forgotten = false;
            bool m_cut = false;
            detail::ByteBuffer m_raw;
            detail::ByteBuffer m_z;
            // Chunked deflate: one output block per chunk, the bytes each produced and its
            // Adler-32, and one compressor per pool slot. A compressor is about 300 KB, so it is
            // allocated once rather than on a worker's stack.
            detail::ByteBuffer m_chunk_out;
            std::vector<size_t> m_chunk_len;
            std::vector<uint32_t> m_chunk_adler;
            std::vector<std::unique_ptr<tdefl_compressor>> m_compressors;
            EncodeStats m_stats;
        };

        void KittyPresenter::encode(
            const render::Image &image, terminal::CellRect area, terminal::CellMetrics /*cell*/, std::string &out
        )
        {
            const auto start = std::chrono::steady_clock::now();
            const size_t before = out.size();
            if (m_forgotten)
            {
                remove_image(out);
                m_forgotten = false;
            }
            if (area.cols == 0 || area.rows == 0 || image.width == 0 || image.height == 0)
            {
                // Nothing to place; a zero-sized frame would not replace what is shown.
                if (m_shown)
                {
                    kitty::append_delete(out);
                    m_shown = false;
                }
            }
            else
            {
                // The image is placed at the cursor; C=1 in the transmit keys leaves the cursor there.
                detail::append_cursor_position(out, area.row + 1u, area.col + 1u);
                // A frame that cannot use shared memory goes direct; the next frame tries again.
                if (!m_shared_memory || !transmit_shm(image, area, out))
                {
                    transmit_direct(image, area, out);
                }
                m_shown = true;
            }
            m_stats = { detail::elapsed_ms(start), out.size() - before };
        }

        bool KittyPresenter::transmit_shm(const render::Image &image, terminal::CellRect area, std::string &out)
        {
            char name[64];
            shm_ring_name(name, sizeof name, m_shm_seq % SHM_RING);
            m_shm_seq++;

            // RGBA whether or not the image has alpha: the rows go in as they are, without a
            // conversion pass, and the bytes never cross the link.
            const size_t row_bytes = static_cast<size_t>(image.width) * 4u;
            platform::ShmFrame frame = platform::shm_frame_open(name, row_bytes * image.height);
            // The Windows stub never opens, which cppcheck's scan of every configuration reads as
            // a constant condition.
            // cppcheck-suppress knownConditionTrueFalse
            if (!frame.valid())
            {
                return false;
            }
            bool ok = true;
            if (image.stride == row_bytes)
            {
                ok = platform::shm_frame_append(frame, image.pixels, row_bytes * image.height);
            }
            else
            {
                for (uint32_t y = 0; y < image.height && ok; y++)
                {
                    ok = platform::shm_frame_append(frame, image.row(y), row_bytes);
                }
            }
            platform::shm_frame_close(frame);
            if (!ok)
            {
                // A torn frame is never transmitted.
                platform::shm_frame_remove(name);
                return false;
            }
            kitty::append_transmit_shm(
                out, name, kitty::PixelFormat::Rgba, static_cast<int>(image.width), static_cast<int>(image.height),
                static_cast<int>(area.cols), static_cast<int>(area.rows)
            );
            return true;
        }

        const uint8_t *KittyPresenter::stage(const render::Image &image, size_t bytes_per_pixel)
        {
            const size_t row_bytes = static_cast<size_t>(image.width) * bytes_per_pixel;
            if (bytes_per_pixel == 4 && image.stride == row_bytes)
            {
                return image.pixels;
            }
            uint8_t *raw = m_raw.reserve(row_bytes * image.height);
            const auto fill_rows = [&image, raw, row_bytes, bytes_per_pixel](size_t y0, size_t y1, size_t /*slot*/)
            {
                for (size_t y = y0; y < y1; y++)
                {
                    const uint8_t *src = image.row(static_cast<uint32_t>(y));
                    uint8_t *dst = raw + (y * row_bytes);
                    if (bytes_per_pixel == 4)
                    {
                        std::memcpy(dst, src, row_bytes);
                        continue;
                    }
                    for (uint32_t x = 0; x < image.width; x++)
                    {
                        dst[0] = src[0];
                        dst[1] = src[1];
                        dst[2] = src[2];
                        dst += 3;
                        src += 4;
                    }
                }
            };
            const size_t pixels = static_cast<size_t>(image.width) * image.height;
            platform::ThreadPool *pool = pixels >= MIN_PARALLEL_PIXELS ? m_pool : nullptr;
            const size_t ranges = detail::slot_count(pool) * 4u;
            detail::for_ranges(pool, image.height, (image.height + ranges - 1) / ranges, fill_rows);
            return raw;
        }

        // Independent raw-deflate chunks, each ending in a sync flush, joined into one zlib
        // stream. Returns 0 when any chunk failed.
        size_t KittyPresenter::deflate_chunks(const uint8_t *src, size_t len, size_t chunks)
        {
            const size_t per = (len + chunks - 1) / chunks;
            // mz_compressBound covers a chunk that does not compress; the rest is the sync flush
            // marker and slack.
            const size_t stride = mz_compressBound(static_cast<mz_ulong>(per)) + 64u;
            uint8_t *blocks = m_chunk_out.reserve(stride * chunks);
            m_chunk_len.assign(chunks, 0u);
            m_chunk_adler.assign(chunks, 0u);

            const auto deflate_chunks = [&](size_t c0, size_t c1, size_t slot)
            {
                for (size_t c = c0; c < c1; c++)
                {
                    const size_t lo = std::min(len, per * c);
                    const size_t hi = std::min(len, lo + per);
                    if (lo >= hi)
                    {
                        continue;
                    }
                    // This chunk's bytes are being read anyway, so its checksum rides along.
                    m_chunk_adler[c] = static_cast<uint32_t>(mz_adler32(MZ_ADLER32_INIT, src + lo, hi - lo));
                    std::unique_ptr<tdefl_compressor> &z = m_compressors[slot];
                    if (!z)
                    {
                        z = std::make_unique<tdefl_compressor>();
                    }
                    // Negative window bits: raw deflate, since the zlib container is written once below.
                    const auto flags = static_cast<int>(
                        tdefl_create_comp_flags_from_zip_params(DEFLATE_LEVEL, -15, MZ_DEFAULT_STRATEGY)
                    );
                    if (tdefl_init(z.get(), nullptr, nullptr, flags) != TDEFL_STATUS_OKAY)
                    {
                        continue;
                    }
                    size_t in_n = hi - lo;
                    size_t out_n = stride;
                    const tdefl_status st =
                        tdefl_compress(z.get(), src + lo, &in_n, blocks + (stride * c), &out_n, TDEFL_SYNC_FLUSH);
                    // miniz may report OKAY with a flush tail still pending when the output is
                    // full; such a chunk is truncated.
                    if (st == TDEFL_STATUS_OKAY && in_n == hi - lo && out_n < stride)
                    {
                        m_chunk_len[c] = out_n;
                    }
                }
            };
            try
            {
                detail::for_ranges(m_pool, chunks, 1, deflate_chunks);
            }
            catch (const std::bad_alloc &)
            {
                return 0;
            }

            size_t total = 2u; // zlib header
            for (size_t c = 0; c < chunks; c++)
            {
                if (m_chunk_len[c] == 0 && std::min(len, per * c) < len)
                {
                    return 0;
                }
                total += m_chunk_len[c];
            }
            total += 6u; // final empty block and Adler-32

            uint8_t *z = m_z.reserve(total);
            size_t at = 0;
            // CMF and FLG for deflate with a 32 KB window; 0x7801 % 31 == 0, as zlib requires.
            z[at++] = 0x78;
            z[at++] = 0x01;
            for (size_t c = 0; c < chunks; c++)
            {
                std::memcpy(z + at, blocks + (stride * c), m_chunk_len[c]);
                at += m_chunk_len[c];
            }
            // BFINAL=1, BTYPE=fixed, then the end-of-block symbol, zero-padded.
            z[at++] = 0x03;
            z[at++] = 0x00;
            // Folding the chunk checksums in order reproduces the whole stream's. The seed is the
            // checksum of nothing.
            uint32_t adler = MZ_ADLER32_INIT;
            for (size_t c = 0; c < chunks; c++)
            {
                const size_t lo = std::min(len, per * c);
                const size_t hi = std::min(len, lo + per);
                if (lo < hi)
                {
                    adler = adler_combine(adler, m_chunk_adler[c], hi - lo);
                }
            }
            z[at++] = static_cast<uint8_t>(adler >> 24u);
            z[at++] = static_cast<uint8_t>(adler >> 16u);
            z[at++] = static_cast<uint8_t>(adler >> 8u);
            z[at++] = static_cast<uint8_t>(adler);
            return at;
        }

        size_t KittyPresenter::deflate(const uint8_t *src, size_t len)
        {
            if (len >= MIN_CHUNKED_BYTES)
            {
                const size_t chunks = std::min(MAX_CHUNKS, len / MIN_CHUNK_BYTES);
                const size_t n = deflate_chunks(src, len, chunks);
                if (n != 0)
                {
                    return n;
                }
            }
            // unsigned int, not mz_ulong: mz_ulong is unsigned long, which is size_t on LP64 (a
            // cast trips -Wuseless-cast) but 32-bit on LLP64. A frame is far below either bound.
            const auto src_len = static_cast<unsigned int>(len);
            mz_ulong z_len = mz_compressBound(src_len);
            uint8_t *z = m_z.reserve(z_len);
            if (mz_compress2(z, &z_len, src, src_len, DEFLATE_LEVEL) == MZ_OK)
            {
                return z_len;
            }
            return 0;
        }

        void KittyPresenter::transmit_direct(const render::Image &image, terminal::CellRect area, std::string &out)
        {
            const kitty::PixelFormat format = image.has_alpha ? kitty::PixelFormat::Rgba : kitty::PixelFormat::Rgb;
            const size_t bytes_per_pixel = image.has_alpha ? 4u : 3u;
            const uint8_t *raw = stage(image, bytes_per_pixel);
            const size_t raw_len = static_cast<size_t>(image.width) * image.height * bytes_per_pixel;
            const size_t z_len = deflate(raw, raw_len);
            const auto w = static_cast<int>(image.width);
            const auto h = static_cast<int>(image.height);
            const auto cols = static_cast<int>(area.cols);
            const auto rows = static_cast<int>(area.rows);
            if (z_len != 0)
            {
                kitty::append_transmit_direct(out, m_z.data(), z_len, format, w, h, cols, rows, true);
                return;
            }
            // A failed compression sends the same pixels uncompressed.
            kitty::append_transmit_direct(out, raw, raw_len, format, w, h, cols, rows, false);
        }
    } // namespace

    std::unique_ptr<Presenter> make_kitty_presenter(const terminal::Capabilities &caps, platform::ThreadPool *pool)
    {
        return std::make_unique<KittyPresenter>(caps.kitty_shared_memory, pool);
    }
} // namespace output
