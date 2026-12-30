#include "src/output/kitty/kitty_presenter.h"

#include "src/output/escape.h"
#include "src/output/kitty/kitty.h"
#include "src/output/kitty/png_encoder.h"
#include "src/output/kitty/sizes.h"
#include "src/output/parallel.h"
#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/platform/kept_frames.h"
#include "src/platform/shared_memory.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace output
{
    namespace
    {
        // Object names without kept memory rotate, so a frame the terminal has not read yet is not
        // overwritten. This is slack, not backpressure: a stalled terminal may drop a frame before the
        // next one.
        constexpr unsigned SHM_RING = 4;

        // Each size is this much of the next one's side.
        constexpr double SIZE_STEP = 0.9;
        constexpr int SIZES = 34; // down to 3%

        // Copying waits for the memory: a second thread helps, more only wait for it together.
        constexpr size_t COPY_THREADS = 2;
        constexpr size_t LEAST_COPY = size_t{ 1 } << 20U; // bytes a thread

        double scale(int rung)
        {
            return std::pow(SIZE_STEP, SIZES - 1 - rung);
        }

        std::array<Rung, SIZES> make_rungs()
        {
            std::array<Rung, SIZES> rungs;
            for (int i = 0; i < SIZES; i++)
            {
                const double side = scale(i);
                rungs.at(static_cast<size_t>(i)) = { .cost = side * side, .look = side, .pixels = side * side };
            }
            return rungs;
        }

        void shm_ring_name(char *buf, size_t cap, unsigned slot)
        {
            std::snprintf(buf, cap, "/rasterminal-%lu-%u", platform::process_id(), slot);
        }

        class KittyPresenter final : public Presenter
        {
          public:
            explicit KittyPresenter(platform::ThreadPool *pool) : m_pool(pool), m_rungs(make_rungs()), m_png(pool) {}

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
                return kitty_sizes::full(area, cell);
            }

            [[nodiscard]] std::span<const Rung> rungs() const override { return m_rungs; }

            [[nodiscard]] PixelSize
            motion_size(int rung, terminal::CellRect area, terminal::CellMetrics cell) const override
            {
                return kitty_sizes::scaled(render_size(area, cell), scale(rung));
            }

            void encode(
                const render::Image &image, terminal::CellRect area, terminal::CellMetrics cell, std::string &out
            ) override;

            void forget(bool cut) override
            {
                m_forgotten = true;
                m_cut = m_cut || cut;
            }

            void release_memory() override { m_kept.release(); }

            bool set_pixel_limit(PixelSize /*limit*/) override { return false; }

            void withdraw(std::string &out) override { remove_image(out); }
            [[nodiscard]] std::string_view emergency_removal() const override { return kitty::CUT_AND_DELETE_IMAGES; }

            [[nodiscard]] Traits traits() const override
            {
                return { .keeps_alpha = true,
                         .needs_cell_size = true,
                         .dithers = true,
                         .first_rung = SIZES - 1,
                         .keeps_memory = true };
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
                    kitty::append_delete(out, kitty::IMAGE_ID);
                }
                m_shown = false;
                m_cut = false;
            }
            bool transmit_kept(const render::Image &image, terminal::CellRect area, std::string &out);
            bool transmit_shm(const render::Image &image, terminal::CellRect area, std::string &out);
            void transmit_direct(const render::Image &image, terminal::CellRect area, std::string &out);

            platform::ThreadPool *m_pool;
            std::array<Rung, SIZES> m_rungs;
            platform::KeptFrames m_kept;
            size_t m_too_large = 0; // a frame of this many bytes found no room in kept memory
            unsigned m_shm_seq = 0;
            // An image this presenter sent may still be on screen.
            bool m_shown = false;
            bool m_forgotten = false;
            bool m_cut = false;
            kitty::PngEncoder m_png;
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
                    kitty::append_delete(out, kitty::IMAGE_ID);
                    m_shown = false;
                }
            }
            else
            {
                // The image is placed at the cursor; C=1 in the transmit keys leaves the cursor there.
                detail::append_cursor_position(out, area.row + 1u, area.col + 1u);
                // The next frame tries shared memory again.
                if (!transmit_kept(image, area, out) && !transmit_shm(image, area, out))
                {
                    transmit_direct(image, area, out);
                }
                m_shown = true;
            }
            m_stats = { detail::elapsed_ms(start), out.size() - before };
        }

        bool KittyPresenter::transmit_kept(const render::Image &image, terminal::CellRect area, std::string &out)
        {
            const size_t row_bytes = static_cast<size_t>(image.width) * 4u;
            const size_t size = row_bytes * image.height;
            if (size == m_too_large)
            {
                return false;
            }
            const std::span<unsigned char> memory = m_kept.acquire(size);
            const char *name = nullptr;
            // Only Linux has kept memory, which cppcheck's scan of every configuration reads as a constant
            // condition.
            // cppcheck-suppress knownConditionTrueFalse
            if (!memory.empty())
            {
                const size_t grain = std::max((image.height + COPY_THREADS - 1) / COPY_THREADS, LEAST_COPY / row_bytes);
                detail::for_ranges(
                    m_pool, image.height, grain,
                    [&](size_t begin, size_t end, size_t)
                    {
                        if (image.stride == row_bytes)
                        {
                            const unsigned char *rows = image.row(static_cast<uint32_t>(begin));
                            std::memcpy(memory.data() + (begin * row_bytes), rows, (end - begin) * row_bytes);
                            return;
                        }
                        for (size_t y = begin; y < end; y++)
                        {
                            const unsigned char *row = image.row(static_cast<uint32_t>(y));
                            std::memcpy(memory.data() + (y * row_bytes), row, row_bytes);
                        }
                    }
                );
                name = m_kept.publish();
            }
            if (name == nullptr)
            {
                // What is kept takes the room that a frame on its own could still have.
                m_too_large = size;
                m_kept.release();
                return false;
            }
            m_too_large = 0;
            kitty::append_transmit_shm(
                out, name, static_cast<int>(image.width), static_cast<int>(image.height), static_cast<int>(area.cols),
                static_cast<int>(area.rows)
            );
            return true;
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
                out, name, static_cast<int>(image.width), static_cast<int>(image.height), static_cast<int>(area.cols),
                static_cast<int>(area.rows)
            );
            return true;
        }

        void KittyPresenter::transmit_direct(const render::Image &image, terminal::CellRect area, std::string &out)
        {
            kitty::append_transmit_png(
                out, m_png.encode(image), kitty::IMAGE_ID, static_cast<int>(image.width),
                static_cast<int>(image.height), static_cast<int>(area.cols), static_cast<int>(area.rows)
            );
        }
    } // namespace

    std::unique_ptr<Presenter> make_kitty_presenter(platform::ThreadPool *pool)
    {
        return std::make_unique<KittyPresenter>(pool);
    }
} // namespace output
