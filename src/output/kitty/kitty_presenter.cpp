#include "src/output/kitty/kitty_presenter.h"

#include "src/output/escape.h"
#include "src/output/kitty/kitty.h"
#include "src/output/kitty/png_encoder.h"
#include "src/output/presenter.h"
#include "src/platform/shared_memory.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"
#include "src/terminal/capabilities.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>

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

        class KittyPresenter final : public Presenter
        {
          public:
            KittyPresenter(bool shared_memory, platform::ThreadPool *pool) : m_shared_memory(shared_memory), m_png(pool)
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
            [[nodiscard]] std::string_view emergency_removal() const override { return kitty::CUT_AND_DELETE_IMAGES; }

            // Shared memory sends RGBA as the image holds it, so dithering costs nothing there.
            // PNG deflates it, and blue-noise dithering about doubled those bytes per frame on glTF
            // sample models and grew a plain gradient about 80 to 90 times.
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
                    kitty::append_delete(out, kitty::IMAGE_ID);
                }
                m_shown = false;
                m_cut = false;
            }
            bool transmit_shm(const render::Image &image, terminal::CellRect area, std::string &out);
            void transmit_direct(const render::Image &image, terminal::CellRect area, std::string &out);

            bool m_shared_memory;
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

    std::unique_ptr<Presenter> make_kitty_presenter(const terminal::Capabilities &caps, platform::ThreadPool *pool)
    {
        return std::make_unique<KittyPresenter>(caps.kitty_shared_memory, pool);
    }
} // namespace output
