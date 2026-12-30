#include "src/output/sixel/sixel_presenter.h"

#include "src/output/escape.h"
#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/output/sixel/encoder.h"
#include "src/output/sixel/sixel.h"
#include "src/output/sixel/sixel_rungs.h"
#include "src/output/sixel/strips.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/session.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace output
{
    namespace
    {
        // Inputs are capped here so the products below stay far inside 64 bits.
        constexpr uint32_t MAX_FIT_INPUT = 0x7FFF;
        // The longest side of an image; a larger one shrinks to it, keeping its aspect ratio.
        constexpr uint64_t MAX_SIDE = 8192;

        // The largest 1:1 image that fits `area` and the terminal's limits (0 for none), in whole
        // sixel bands: terminals round a partial band into a scroll.
        PixelSize fit(terminal::CellRect area, terminal::CellMetrics cell, uint32_t max_w, uint32_t max_h)
        {
            const auto capped = [](uint32_t v) { return uint64_t{ std::min(v, MAX_FIT_INPUT) }; };
            uint64_t w = capped(area.cols) * capped(cell.width);
            uint64_t h = capped(area.rows) * capped(cell.height);
            if (max_w > 0)
            {
                w = std::min(w, capped(max_w));
            }
            if (max_h > 0)
            {
                h = std::min(h, capped(max_h));
            }
            const uint64_t longest = std::max(w, h);
            if (longest > MAX_SIDE)
            {
                // A nonzero short side stays at least one pixel.
                w = w > 0 ? std::max<uint64_t>(1, w * MAX_SIDE / longest) : 0;
                h = h > 0 ? std::max<uint64_t>(1, h * MAX_SIDE / longest) : 0;
            }
            h -= h % sixel::BAND_ROWS;
            return { static_cast<uint32_t>(w), static_cast<uint32_t>(h) };
        }

        // How many cells `px` pixels cover, ceiling division.
        uint32_t cells_spanned(uint32_t px, uint32_t cell_px) noexcept
        {
            return (px / cell_px) + static_cast<uint32_t>(px % cell_px != 0);
        }

        // A picture above the byte limit in all its parts halves its colors down to this.
        constexpr uint32_t LEAST_COLORS = 8;

        class SixelPresenter final : public Presenter
        {
          public:
            SixelPresenter(const terminal::Capabilities &caps, platform::ThreadPool *pool)
                : m_max_w(caps.sixel_max_width), m_max_h(caps.sixel_max_height),
                  m_max_bytes(caps.quirks.sixel_max_bytes), m_clear_every(caps.quirks.sixel_clear_every),
                  m_most_parts(caps.quirks.most_sixel_images), m_rungs(caps.sixel_registers),
                  m_encoder(pool, caps.quirks.sixel_over_sixel)
            {
            }

            [[nodiscard]] PixelSize render_size(terminal::CellRect area, terminal::CellMetrics cell) const override
            {
                if (cell.width == 0 || cell.height == 0)
                {
                    return {};
                }
                return fit(area, cell, m_max_w, m_max_h);
            }

            [[nodiscard]] std::span<const Rung> rungs(PixelSize whole) const override { return m_rungs.list(whole); }

            [[nodiscard]] PixelSize
            motion_size(int rung, terminal::CellRect area, terminal::CellMetrics cell) const override
            {
                const PixelSize whole = render_size(area, cell);
                return in_pixels(whole, m_rungs.look(whole, rung).pixel);
            }

            void set_rung(int rung, bool resting) override
            {
                m_rung = rung;
                m_resting = resting;
            }

            // Between two images.
            [[nodiscard]] size_t cut(std::string &picture, size_t from) const override
            {
                const size_t end =
                    picture.find(sixel::FOOTER, std::max(from, sixel::FOOTER.size()) - sixel::FOOTER.size());
                return end == std::string::npos ? picture.size() : end + sixel::FOOTER.size();
            }

            // Every image of it that arrived is whole, so nothing has to end it.
            void abandon(std::string & /*out*/) override { m_encoder.forget_screen(); }

            void encode(
                const render::Image &image, terminal::CellRect area, terminal::CellMetrics cell, std::string &out
            ) override
            {
                const auto start = std::chrono::steady_clock::now();
                const size_t before = out.size();
                if (image.width != 0 && image.height != 0 && area.cols != 0 && area.rows != 0)
                {
                    draw(image, area, cell, out);
                }
                m_stats.encode_ms = detail::elapsed_ms(start);
                m_stats.bytes = out.size() - before;
            }

            void forget(bool /*cut*/) override
            {
                m_encoder.forget_screen();
                m_parts = 1;
                m_since_clear = 0;
                m_most_colors = sixel::MAX_REGISTERS;
            }

            bool set_pixel_limit(PixelSize limit) override
            {
                const bool changed = limit.width != m_max_w || limit.height != m_max_h;
                m_max_w = limit.width;
                m_max_h = limit.height;
                return changed;
            }

            // A screen clear erases sixel pixels.
            void withdraw(std::string & /*out*/) override {}
            [[nodiscard]] std::string_view emergency_removal() const override { return {}; }

            // An image touching the bottom row scrolls the screen.
            [[nodiscard]] Traits traits() const override
            {
                return { .needs_cell_size = true,
                         .pixel_limit = true,
                         .reserved_rows = 1,
                         .first_rung = sixel::Rungs::FIRST,
                         .exact_cost = 1.6,
                         .moving_is_exact = false };
            }

            [[nodiscard]] PixelSize pixels_per_cell(terminal::CellMetrics cell) const override
            {
                return { cell.width, cell.height };
            }

            [[nodiscard]] const EncodeStats &stats() const override { return m_stats; }

          private:
            // Where the picture is, from the screen's corner.
            struct Place
            {
                uint32_t row = 0;
                uint32_t col = 0;
                PixelSize full;
                terminal::CellMetrics cell{ 1, 1 };

                [[nodiscard]] bool operator==(const Place &other) const noexcept
                {
                    return row == other.row && col == other.col && full.width == other.full.width &&
                           full.height == other.full.height && cell.width == other.cell.width &&
                           cell.height == other.cell.height;
                }
            };

            [[nodiscard]] static PixelSize in_pixels(PixelSize full, uint32_t pixel) noexcept
            {
                return { (full.width + pixel - 1) / pixel, (full.height + pixel - 1) / pixel };
            }

            // Cells before the image along one axis, centering it. The image goes at the area's
            // origin when the cell size is unknown or it does not fit.
            [[nodiscard]] static uint32_t offset(uint32_t px, uint32_t cells, uint32_t cell_px) noexcept
            {
                if (cell_px == 0)
                {
                    return 0;
                }
                const uint32_t used = cells_spanned(px, cell_px);
                return used < cells ? (cells - used) / 2 : 0;
            }

            void draw(const render::Image &image, terminal::CellRect area, terminal::CellMetrics cell, std::string &out)
            {
                PixelSize full = render_size(area, cell);
                const bool exact = m_resting && m_rung == static_cast<int>(rungs(full).size()) - 1;
                sixel::Look look = exact
                                       ? m_rungs.exact()
                                       : m_rungs.look(full, std::min(m_rung, static_cast<int>(rungs(full).size()) - 1));
                const PixelSize expected = in_pixels(full, look.pixel);
                if (image.width != expected.width || image.height != expected.height)
                {
                    // Not made for this area, so every pixel is one of the screen.
                    full = { image.width, image.height };
                    look.pixel = 1;
                    look.flat_limit = 0;
                }
                const Place place{ .row = area.row + offset(full.height, area.rows, cell.height),
                                   .col = area.col + offset(full.width, area.cols, cell.width),
                                   .full = full,
                                   .cell = { std::max(cell.width, 1u), std::max(cell.height, 1u) } };
                // Never into a resting picture, whose parts can wait for each other.
                const bool clears = m_clear_every != 0 && m_since_clear >= m_clear_every && !m_resting;
                if (clears)
                {
                    out += terminal::CLEAR_SCREEN;
                    m_since_clear = 0;
                }
                m_since_clear++;

                bool whole = clears || m_resting || !(place == m_place);
                m_place = place;
                m_strips.clear();
                if (m_resting)
                {
                    m_strips = sixel::find_strips(
                        image,
                        { .height = full.height, .pixel = look.pixel, .cell = place.cell.height, .most = m_most_parts }
                    );
                }
                // A moving frame starts from what the last one needed. A picture at rest tries all its
                // colors, and so does the first frame after it.
                if (m_resting)
                {
                    m_most_colors = sixel::MAX_REGISTERS;
                }
                look.colors = std::min(look.colors, m_most_colors);
                const size_t start = out.size();
                while (true)
                {
                    m_encoder.draw({ .image = image,
                                     .full = full,
                                     .cell = place.cell,
                                     .look = look,
                                     .whole = whole,
                                     .starts = m_strips });
                    if (append_parts(out) || look.colors <= LEAST_COLORS)
                    {
                        return;
                    }
                    // An image above the limit would stay blank, so fewer colors are better.
                    look.colors = std::max(LEAST_COLORS, look.colors / 2);
                    if (!m_resting)
                    {
                        m_most_colors = look.colors;
                    }
                    m_encoder.restart_palette();
                    whole = true;
                    out.resize(start);
                }
            }

            // What was drawn as one image or as several below each other. False when one is above the
            // limit.
            bool append_parts(std::string &out)
            {
                if (m_resting)
                {
                    return append_strips(out) <= limit();
                }
                // A part starts on a cell row, where the cursor can go, and holds whole bands.
                const uint32_t height = m_encoder.box().height();
                const uint32_t step = std::lcm(sixel::BAND_ROWS, m_place.cell.height);
                // NOLINTNEXTLINE(clang-analyzer-core.DivideZero): a cell is at least a pixel high
                const uint32_t steps = (height + step - 1) / step;
                const uint32_t most = m_max_bytes == 0 ? 1 : std::min(steps, m_most_parts);
                m_parts = std::min(m_parts, most);
                const size_t before = out.size();
                while (append_parts(out, m_parts, step) > limit())
                {
                    if (m_parts == most)
                    {
                        return false;
                    }
                    // The number only grows, since xterm replaces an image only by one of the same
                    // place and size. The tenth on top is for frames that grow a little.
                    const size_t want = ((out.size() - before) * 11 / 10 / m_max_bytes) + 1;
                    m_parts = static_cast<uint32_t>(std::clamp<size_t>(want, m_parts + 1, most));
                    out.resize(before);
                }
                return true;
            }

            [[nodiscard]] size_t limit() const noexcept
            {
                return m_max_bytes == 0 ? std::numeric_limits<size_t>::max() : m_max_bytes;
            }

            // Parts of the same height, which stay in place from frame to frame. The size of the largest.
            size_t append_parts(std::string &out, uint32_t parts, uint32_t step) const
            {
                const uint32_t height = m_encoder.box().height();
                const uint32_t steps = (height + step - 1) / step;
                size_t largest = 0;
                for (uint32_t part = 0; part < parts; part++)
                {
                    const uint32_t top = steps * part / parts * step;
                    const uint32_t bottom = std::min(height, steps * (part + 1) / parts * step);
                    largest = std::max(largest, append_rows(out, top, bottom));
                }
                return largest;
            }

            size_t append_strips(std::string &out) const
            {
                size_t largest = 0;
                for (size_t i = 0; i < m_strips.size(); i++)
                {
                    const uint32_t bottom = i + 1 < m_strips.size() ? m_strips[i + 1] : m_encoder.box().height();
                    largest = std::max(largest, append_rows(out, m_strips[i], bottom));
                }
                return largest;
            }

            // The image of the rows [top, bottom), and its size.
            size_t append_rows(std::string &out, uint32_t top, uint32_t bottom) const
            {
                const sixel::Box &box = m_encoder.box();
                detail::append_cursor_position(
                    out, m_place.row + 1 + ((box.top + top) / m_place.cell.height),
                    m_place.col + 1 + (box.left / m_place.cell.width)
                );
                const size_t start = out.size();
                m_encoder.append_image(out, top, bottom);
                return out.size() - start;
            }

            uint32_t m_max_w;
            uint32_t m_max_h;
            uint32_t m_max_bytes;
            uint32_t m_clear_every;
            uint32_t m_most_parts;
            sixel::Rungs m_rungs;
            sixel::Encoder m_encoder;
            int m_rung = std::numeric_limits<int>::max(); // the best until told otherwise
            bool m_resting = false;
            Place m_place;
            std::vector<uint32_t> m_strips; // where those of a resting picture start
            uint32_t m_since_clear = 0;
            uint32_t m_parts = 1;                          // of moving frames
            uint32_t m_most_colors = sixel::MAX_REGISTERS; // of moving frames, fewer after one that did not fit
            EncodeStats m_stats;
        };
    } // namespace

    std::unique_ptr<Presenter> make_sixel_presenter(const terminal::Capabilities &caps, platform::ThreadPool *pool)
    {
        return std::make_unique<SixelPresenter>(caps, pool);
    }
} // namespace output
