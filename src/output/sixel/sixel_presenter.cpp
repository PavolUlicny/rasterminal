#include "src/output/sixel/sixel_presenter.h"

#include "src/output/buffer.h"
#include "src/output/escape.h"
#include "src/output/parallel.h"
#include "src/output/presenter.h"
#include "src/output/sixel/sixel.h"
#include "src/output/sixel/sixel_palette.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/session.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace output
{
    namespace
    {
        // Below this, splitting rows across the pool costs more than the mapping it saves.
        constexpr size_t MIN_PARALLEL_PIXELS = size_t{ 1 } << 18u;
        // Band ranges per pool slot, so a slow range does not leave the other slots idle.
        constexpr size_t RANGES_PER_SLOT = 2;

        // Inputs are capped here so the products below stay far inside 64 bits.
        constexpr uint32_t MAX_FIT_INPUT = 0x7FFF;
        // The longest side of an image; a larger one shrinks to it, keeping its aspect ratio.
        constexpr uint64_t MAX_SIDE = 8192;
        constexpr uint64_t BAND_ROWS = 6;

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
            h -= h % BAND_ROWS;
            return { static_cast<uint32_t>(w), static_cast<uint32_t>(h) };
        }

        // How many cells `px` pixels cover, ceiling division.
        uint32_t cells_spanned(uint32_t px, uint32_t cell_px) noexcept
        {
            return (px / cell_px) + static_cast<uint32_t>(px % cell_px != 0);
        }

        // xterm keeps 16 images and frees the oldest; the ones left from a smaller piece count need
        // room beside the new ones.
        constexpr uint32_t MAX_PIECES = 12;

        // A frame above the byte limit in all its pieces halves its colors down to this.
        constexpr int MIN_COLORS = 8;

        class SixelPresenter final : public Presenter
        {
          public:
            SixelPresenter(const terminal::Capabilities &caps, platform::ThreadPool *pool, sixel::ColorRange colors)
                : m_pool(pool), m_max_w(caps.sixel_max_width), m_max_h(caps.sixel_max_height),
                  m_max_bytes(caps.quirks.sixel_max_bytes), m_clear_every(caps.quirks.sixel_clear_every),
                  m_full_range(sixel::cap_to_registers(
                      colors, static_cast<int>(std::min<uint32_t>(caps.sixel_registers, sixel::MAX_REGISTERS))
                  ))
            {
                set_range(m_full_range);
            }

            [[nodiscard]] PixelSize render_size(terminal::CellRect area, terminal::CellMetrics cell) const override
            {
                if (cell.width == 0 || cell.height == 0)
                {
                    return {};
                }
                return fit(area, cell, m_max_w, m_max_h);
            }

            void encode(
                const render::Image &image, terminal::CellRect area, terminal::CellMetrics cell, std::string &out
            ) override
            {
                const auto start = std::chrono::steady_clock::now();
                const size_t before = out.size();
                if (image.width != 0 && image.height != 0 && area.cols != 0 && area.rows != 0)
                {
                    append_clear(out);
                    const uint32_t row = area.row + offset(image.height, area.rows, cell.height);
                    const uint32_t col = area.col + offset(image.width, area.cols, cell.width);
                    const size_t start_of_image = out.size();
                    while (true)
                    {
                        m_palette->update(image);
                        map(image);
                        if (append_pieces(image, row, col, cell.height, out) || m_range.max <= MIN_COLORS)
                        {
                            break;
                        }
                        // A piece above the limit would stay blank, so fewer colors are better.
                        set_range({ std::max(1, m_range.min / 2), m_range.max / 2 });
                        out.resize(start_of_image);
                    }
                }
                m_stats.encode_ms = detail::elapsed_ms(start);
                m_stats.bytes = out.size() - before;
            }

            // Every encode already sends whole images.
            void forget(bool /*cut*/) override
            {
                m_pieces = 1;
                m_since_clear = 0;
                if (m_range.max != m_full_range.max)
                {
                    set_range(m_full_range);
                }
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
                return { .needs_cell_size = true, .pixel_limit = true, .reserved_rows = 1 };
            }

            [[nodiscard]] PixelSize pixels_per_cell(terminal::CellMetrics cell) const override
            {
                return { cell.width, cell.height };
            }

            [[nodiscard]] const EncodeStats &stats() const override { return m_stats; }

          private:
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

            // Rows are independent: the run bias never crosses a row boundary.
            void map(const render::Image &image)
            {
                const size_t pixels = size_t{ image.width } * image.height;
                unsigned char *idx = m_idx.reserve(pixels);
                const sixel::FittedPalette &palette = *m_palette;
                const auto rows = [&image, &palette, idx](size_t y0, size_t y1, size_t /*slot*/)
                { palette.map_rows(image, static_cast<uint32_t>(y0), static_cast<uint32_t>(y1), idx); };
                if (m_pool == nullptr || pixels < MIN_PARALLEL_PIXELS)
                {
                    rows(0, image.height, 0);
                    return;
                }
                const size_t slots = detail::slot_count(m_pool);
                detail::for_ranges(m_pool, image.height, std::max<size_t>(1, image.height / slots), rows);
            }

            void set_range(sixel::ColorRange range)
            {
                m_range = range;
                m_palette = std::make_unique<sixel::FittedPalette>(range);
            }

            void append_clear(std::string &out)
            {
                if (m_clear_every == 0)
                {
                    return;
                }
                if (m_since_clear == m_clear_every)
                {
                    out += terminal::CLEAR_SCREEN;
                    m_since_clear = 0;
                }
                m_since_clear++;
            }

            // The frame as one image, or as several below each other where the terminal limits the
            // bytes of one. `row` and `col` count from 0. False when a piece is above the limit.
            bool append_pieces(
                const render::Image &image, uint32_t row, uint32_t col, uint32_t cell_height, std::string &out
            )
            {
                const auto w = static_cast<int>(image.width);
                // A piece starts on a cell row, where the cursor can go, and holds whole bands.
                const uint32_t step = std::lcm(static_cast<uint32_t>(BAND_ROWS), std::max(cell_height, 1u));
                const uint32_t steps = (image.height + step - 1) / step;
                const uint32_t most = m_max_bytes == 0 || cell_height == 0 ? 1 : std::min(steps, MAX_PIECES);
                m_pieces = std::min(m_pieces, most);
                const size_t before = out.size();
                while (true)
                {
                    size_t largest = 0;
                    for (uint32_t piece = 0; piece < m_pieces; piece++)
                    {
                        const auto cut = [&](uint32_t n)
                        { return std::min(steps * n / m_pieces * step, image.height); };
                        const uint32_t y0 = cut(piece);
                        const uint32_t y1 = cut(piece + 1);
                        detail::append_cursor_position(
                            out, row + 1 + (cell_height == 0 ? 0 : y0 / cell_height), col + 1
                        );
                        const size_t start = out.size();
                        append_image(m_idx.data() + (size_t{ y0 } * image.width), w, static_cast<int>(y1 - y0), out);
                        largest = std::max(largest, out.size() - start);
                    }
                    if (m_max_bytes == 0 || largest <= m_max_bytes)
                    {
                        return true;
                    }
                    if (m_pieces == most)
                    {
                        return false;
                    }
                    // The count only grows, since xterm replaces an image only by one of the same
                    // place and size. The tenth on top is for frames that grow a little.
                    const size_t want = ((out.size() - before) * 11 / 10 / m_max_bytes) + 1;
                    m_pieces = static_cast<uint32_t>(std::clamp<size_t>(want, m_pieces + 1, most));
                    out.resize(before);
                }
            }

            // Bands are independent, so band ranges encoded apart and joined in order are the
            // serial image byte for byte.
            void append_image(const unsigned char *idx, int w, int h, std::string &out)
            {
                const std::string &registers = m_palette->register_block();
                const auto bands = static_cast<size_t>(sixel::band_count(h));
                const size_t slots = detail::slot_count(m_pool);
                const size_t ranges = slots * RANGES_PER_SLOT;
                if (m_pool == nullptr || bands < slots)
                {
                    sixel::append_frame(out, idx, w, h, registers, m_scratch);
                    return;
                }
                // A pool has at least one slot.
                // NOLINTNEXTLINE(clang-analyzer-core.DivideZero, clang-analyzer-core.UndefinedBinaryOperatorResult)
                const size_t grain = (bands + ranges - 1) / ranges;
                m_parts.resize((bands + grain - 1) / grain);
                m_slot_scratch.resize(slots);
                detail::for_ranges(
                    m_pool, bands, grain,
                    [this, idx, w, h, grain](size_t b0, size_t b1, size_t slot)
                    {
                        std::string &part = m_parts[b0 / grain];
                        part.clear();
                        sixel::append_bands(
                            part, idx, w, h, static_cast<int>(b0), static_cast<int>(b1), m_slot_scratch[slot]
                        );
                    }
                );
                sixel::append_header(out, w, h, registers);
                for (const std::string &part : m_parts)
                {
                    out += part;
                }
                sixel::append_footer(out);
            }

            platform::ThreadPool *m_pool;
            uint32_t m_max_w;
            uint32_t m_max_h;
            uint32_t m_max_bytes;
            uint32_t m_clear_every;
            uint32_t m_since_clear = 0;
            uint32_t m_pieces = 1;
            sixel::ColorRange m_full_range;
            sixel::ColorRange m_range; // smaller than m_full_range after a frame that did not fit
            std::unique_ptr<sixel::FittedPalette> m_palette;
            detail::ByteBuffer m_idx;
            sixel::Scratch m_scratch;
            std::vector<std::string> m_parts;
            std::vector<sixel::Scratch> m_slot_scratch;
            EncodeStats m_stats;
        };
    } // namespace

    std::unique_ptr<Presenter>
    make_sixel_presenter(const terminal::Capabilities &caps, platform::ThreadPool *pool, sixel::ColorRange colors)
    {
        return std::make_unique<SixelPresenter>(caps, pool, colors);
    }
} // namespace output
