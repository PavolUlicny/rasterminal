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
#include "src/terminal/geometry.h"
#include "src/terminal/graphics.h"
#include "src/terminal/session.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace output
{
    namespace
    {
        // Below this, splitting rows across the pool costs more than the mapping it saves.
        constexpr size_t MIN_PARALLEL_PIXELS = size_t{ 1 } << 18u;
        // Band ranges per pool slot, so a slow range does not leave the other slots idle.
        constexpr size_t RANGES_PER_SLOT = 2;

        // Keeps cols * cell inside pixel_fb_size's int arithmetic.
        constexpr uint32_t MAX_GEOMETRY_INPUT = 0x7FFF;

        int geometry_input(uint32_t v) noexcept
        {
            return static_cast<int>(std::min(v, MAX_GEOMETRY_INPUT));
        }

        terminal_geometry::FbSize
        fit(terminal::CellRect area, terminal::CellMetrics cell, uint32_t max_w, uint32_t max_h)
        {
            // Reported metrics are trusted, so the size is centered as well as capped.
            const terminal_geometry::SixelBounds bounds{ 0, 0, geometry_input(max_w), geometry_input(max_h), true };
            return terminal_geometry::pixel_fb_size(
                GraphicsBackend::Sixel, geometry_input(area.cols), geometry_input(area.rows),
                geometry_input(cell.width), geometry_input(cell.height), bounds
            );
        }

        // How many cells `px` pixels cover, ceiling division.
        uint32_t cells_spanned(uint32_t px, uint32_t cell_px) noexcept
        {
            return (px / cell_px) + static_cast<uint32_t>(px % cell_px != 0);
        }

        class SixelPresenter final : public Presenter
        {
          public:
            SixelPresenter(const terminal::Capabilities &caps, platform::ThreadPool *pool, sixel::ColorRange colors)
                : m_pool(pool), m_max_w(caps.sixel_max_width), m_max_h(caps.sixel_max_height), m_cell(caps.cell),
                  m_palette(sixel::cap_to_registers(
                      colors, static_cast<int>(std::min<uint32_t>(caps.sixel_registers, sixel::MAX_REGISTERS))
                  ))
            {
            }

            [[nodiscard]] PixelSize render_size(terminal::CellRect area, terminal::CellMetrics cell) const override
            {
                if (cell.width == 0 || cell.height == 0)
                {
                    return {};
                }
                m_cell = cell;
                const terminal_geometry::FbSize size = fit(area, cell, m_max_w, m_max_h);
                return { static_cast<uint32_t>(size.w), static_cast<uint32_t>(size.h) };
            }

            void encode(const render::Image &image, terminal::CellRect area, std::string &out) override
            {
                const auto start = std::chrono::steady_clock::now();
                const size_t before = out.size();
                if (image.width != 0 && image.height != 0 && area.cols != 0 && area.rows != 0)
                {
                    detail::append_cursor_position(
                        out, area.row + 1 + offset(image.height, area.rows, m_cell.height),
                        area.col + 1 + offset(image.width, area.cols, m_cell.width)
                    );
                    m_palette.update(image, 0, std::nullopt);
                    map(image);
                    encode_frame(image, out);
                }
                m_stats.encode_ms = detail::elapsed_ms(start);
                m_stats.bytes = out.size() - before;
            }

            // Every encode already sends a whole image.
            void forget() override {}

            [[nodiscard]] const EncodeStats &stats() const override { return m_stats; }

          private:
            // Cells before the image along one axis, centering it like pixel_fb_size does. The
            // image goes at the area's origin when the cell size is unknown or it does not fit.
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
                const sixel::FittedPalette &palette = m_palette;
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

            // Bands are independent, so band ranges encoded apart and joined in order are the
            // serial frame byte for byte.
            void encode_frame(const render::Image &image, std::string &out)
            {
                const unsigned char *idx = m_idx.data();
                const auto w = static_cast<int>(image.width);
                const auto h = static_cast<int>(image.height);
                const std::string &registers = m_palette.register_block();
                const auto bands = static_cast<size_t>(sixel::band_count(h));
                const size_t slots = detail::slot_count(m_pool);
                const size_t ranges = slots * RANGES_PER_SLOT;
                if (m_pool == nullptr || bands < ranges)
                {
                    sixel::append_frame(out, idx, w, h, registers, m_scratch);
                    return;
                }
                // NOLINTNEXTLINE(clang-analyzer-core.DivideZero): a pool has at least one slot.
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
            // The metrics of the last render_size, which encode centers with.
            mutable terminal::CellMetrics m_cell;
            sixel::FittedPalette m_palette;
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
