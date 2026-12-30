#include "src/output/blocks/blocks.h"

#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_encoder.h"
#include "src/output/blocks/cell_fit.h"
#include "src/output/escape.h"
#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace output
{
    namespace
    {
        using blocks::Quality;

        // A quality and what it costs, roughest first.
        template <size_t N> struct Table
        {
            std::array<Rung, N> rungs;
            std::array<Quality, N> qualities;
        };

        constexpr Quality cells(float byte, int32_t off, float new_pair = 0.0F)
        {
            return { .limits = { .byte = byte, .off = off }, .new_pair = new_pair };
        }
        constexpr Quality small_areas(float byte, int32_t off)
        {
            return { .limits = { .byte = byte, .off = off }, .area_columns = 8, .area_rows = 4 };
        }
        constexpr Quality large_areas(float byte, int32_t off)
        {
            return { .limits = { .byte = byte, .off = off }, .area_columns = 16, .area_rows = 8 };
        }

        // Bytes measured over orbits of eight models at 80x24 to 400x110 cells.
        constexpr Table<12> TRUECOLOR = {
            .rungs = { { { .cost = 0.003, .look = 0.01 },
                         { .cost = 0.008, .look = 0.015 },
                         { .cost = 0.018, .look = 0.02 },
                         { .cost = 0.033, .look = 0.025 },
                         { .cost = 0.05, .look = 0.06 },
                         { .cost = 0.09, .look = 0.14 },
                         { .cost = 0.16, .look = 0.26 },
                         { .cost = 0.29, .look = 0.36 },
                         { .cost = 0.48, .look = 0.5 },
                         { .cost = 0.67, .look = 0.7 },
                         { .cost = 0.85, .look = 0.85 },
                         { .cost = 1.0, .look = 1.0 } } },
            .qualities = { { large_areas(300000.0F, 255), large_areas(170000.0F, 255), large_areas(100000.0F, 255),
                             large_areas(50000.0F, 200), large_areas(30000.0F, 140), small_areas(10000.0F, 99),
                             small_areas(3000.0F, 60), small_areas(1000.0F, 40), cells(288.0F, 16), cells(96.0F, 8),
                             cells(28.8F, 5), cells(9.6F, 3) } },
        };

        constexpr Table<10> FIXED_COLORS = {
            .rungs = { { { .cost = 0.008, .look = 0.01 },
                         { .cost = 0.02, .look = 0.015 },
                         { .cost = 0.04, .look = 0.02 },
                         { .cost = 0.08, .look = 0.025 },
                         { .cost = 0.12, .look = 0.06 },
                         { .cost = 0.22, .look = 0.14 },
                         { .cost = 0.41, .look = 0.26 },
                         { .cost = 0.65, .look = 0.4 },
                         { .cost = 0.81, .look = 0.7 },
                         { .cost = 1.0, .look = 1.0 } } },
            .qualities = { { large_areas(300000.0F, 255), large_areas(170000.0F, 255), large_areas(100000.0F, 255),
                             large_areas(50000.0F, 200), large_areas(30000.0F, 140), small_areas(10000.0F, 99),
                             small_areas(3000.0F, 60), small_areas(1000.0F, 40), cells(800.0F, 12),
                             cells(400.0F, 3) } },
        };

        // What a character in colors the terminal has not drawn yet costs one with slow_new_cells, in
        // bytes: xterm.js takes 46 ms for a thousand of them.
        constexpr size_t NEW_PAIR_LOAD = 650;

        // Bytes hardly matter there, so all rungs differ in how freely they use new pairs. Merged areas
        // would bring more of them than a frame of the best rungs. The costs are loads.
        constexpr Table<12> SLOW_NEW_CELLS = {
            .rungs = { { { .cost = 0.0014, .look = 0.01 },
                         { .cost = 0.0033, .look = 0.03 },
                         { .cost = 0.006, .look = 0.07 },
                         { .cost = 0.0102, .look = 0.12 },
                         { .cost = 0.0155, .look = 0.2 },
                         { .cost = 0.0225, .look = 0.25 },
                         { .cost = 0.035, .look = 0.3 },
                         { .cost = 0.056, .look = 0.4 },
                         { .cost = 0.088, .look = 0.5 },
                         { .cost = 0.225, .look = 0.75 },
                         { .cost = 0.42, .look = 0.9 },
                         { .cost = 1.0, .look = 1.0 } } },
            .qualities = { { cells(100000.0F, 200, 1000000.0F), cells(45000.0F, 150, 1000000.0F),
                             cells(25000.0F, 120, 1000000.0F), cells(12000.0F, 99, 1000000.0F),
                             cells(5000.0F, 64, 1000000.0F), cells(2000.0F, 48, 500000.0F),
                             cells(800.0F, 32, 300000.0F), cells(400.0F, 20, 170000.0F), cells(288.0F, 16, 100000.0F),
                             cells(288.0F, 16, 30000.0F), cells(288.0F, 16, 10000.0F), cells(288.0F, 16) } },
        };

        struct Rungs
        {
            std::span<const Rung> costs;
            std::span<const Quality> qualities;
        };

        Rungs rungs_for(ColorMode color, bool slow_new_cells)
        {
            const auto of = [](const auto &table)
            { return Rungs{ .costs = table.rungs, .qualities = table.qualities }; };
            if (color != ColorMode::TrueColor)
            {
                return of(FIXED_COLORS);
            }
            return slow_new_cells ? of(SLOW_NEW_CELLS) : of(TRUECOLOR);
        }

        class BlocksPresenter final : public Presenter
        {
          public:
            BlocksPresenter(const BlocksOptions &options, platform::ThreadPool *pool)
                : m_slow(options.slow_new_cells && options.color == ColorMode::TrueColor),
                  m_encoder(
                      { .color = options.color,
                        .glyphs = options.glyphs,
                        .erases_in_color = options.erases_in_color,
                        .slow_new_pairs = m_slow },
                      pool
                  ),
                  m_rungs(rungs_for(options.color, m_slow))
            {
                set_rung(static_cast<int>(m_rungs.costs.size()) - 1, false);
            }

            [[nodiscard]] PixelSize render_size(terminal::CellRect area, terminal::CellMetrics cell) const override
            {
                const PixelSize per_cell = pixels_per_cell(cell);
                return { area.cols * per_cell.width, area.rows * per_cell.height };
            }

            [[nodiscard]] std::span<const Rung> rungs(PixelSize /*whole*/) const override { return m_rungs.costs; }

            void set_rung(int rung, bool resting) override
            {
                m_resting = resting;
                const bool best = static_cast<size_t>(rung) + 1 == m_rungs.costs.size();
                m_quality = resting && best ? Quality{} : m_rungs.qualities[static_cast<size_t>(rung)];
            }

            [[nodiscard]] size_t cut(std::string &picture, size_t from) const override
            {
                const auto parts = m_encoder.parts();
                const auto next = std::ranges::lower_bound(parts, from, {}, &blocks::CellEncoder::Part::end);
                return next == parts.end() ? picture.size() : next->end;
            }

            void append_part(std::string &out, std::string_view part, bool last) override
            {
                m_taken += part.size();
                const auto parts = m_encoder.parts();
                const auto beyond = std::ranges::upper_bound(parts, m_taken, {}, &blocks::CellEncoder::Part::end);
                m_encoder.arrived(last ? parts.size() : static_cast<size_t>(beyond - parts.begin()));
                out += part;
                if (!part.empty())
                {
                    out += RESET;
                }
            }

            // What came is known, so the next frame changes it like any other.
            void abandon(std::string & /*out*/) override {}

            void encode(
                const render::Image &image, terminal::CellRect area, terminal::CellMetrics /*cell*/, std::string &out
            ) override
            {
                const auto start = std::chrono::steady_clock::now();
                const size_t before = out.size();
                const bool coarse = image.width < area.cols * blocks::COLUMNS;
                const uint32_t shrink = coarse ? 2 : 1;
                area.cols = std::min(area.cols, image.width * shrink / blocks::COLUMNS);
                area.rows = std::min(area.rows, image.height * shrink / blocks::ROWS);
                const blocks::Samples samples{ .rgba = image.pixels, .stride = image.stride, .coarse = coarse };
                if (m_resting)
                {
                    m_taken = 0;
                    m_encoder.encode_parts(samples, area, m_quality, out);
                }
                else
                {
                    m_encoder.encode(samples, area, m_quality, out);
                }
                const size_t bytes = out.size() - before;
                m_stats = { .encode_ms = detail::elapsed_ms(start),
                            .bytes = bytes,
                            .extra_load = m_encoder.new_pairs() * NEW_PAIR_LOAD };
            }

            void forget(bool /*cut*/) override { m_encoder.forget(); }

            bool set_pixel_limit(PixelSize /*limit*/) override { return false; }

            // A screen clear erases the cells.
            void withdraw(std::string & /*out*/) override {}
            [[nodiscard]] std::string_view emergency_removal() const override { return {}; }

            [[nodiscard]] Traits traits() const override
            {
                return { .first_rung = FIRST_RUNG, .moving_is_exact = false, .averages_up_to = 2, .point_scale = 2.0F };
            }

            [[nodiscard]] PixelSize pixels_per_cell(terminal::CellMetrics /*cell*/) const override
            {
                return { blocks::COLUMNS / 2, blocks::ROWS / 2 };
            }

            [[nodiscard]] const EncodeStats &stats() const override { return m_stats; }

          private:
            static constexpr std::string_view RESET = "\033[0m";
            static constexpr int FIRST_RUNG = 5;

            bool m_slow;
            blocks::CellEncoder m_encoder;
            Rungs m_rungs;
            Quality m_quality;
            bool m_resting = false;
            size_t m_taken = 0; // bytes of the resting picture that went out
            EncodeStats m_stats;
        };
    } // namespace

    std::unique_ptr<Presenter> make_blocks_presenter(const BlocksOptions &options, platform::ThreadPool *pool)
    {
        return std::make_unique<BlocksPresenter>(options, pool);
    }
} // namespace output
