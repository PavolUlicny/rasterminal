#include "src/output/kitty/kitty_png_presenter.h"

#include "src/output/escape.h"
#include "src/output/kitty/few_colors.h"
#include "src/output/kitty/kitty.h"
#include "src/output/kitty/png_encoder.h"
#include "src/output/kitty/sizes.h"
#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace output
{
    namespace
    {
        // Each side against the full picture's.
        constexpr double SCALES[] = {
            0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.125, 0.14, 0.16, 0.18, 0.2,
            0.22, 0.25, 0.28, 0.32, 0.35, 0.4,  0.45, 0.5, 0.56, 0.63,  0.71, 0.79, 0.89, 1.0
        };
        constexpr int FIRST_RUNG = 5;
        // A smaller picture compresses a little worse: its bytes went with this power of its side over
        // the glTF sample models.
        constexpr double BYTES_POWER = 1.8;
        // Bytes against a picture with close colors. Over 18 rendered frames few colors took 0.34 to
        // 0.66, less the more bytes the picture had.
        constexpr double FEW_COLORS = 0.4;
        constexpr double EXACT_COLORS = 1.2;
        constexpr double FEW_COLORS_LOOK = 0.97;

        using Rungs = std::array<Rung, std::size(SCALES)>;

        // For images with alpha, which a palette has no room for.
        Rungs full_color_rungs()
        {
            Rungs rungs;
            std::ranges::transform(
                SCALES, rungs.begin(), [](double scale)
                { return Rung{ .cost = std::pow(scale, BYTES_POWER), .look = scale, .pixels = scale * scale }; }
            );
            return rungs;
        }

        // For the same bytes a picture in few colors is about 1.5 times as large along each side, which
        // shows more than the colors do. So all are that but the best one.
        using FewColorRungs = std::array<Rung, std::size(SCALES) + 1>;
        FewColorRungs few_color_rungs()
        {
            FewColorRungs rungs;
            std::ranges::transform(
                full_color_rungs(), rungs.begin(),
                [](const Rung &rung)
                {
                    return Rung{ .cost = rung.cost * FEW_COLORS,
                                 .look = rung.look * FEW_COLORS_LOOK,
                                 .pixels = rung.pixels,
                                 .all_colors = rung.cost };
                }
            );
            return rungs; // the last one keeps Rung's own values
        }

        class KittyPngPresenter final : public Presenter
        {
          public:
            explicit KittyPngPresenter(platform::ThreadPool *pool) : m_pool(pool), m_png(pool) {}

            [[nodiscard]] PixelSize render_size(terminal::CellRect area, terminal::CellMetrics cell) const override
            {
                return kitty_sizes::full(area, cell);
            }

            [[nodiscard]] std::span<const Rung> rungs(PixelSize /*whole*/) const override
            {
                return m_alpha ? std::span<const Rung>(m_full_colors) : m_few_colors_too;
            }

            [[nodiscard]] PixelSize
            motion_size(int rung, terminal::CellRect area, terminal::CellMetrics cell) const override
            {
                return kitty_sizes::scaled(render_size(area, cell), scale(rung));
            }

            void set_rung(int rung, bool resting) override
            {
                m_resting = resting;
                const auto size = static_cast<size_t>(rung);
                const bool best = size + 1 >= rungs({}).size();
                m_colors = best ? (resting ? Colors::Exact : Colors::Close) : (m_alpha ? Colors::Close : Colors::Few);
            }
            void set_colors(Colors colors) override { m_colors = colors; }
            void release_memory() override { m_few_colors.reset(); }

            [[nodiscard]] size_t cut(std::string &picture, size_t from) const override
            {
                return kitty::cut_transmit(picture, from);
            }

            // The picture lands where the cursor is when its last chunk arrives, and the bar's text can
            // have moved it since the part before.
            void append_part(std::string &out, std::string_view part, bool last) override
            {
                detail::append_cursor_position(out, m_corner.row + 1u, m_corner.col + 1u);
                out += part;
                if (last && m_open)
                {
                    m_shown = {};
                    shown(*m_open) = true;
                    m_open.reset();
                }
            }

            void abandon(std::string &out) override
            {
                if (m_open)
                {
                    // Ghostty keeps an unfinished upload across its deletion.
                    out += kitty::FINISH_TRANSMISSION;
                    kitty::append_delete(out, *m_open);
                    m_open.reset();
                }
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

            void withdraw(std::string &out) override
            {
                if (m_cut)
                {
                    out += kitty::FINISH_TRANSMISSION;
                }
                else
                {
                    abandon(out);
                }
                for (const int id : { kitty::IMAGE_ID, kitty::RESTING_IDS[0], kitty::RESTING_IDS[1] })
                {
                    // A cut write can have shown or taken away any of them.
                    if (m_cut || shown(id))
                    {
                        kitty::append_delete(out, id);
                    }
                }
                m_open.reset();
                m_shown = {};
                m_cut = false;
                m_forgotten = false;
            }

            [[nodiscard]] std::string_view emergency_removal() const override { return kitty::CUT_AND_DELETE_IMAGES; }

            // Blue-noise dithering about doubled the bytes of a frame on glTF sample models and grew a
            // plain gradient about 80 to 90 times.
            [[nodiscard]] Traits traits() const override
            {
                return { .keeps_alpha = true,
                         .needs_cell_size = true,
                         .first_rung = FIRST_RUNG,
                         .rest_growth = 3.5,
                         .rest_unsure = m_alpha ? 2.4 : 1.2,
                         // A palette has no alpha.
                         .few_colors = m_alpha ? 0.0 : FEW_COLORS,
                         .exact_cost = EXACT_COLORS,
                         .close_colors = true,
                         .moving_is_exact = false,
                         .keeps_memory = m_few_colors.has_value() };
            }

            [[nodiscard]] PixelSize pixels_per_cell(terminal::CellMetrics cell) const override
            {
                return { cell.width, cell.height };
            }

            [[nodiscard]] const EncodeStats &stats() const override { return m_stats; }

          private:
            [[nodiscard]] bool &shown(int id) { return m_shown.at(static_cast<size_t>(id - kitty::IMAGE_ID)); }

            [[nodiscard]] static double scale(int rung)
            {
                return SCALES[std::min(static_cast<size_t>(rung), std::size(SCALES) - 1)];
            }
            [[nodiscard]] std::span<const uint8_t> file_of(const render::Image &image);

            platform::ThreadPool *m_pool;
            Rungs m_full_colors = full_color_rungs();
            FewColorRungs m_few_colors_too = few_color_rungs();
            bool m_resting = false;
            Colors m_colors = Colors::Close;
            bool m_alpha = false; // of the last image
            // The images that may be on screen.
            std::array<bool, 1 + std::size(kitty::RESTING_IDS)> m_shown{};
            std::optional<int> m_open; // a resting picture whose last part has not gone out
            terminal::CellRect m_corner;
            bool m_forgotten = false;
            bool m_cut = false;
            kitty::PngEncoder m_png;
            std::optional<kitty::FewColors> m_few_colors; // made when first needed
            EncodeStats m_stats;
        };

        std::span<const uint8_t> KittyPngPresenter::file_of(const render::Image &image)
        {
            if (m_colors == Colors::Few && !image.has_alpha)
            {
                if (!m_few_colors)
                {
                    m_few_colors.emplace(m_pool);
                }
                return m_png.encode(m_resting ? m_few_colors->still(image) : m_few_colors->moving(image));
            }
            return m_png.encode(image, m_colors == Colors::Exact ? kitty::PngPixels::Exact : kitty::PngPixels::Rounded);
        }

        void KittyPngPresenter::encode(
            const render::Image &image, terminal::CellRect area, terminal::CellMetrics /*cell*/, std::string &out
        )
        {
            const auto start = std::chrono::steady_clock::now();
            const size_t before = out.size();
            if (m_forgotten || area.cols == 0 || area.rows == 0 || image.width == 0 || image.height == 0)
            {
                withdraw(out);
            }
            if (area.cols != 0 && area.rows != 0 && image.width != 0 && image.height != 0)
            {
                int id = kitty::IMAGE_ID;
                if (m_resting)
                {
                    id = kitty::RESTING_IDS[shown(kitty::RESTING_IDS[0]) ? 1 : 0];
                    m_open = id;
                    m_corner = area;
                }
                else
                {
                    detail::append_cursor_position(out, area.row + 1u, area.col + 1u);
                }
                kitty::append_transmit_png(
                    out, file_of(image), id, static_cast<int>(image.width), static_cast<int>(image.height),
                    static_cast<int>(area.cols), static_cast<int>(area.rows)
                );
                // What this one replaces has to go in the same write: WezTerm draws the newer of two
                // images below, and the resting ones lie above the moving one.
                for (const int other : { kitty::IMAGE_ID, kitty::RESTING_IDS[0], kitty::RESTING_IDS[1] })
                {
                    if (other != id && shown(other))
                    {
                        kitty::append_delete(out, other);
                    }
                }
                if (!m_resting)
                {
                    m_shown = {};
                    shown(id) = true;
                }
            }
            m_alpha = image.has_alpha;
            m_stats = { detail::elapsed_ms(start), out.size() - before };
        }
    } // namespace

    std::unique_ptr<Presenter> make_kitty_png_presenter(platform::ThreadPool *pool)
    {
        return std::make_unique<KittyPngPresenter>(pool);
    }
} // namespace output
