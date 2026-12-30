#include "src/output/blocks/blocks.h"

#include "src/output/escape.h"
#include "src/output/presenter.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace output
{
    namespace
    {
        // UTF-8 for U+2584 LOWER HALF BLOCK: the bottom pixel is the foreground, the top one the
        // background. The fonts of the Chinese and Japanese Windows consoles have no upper half.
        constexpr char LOWER_HALF[] = "\xe2\x96\x84";

        struct ByteLut
        {
            char s[256][3];
            uint8_t len[256];
        };

        constexpr ByteLut make_byte_lut() noexcept
        {
            ByteLut t{};
            for (int i = 0; i < 256; ++i)
            {
                if (i < 10)
                {
                    t.s[i][0] = static_cast<char>('0' + i);
                    t.len[i] = 1;
                }
                else if (i < 100)
                {
                    t.s[i][0] = static_cast<char>('0' + (i / 10));
                    t.s[i][1] = static_cast<char>('0' + (i % 10));
                    t.len[i] = 2;
                }
                else
                {
                    t.s[i][0] = static_cast<char>('0' + (i / 100));
                    t.s[i][1] = static_cast<char>('0' + ((i / 10) % 10));
                    t.s[i][2] = static_cast<char>('0' + (i % 10));
                    t.len[i] = 3;
                }
            }
            return t;
        }

        constexpr ByteLut byte_lut = make_byte_lut();

        // Always stores 3 bytes; the caller advances by the returned length, and the next write
        // overwrites the slop.
        size_t write_byte(char *buf, uint8_t v) noexcept
        {
            buf[0] = byte_lut.s[v][0];
            buf[1] = byte_lut.s[v][1];
            buf[2] = byte_lut.s[v][2];
            return byte_lut.len[v];
        }

        // 0x00BBGGRR, the quant256_idx_packed layout.
        uint32_t pack(const uint8_t *px) noexcept
        {
            return static_cast<uint32_t>(px[0]) | (static_cast<uint32_t>(px[1]) << 8u) |
                   (static_cast<uint32_t>(px[2]) << 16u);
        }

        bool same_area(terminal::CellRect a, terminal::CellRect b) noexcept
        {
            return a.col == b.col && a.row == b.row && a.cols == b.cols && a.rows == b.rows;
        }

        class BlocksPresenter final : public Presenter
        {
          public:
            explicit BlocksPresenter(ColorMode mode) : m_mode(mode) {}

            [[nodiscard]] PixelSize render_size(terminal::CellRect area, terminal::CellMetrics /*cell*/) const override
            {
                return { area.cols, area.rows * 2 };
            }

            void encode(
                const render::Image &image, terminal::CellRect area, terminal::CellMetrics /*cell*/, std::string &out
            ) override
            {
                const auto start = std::chrono::steady_clock::now();
                const size_t before = out.size();
                const uint32_t cols = std::min(area.cols, image.width);
                const uint32_t rows = std::min(area.rows, image.height / 2);
                const bool full = !m_valid || !same_area(area, m_area) || cols != m_cols || rows != m_rows;
                if (full)
                {
                    m_prev.assign(static_cast<size_t>(cols) * rows * 2u, 0u);
                    m_area = area;
                    m_cols = cols;
                    m_rows = rows;
                }
                if (m_mode == ColorMode::TrueColor)
                {
                    encode_cells<true>(image, full, out);
                }
                else
                {
                    encode_cells<false>(image, full, out);
                }
                m_valid = true;
                m_stats = { detail::elapsed_ms(start), out.size() - before };
            }

            void forget(bool /*cut*/) override { m_valid = false; }

            bool set_pixel_limit(PixelSize /*limit*/) override { return false; }

            // A screen clear erases the cells.
            void withdraw(std::string & /*out*/) override {}
            [[nodiscard]] std::string_view emergency_removal() const override { return {}; }

            [[nodiscard]] Traits traits() const override { return {}; }

            [[nodiscard]] PixelSize pixels_per_cell(terminal::CellMetrics /*cell*/) const override { return { 1, 2 }; }

            [[nodiscard]] const EncodeStats &stats() const override { return m_stats; }

          private:
            // The color mode is a template argument so the per-cell path has no branch on it.
            template <bool TC> void encode_cells(const render::Image &image, bool full, std::string &out);

            ColorMode m_mode;
            // What each pixel of the grid showed after the last encode, two rows per cell row:
            // packed RGB in truecolor, the palette index in 256 colors, so two colors that share
            // an index read as unchanged.
            std::vector<uint32_t> m_prev;
            terminal::CellRect m_area;
            uint32_t m_cols = 0;
            uint32_t m_rows = 0;
            bool m_valid = false;
            EncodeStats m_stats;
        };

        template <bool TC> void BlocksPresenter::encode_cells(const render::Image &image, bool full, std::string &out)
        {
            // Everything past this point is the cells' own output; the closing SGR reset keys on it.
            const size_t cells_base = out.size();

            char tmp[48]; // 36 bytes worst case for a combined foreground and background SGR
            size_t n = 0;

            // Hoisted out of the loop with its static-init guard.
            const uint8_t *qlut = nullptr;
            if constexpr (!TC)
            {
                qlut = quant256_lut().data();
            }

            // The previous encode ended with SGR 0, so the terminal's colors start unknown.
            uint32_t prev_fg = 0;
            uint32_t prev_bg = 0;
            bool fg_known = false;
            bool bg_known = false;

            // CUF; the bare form is one byte shorter for a single column.
            const auto append_cursor_advance = [&out, &tmp](uint32_t cells)
            {
                if (cells == 1)
                {
                    out.append("\033[C", 3);
                    return;
                }
                tmp[0] = '\033';
                tmp[1] = '[';
                size_t len = 2;
                len += detail::write_uint(tmp + len, cells);
                tmp[len++] = 'C';
                out.append(tmp, len);
            };

            // An SGR color body, so a changed foreground and background share one escape.
            const auto write_color = [&tmp, &n](char lead, uint32_t raw)
            {
                tmp[n++] = lead;
                tmp[n++] = '8';
                tmp[n++] = ';';
                if constexpr (TC)
                {
                    tmp[n++] = '2';
                    tmp[n++] = ';';
                    n += write_byte(tmp + n, static_cast<uint8_t>(raw));
                    tmp[n++] = ';';
                    n += write_byte(tmp + n, static_cast<uint8_t>(raw >> 8u));
                    tmp[n++] = ';';
                    n += write_byte(tmp + n, static_cast<uint8_t>(raw >> 16u));
                }
                else
                {
                    tmp[n++] = '5';
                    tmp[n++] = ';';
                    n += write_byte(tmp + n, static_cast<uint8_t>(raw));
                }
            };

            // Equal halves print a space on the background instead of a half block with matching
            // colors; otherwise one combined SGR sets the colors that changed.
            const auto emit_cell = [&](uint32_t top, uint32_t bot)
            {
                if (top == bot)
                {
                    if (!bg_known || bot != prev_bg)
                    {
                        tmp[0] = '\033';
                        tmp[1] = '[';
                        n = 2;
                        write_color('4', bot);
                        tmp[n++] = 'm';
                        out.append(tmp, n);
                        prev_bg = bot;
                        bg_known = true;
                    }
                    out += ' ';
                    return;
                }
                const bool fg_change = !fg_known || bot != prev_fg;
                const bool bg_change = !bg_known || top != prev_bg;
                if (fg_change || bg_change)
                {
                    tmp[0] = '\033';
                    tmp[1] = '[';
                    n = 2;
                    if (fg_change)
                    {
                        write_color('3', bot);
                        prev_fg = bot;
                        fg_known = true;
                        if (bg_change)
                        {
                            tmp[n++] = ';';
                        }
                    }
                    if (bg_change)
                    {
                        write_color('4', top);
                        prev_bg = top;
                        bg_known = true;
                    }
                    tmp[n++] = 'm';
                    out.append(tmp, n);
                }
                out.append(LOWER_HALF, 3);
            };

            const auto load = [qlut](const uint8_t *row, uint32_t x) -> uint32_t
            {
                const uint32_t rgb = pack(row + (static_cast<size_t>(x) * 4u));
                if constexpr (TC)
                {
                    (void)qlut;
                    return rgb;
                }
                else
                {
                    return qlut[quant256_idx_packed(rgb)];
                }
            };

            for (uint32_t row = 0; row < m_rows; row++)
            {
                const uint8_t *top_px = image.row(row * 2u);
                const uint8_t *bot_px = image.row((row * 2u) + 1u);
                uint32_t *prev_top = m_prev.data() + (static_cast<size_t>(row) * 2u * m_cols);
                uint32_t *prev_bot = prev_top + m_cols;
                const uint32_t screen_row = m_area.row + row + 1u;

                if (full)
                {
                    detail::append_cursor_position(out, screen_row, m_area.col + 1u);
                    for (uint32_t col = 0; col < m_cols; col++)
                    {
                        const uint32_t top = load(top_px, col);
                        const uint32_t bot = load(bot_px, col);
                        emit_cell(top, bot);
                        prev_top[col] = top;
                        prev_bot[col] = bot;
                    }
                    continue;
                }

                bool row_started = false;
                uint32_t col = 0;
                while (col < m_cols)
                {
                    const uint32_t top = load(top_px, col);
                    const uint32_t bot = load(bot_px, col);
                    if (top != prev_top[col] || bot != prev_bot[col])
                    {
                        if (!row_started)
                        {
                            detail::append_cursor_position(out, screen_row, m_area.col + col + 1u);
                            row_started = true;
                        }
                        emit_cell(top, bot);
                        prev_top[col] = top;
                        prev_bot[col] = bot;
                        col++;
                    }
                    else if (!row_started)
                    {
                        col++;
                    }
                    else
                    {
                        // Column `col` is already known unchanged.
                        uint32_t skip = 1;
                        while (col + skip < m_cols && load(top_px, col + skip) == prev_top[col + skip] &&
                               load(bot_px, col + skip) == prev_bot[col + skip])
                        {
                            skip++;
                        }
                        col += skip;
                        // A clean row tail needs no advance: the next output positions absolutely.
                        if (col < m_cols)
                        {
                            append_cursor_advance(skip);
                        }
                    }
                }
            }

            // A fully clean encode stays empty.
            if (out.size() > cells_base)
            {
                out += "\033[0m";
            }
        }
    } // namespace

    std::unique_ptr<Presenter> make_blocks_presenter(ColorMode mode, platform::ThreadPool * /*pool*/)
    {
        return std::make_unique<BlocksPresenter>(mode);
    }
} // namespace output
