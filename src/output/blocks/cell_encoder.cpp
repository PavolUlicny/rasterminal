#include "src/output/blocks/cell_encoder.h"

#include "src/output/blocks/area_search.h"
#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"
#include "src/output/blocks/cell_fit.h"
#include "src/output/blocks/cell_painter.h"
#include "src/output/blocks/cell_writer.h"
#include "src/output/parallel.h"
#include "src/platform/thread_pool.h"
#include "src/simd/levels.h"
#include "src/terminal/cells.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace blocks
{
    namespace
    {
        // Every band sets its colors and its cursor anew, so small ones cost bytes.
        constexpr uint32_t LEAST_BAND_CELLS = 1024;
        constexpr uint32_t MOST_BANDS = 16;

        // The cells worked on at a time. Their sums take 144 bytes each and stay in the fastest cache.
        constexpr uint32_t STRETCH = 64;

        // The bytes of a frame for cells that stand still, which then get their best picture: a share of
        // the last frame's, and at least so many. Else a coarse frame's errors would stay on what rests.
        constexpr size_t REFINING_SHARE = 8;
        constexpr size_t LEAST_REFINING = 64;

        // What setting a color takes, in bytes.
        constexpr float ONE_COLOR = 15.0F;

        // The writer needs a little more than its bytes behind the last cell.
        constexpr size_t SPARE = 8;

        CellTools make_tools(const CellEncoder::Options &options)
        {
            const Characters &set = characters(options.glyphs);
            return { .characters = &set,
                     .rules = shape_rules(set),
                     .kernels = simd::at(simd::level(), dispatched_kernels),
                     .codes = ColorCodes(options.color) };
        }

        // Follows for how long a cell's samples have been the same.
        void look(const CellSums &sums, Seen &seen)
        {
            constexpr uint32_t PRIME = 0x01000193; // of FNV-1a
            uint32_t hash = 0x811C9DC5;
            for (const auto value : { static_cast<uint32_t>(sums.square), static_cast<uint32_t>(sums.total[0]),
                                      static_cast<uint32_t>(sums.total[1]), static_cast<uint32_t>(sums.total[2]) })
            {
                hash = (hash ^ value) * PRIME;
            }
            hash >>= 8U;
            seen.age = (seen.hash == hash ? std::min(seen.age + 1U, Seen::LONGEST) : 0U) & 0xFFU;
            seen.hash = hash & 0xFFFFFFU;
        }

        // From this cell on, to the right.
        Samples samples_at(const Samples &image, uint32_t row, uint32_t column) noexcept
        {
            const size_t shrink = image.coarse ? 2 : 1;
            Samples samples = image;
            samples.rgba += (row * (ROWS / shrink) * image.stride) + (column * (COLUMNS / shrink) * 4);
            return samples;
        }
    } // namespace

    CellEncoder::CellEncoder(const Options &options, platform::ThreadPool *pool)
        : m_options(options), m_pool(pool), m_tools(make_tools(options))
    {
        const size_t slots = output::detail::slot_count(pool);
        m_scratch.reserve(slots);
        for (size_t i = 0; i < slots; i++)
        {
            m_scratch.emplace_back(m_tools, options.erases_in_color);
        }
    }

    void CellEncoder::forget()
    {
        std::ranges::fill(m_shown, Cell{});
    }

    void CellEncoder::prepare(terminal::CellRect area)
    {
        const bool same =
            area.col == m_area.col && area.row == m_area.row && area.cols == m_area.cols && area.rows == m_area.rows;
        if (!same)
        {
            m_area = area;
            const size_t cells = index(area.rows);
            m_shown.assign(cells, Cell{});
            m_seen.assign(cells, Seen{});
            m_last_bytes = 0;
            if (m_options.slow_new_pairs)
            {
                m_known.reset(cells);
            }
        }
        if (m_options.slow_new_pairs)
        {
            m_known.start_frame(m_shown);
        }
        m_parts.clear();
        m_arrived = 0;
    }

    void CellEncoder::encode(const Samples &image, terminal::CellRect area, const Quality &quality, std::string &out)
    {
        prepare(area);
        const size_t before = out.size();
        encode_into(m_shown, image, quality, false, out);
        if (out.size() != before)
        {
            out += "\033[0m";
        }
        m_last_bytes = out.size() - before;
    }

    void
    CellEncoder::encode_parts(const Samples &image, terminal::CellRect area, const Quality &quality, std::string &out)
    {
        prepare(area);
        m_coming = m_shown;
        encode_into(m_coming, image, quality, true, out);
    }

    void CellEncoder::arrived(size_t count)
    {
        const uint32_t rows = count == 0 ? 0 : m_parts[count - 1].rows;
        if (rows > m_arrived)
        {
            std::copy_n(&m_coming[index(m_arrived)], index(rows - m_arrived), &m_shown[index(m_arrived)]);
            m_arrived = rows;
        }
    }

    void CellEncoder::encode_into(
        std::vector<Cell> &screen, const Samples &image, const Quality &quality, bool apart, std::string &out
    )
    {
        if (screen.empty())
        {
            return;
        }
        if (quality.area_columns * quality.area_rows > 1)
        {
            encode_areas(screen, image, quality, apart, out);
        }
        else
        {
            encode_cells(screen, image, quality, apart, out);
        }
    }

    CellWriter CellEncoder::make_writer() const
    {
        return { m_options.color, *m_tools.characters, m_area.col, m_area.row, m_area.cols };
    }

    // Every cell on its own, in bands of rows side by side.
    void CellEncoder::encode_cells(
        std::vector<Cell> &screen, const Samples &image, const Quality &quality, bool apart, std::string &out
    )
    {
        // The bands follow from the size alone, so the bytes are the same with any number of threads.
        uint32_t height =
            std::max((LEAST_BAND_CELLS + m_area.cols - 1) / m_area.cols, (m_area.rows + MOST_BANDS - 1) / MOST_BANDS);
        if (m_options.slow_new_pairs)
        {
            height = m_area.rows; // each cell depends on what those before it drew
        }
        const uint32_t bands = (m_area.rows + height - 1) / height;
        m_bands.resize(std::max<size_t>(m_bands.size(), bands));
        const size_t refining = std::max(LEAST_REFINING, m_last_bytes / REFINING_SHARE) / bands;
        output::detail::for_ranges(
            m_pool, bands, 1,
            [&](size_t begin, size_t end, size_t slot)
            {
                for (size_t band = begin; band < end; band++)
                {
                    const uint32_t first = static_cast<uint32_t>(band) * height;
                    encode_band(
                        screen, image, quality, apart, first, std::min(first + height, m_area.rows), refining,
                        m_scratch[slot], m_bands[band]
                    );
                }
            }
        );
        for (const Band &band : std::span(m_bands).first(bands))
        {
            std::ranges::transform(
                band.parts, std::back_inserter(m_parts),
                [&](const Part &part) { return Part{ .end = out.size() + part.end, .rows = part.rows }; }
            );
            out += band.text;
        }
    }

    void CellEncoder::encode_band(
        std::vector<Cell> &screen,
        const Samples &image,
        const Quality &quality,
        bool apart,
        uint32_t first,
        uint32_t end,
        size_t refining,
        Scratch &scratch,
        Band &band
    )
    {
        const uint32_t columns = m_area.cols;
        const auto sum = m_tools.rules.halves_only ? m_tools.kernels.sum_halves : m_tools.kernels.sum;
        scratch.sums.resize(std::max<size_t>(scratch.sums.size(), STRETCH));
        scratch.fits.resize(STRETCH);
        scratch.text.resize(std::max<size_t>(scratch.text.size(), (columns * MOST_CELL_BYTES) + SPARE));
        band.text.clear();
        band.parts.clear();
        CellWriter writer = make_writer();
        CellPainter painter(m_tools, writer);
        for (uint32_t row = first; row < end; row++)
        {
            if (apart)
            {
                writer.lose_state();
            }
            writer.write_to(scratch.text.data());
            for (uint32_t column = 0; column < columns; column++)
            {
                const uint32_t at = column % STRETCH;
                if (at == 0)
                {
                    const uint32_t cells = std::min(STRETCH, columns - column);
                    sum(samples_at(image, row, column), cells, scratch.sums.data());
                    m_tools.kernels.fit(scratch.sums.data(), cells, m_tools.rules, scratch.fits.data());
                }
                const CellSums &sums = scratch.sums[at];
                const size_t cell = index(row, column);
                look(sums, m_seen[cell]);
                const bool refined = m_seen[cell].age > 0 && refining > 0;
                const Limits limits = refined ? Limits{} : quality.limits;
                const char *const before = writer.end();
                if (m_options.slow_new_pairs)
                {
                    painter.paint_known(
                        sums, scratch.fits[at], row, column, limits, quality.new_pair, &screen[cell], columns,
                        m_area.rows, m_known
                    );
                }
                else
                {
                    painter.paint(sums, scratch.fits[at], row, column, limits, screen[cell]);
                }
                if (refined)
                {
                    // cppcheck-suppress duplicateExpression -- painting moves the end.
                    refining -= std::min(refining, static_cast<size_t>(writer.end() - before));
                }
            }
            band.text.append(scratch.text.data(), writer.end());
            if (apart)
            {
                band.parts.push_back({ .end = band.text.size(), .rows = row + 1 });
            }
        }
    }

    // Neighbors share one or two colors where that saves more than it costs in error. For slow links.
    void CellEncoder::encode_areas(
        std::vector<Cell> &screen, const Samples &image, const Quality &quality, bool apart, std::string &out
    )
    {
        const uint32_t columns = m_area.cols;
        const uint32_t height = quality.area_rows;
        const uint32_t strips = (m_area.rows + height - 1) / height;
        const size_t strip_cells = static_cast<size_t>(height) * columns;
        m_areas.resize(screen.size());
        m_shapes.resize(screen.size());
        const auto rows_of = [&](uint32_t first) { return std::min(height, m_area.rows - first); };
        // The search reads only the image and the screen, so strips go side by side. Each cell's text
        // depends on the ones before it.
        output::detail::for_ranges(
            m_pool, strips, 1,
            [&](size_t begin, size_t end, size_t slot)
            {
                for (size_t strip = begin; strip < end; strip++)
                {
                    const uint32_t first = static_cast<uint32_t>(strip) * height;
                    for (uint32_t column = 0; column < columns; column += quality.area_columns)
                    {
                        search_tile(
                            screen, image, quality, first, column,
                            { .columns = std::min(quality.area_columns, columns - column), .rows = rows_of(first) },
                            m_scratch[slot]
                        );
                    }
                }
            }
        );

        std::vector<char> &text = m_scratch.front().text;
        text.resize(std::max(text.size(), (strip_cells * MOST_CELL_BYTES) + SPARE));
        CellWriter writer = make_writer();
        CellPainter painter(m_tools, writer);
        for (uint32_t first = 0; first < m_area.rows; first += height)
        {
            if (apart)
            {
                writer.lose_state();
            }
            writer.write_to(text.data());
            draw_strip(screen, image, quality, first, rows_of(first), painter, writer);
            if (apart && writer.inverted())
            {
                writer.invert(); // several parts can go out as one, without a reset in between
            }
            out.append(text.data(), writer.end());
            if (apart)
            {
                m_parts.push_back({ .end = out.size(), .rows = first + rows_of(first) });
            }
        }
    }

    // Finds the areas of the part that starts at a cell.
    void CellEncoder::search_tile(
        const std::vector<Cell> &screen,
        const Samples &image,
        const Quality &quality,
        uint32_t first,
        uint32_t column,
        AreaSearch::Tile tile,
        Scratch &scratch
    )
    {
        const size_t cells = static_cast<size_t>(tile.columns) * tile.rows;
        scratch.sums.resize(std::max(scratch.sums.size(), cells));
        for (uint32_t row = 0; row < tile.rows; row++)
        {
            CellSums *const sums = &scratch.sums[static_cast<size_t>(row) * tile.columns];
            m_tools.kernels.sum(samples_at(image, first + row, column), tile.columns, sums);
            for (uint32_t i = 0; i < tile.columns; i++)
            {
                look(sums[i], m_seen[index(first + row, column + i)]);
            }
        }
        const size_t from = index(first, column);
        tile.sums = std::span(scratch.sums).first(cells);
        tile.stride = m_area.cols;
        tile.shown = std::span(screen).subspan(from);
        tile.seen = std::span<const Seen>(m_seen).subspan(from);
        tile.areas = std::span(m_areas).subspan(from);
        tile.shapes = std::span(m_shapes).subspan(from);
        scratch.search.search(tile, quality.limits);
    }

    void CellEncoder::draw_strip(
        std::vector<Cell> &screen,
        const Samples &image,
        const Quality &quality,
        uint32_t first,
        uint32_t rows,
        CellPainter &painter,
        CellWriter &writer
    )
    {
        // The tall ones from left to right, then what is left row by row: the shortest ways.
        for (uint32_t column = 0; column < m_area.cols; column++)
        {
            for (uint32_t row = first; row < first + rows; row++)
            {
                const Area &area = m_areas[index(row, column)];
                if (area.kind != Area::Kind::None && area.rows > 1)
                {
                    draw_area(screen, area, quality.limits, row, column, writer);
                }
            }
        }
        for (uint32_t row = first; row < first + rows; row++)
        {
            for (uint32_t column = 0; column < m_area.cols; column++)
            {
                const size_t cell = index(row, column);
                const Area &area = m_areas[cell];
                if (area.kind == Area::Kind::None || area.rows > 1)
                {
                    continue;
                }
                if (area.columns > 1)
                {
                    draw_area(screen, area, quality.limits, row, column, writer);
                    continue;
                }
                // A lone cell chooses again, now that the colors set before it are known.
                CellSums sums{};
                Fit fit;
                m_tools.kernels.sum(samples_at(image, row, column), 1, &sums);
                m_tools.kernels.fit(&sums, 1, m_tools.rules, &fit);
                const float still = still_share(m_seen[cell].age);
                const Limits limits{ .byte = quality.limits.byte * still,
                                     .off = static_cast<int32_t>(static_cast<float>(quality.limits.off) * still) };
                Cell drawn;
                painter.paint(sums, fit, row, column, limits, drawn);
                screen[cell] = drawn;
            }
        }
    }

    void CellEncoder::draw_area(
        std::vector<Cell> &screen, const Area &area, Limits limits, uint32_t row, uint32_t column, CellWriter &writer
    )
    {
        const int32_t samples = int32_t{ area.columns } * area.rows * SAMPLES;
        // The color to set, unless the one that is set is near enough.
        const auto change = [&](Code set, Code wanted) -> std::optional<Code>
        {
            if (set == wanted)
            {
                return std::nullopt;
            }
            if (set != UNKNOWN)
            {
                const Channels now = m_tools.codes.channels(set);
                const Channels then = m_tools.codes.channels(wanted);
                if (farthest(now, then) <= limits.off / 2 &&
                    static_cast<float>(samples * distance(now, then)) < limits.byte * ONE_COLOR)
                {
                    return std::nullopt;
                }
            }
            return wanted;
        };
        const auto put = [&](uint32_t y, uint32_t x, int shape)
        {
            writer.move(y, x);
            writer.put(shape);
            screen[index(y, x)] = make_cell(shape, writer.fore(), writer.back());
        };
        const bool upwards = area.rows > 1 && writer.in_row(row + area.rows - 1);
        const auto each_row = [&](const auto &body)
        {
            for (uint32_t i = 0; i < area.rows; i++)
            {
                body(upwards ? row + area.rows - 1 - i : row + i);
            }
        };

        if (area.kind == Area::Kind::Flat)
        {
            const bool erases = m_options.erases_in_color && area.columns >= AreaSearch::LEAST_ERASED;
            if (erases && writer.inverted())
            {
                writer.invert();
            }
            writer.colors(std::nullopt, change(writer.back(), area.back));
            each_row(
                [&](uint32_t y)
                {
                    if (erases)
                    {
                        writer.move(y, column);
                        writer.erase(area.columns);
                        std::fill_n(&screen[index(y, column)], area.columns, make_cell(BLANK, 0, writer.back()));
                        return;
                    }
                    for (uint32_t x = column; x < column + area.columns; x++)
                    {
                        put(y, x, BLANK);
                    }
                }
            );
            return;
        }
        writer.colors(change(writer.fore(), area.fore), change(writer.back(), area.back));
        bool swapped = false;
        each_row(
            [&](uint32_t y)
            {
                for (uint32_t x = column; x < column + area.columns; x++)
                {
                    const int shape = m_shapes[index(y, x)];
                    if (!writer.has(swapped ? complement(shape) : shape))
                    {
                        writer.invert();
                        swapped = !swapped;
                    }
                    put(y, x, swapped ? complement(shape) : shape);
                }
            }
        );
    }
} // namespace blocks
