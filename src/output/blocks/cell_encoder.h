#pragma once

#include "src/output/blocks/area_search.h"
#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"
#include "src/output/blocks/cell_fit.h"
#include "src/output/blocks/cell_painter.h"
#include "src/output/blocks/cell_writer.h"
#include "src/output/blocks/pair_set.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/terminal/terminals.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace blocks
{
    // How a frame trades its picture for bytes.
    struct Quality
    {
        Limits limits;
        // The largest area whose cells share their colors, at most AreaSearch::MOST_CELLS; one cell: none do.
        uint32_t area_columns = 1;
        uint32_t area_rows = 1;
        // The squared error a pair of character and colors has to save that the terminal has not drawn yet.
        float new_pair = 0.0F;
    };

    // Turns images into the text that changes the screen into them. Knows what every cell shows.
    class CellEncoder
    {
      public:
        struct Options
        {
            ColorMode color = ColorMode::TrueColor;
            terminal::BlockGlyphs glyphs = terminal::BlockGlyphs::Reduced;
            bool erases_in_color = false; // ECH fills with the background color
            bool slow_new_pairs = false;  // Quality::new_pair counts, for frames without areas
        };

        // Whole rows whose text stands alone: it ends at `end` in the output.
        struct Part
        {
            size_t end = 0;
            uint32_t rows = 0; // down to here
        };

        CellEncoder(const Options &options, platform::ThreadPool *pool);

        // The screen shows something else now.
        void forget();
        // Appends the text. The colors are reset behind it.
        void encode(const Samples &image, terminal::CellRect area, const Quality &quality, std::string &out);

        // The same, but as parts() between which other text may go out, without a reset. The screen
        // counts as changed only as far as arrived() says.
        void encode_parts(const Samples &image, terminal::CellRect area, const Quality &quality, std::string &out);
        [[nodiscard]] std::span<const Part> parts() const noexcept { return m_parts; }
        // The first `count` of them went out.
        void arrived(size_t count);

        // Pairs of character and colors in the last text that the terminal had not drawn yet. Only
        // counted with slow_new_pairs.
        [[nodiscard]] size_t new_pairs() const noexcept { return m_known.fresh(); }

      private:
        // What one thread needs.
        struct Scratch
        {
            Scratch(const CellTools &tools, bool erases) : search(tools, erases) {}

            std::vector<CellSums> sums;
            std::vector<Fit> fits;
            std::vector<char> text;
            AreaSearch search;
        };
        // Rows that one thread encodes.
        struct Band
        {
            std::string text;
            std::vector<Part> parts; // ends within the text
        };

        void prepare(terminal::CellRect area);
        void encode_into(
            std::vector<Cell> &screen, const Samples &image, const Quality &quality, bool apart, std::string &out
        );
        [[nodiscard]] CellWriter make_writer() const;
        [[nodiscard]] size_t index(uint32_t row, uint32_t column = 0) const noexcept
        {
            return (static_cast<size_t>(row) * m_area.cols) + column;
        }

        void encode_cells(
            std::vector<Cell> &screen, const Samples &image, const Quality &quality, bool apart, std::string &out
        );
        void encode_band(
            std::vector<Cell> &screen,
            const Samples &image,
            const Quality &quality,
            bool apart,
            uint32_t first,
            uint32_t end,
            size_t refining,
            Scratch &scratch,
            Band &band
        );
        void encode_areas(
            std::vector<Cell> &screen, const Samples &image, const Quality &quality, bool apart, std::string &out
        );
        void search_tile(
            const std::vector<Cell> &screen,
            const Samples &image,
            const Quality &quality,
            uint32_t first,
            uint32_t column,
            AreaSearch::Tile tile,
            Scratch &scratch
        );
        void draw_strip(
            std::vector<Cell> &screen,
            const Samples &image,
            const Quality &quality,
            uint32_t first,
            uint32_t rows,
            CellPainter &painter,
            CellWriter &writer
        );
        void draw_area(
            std::vector<Cell> &screen,
            const Area &area,
            Limits limits,
            uint32_t row,
            uint32_t column,
            CellWriter &writer
        );

        Options m_options;
        platform::ThreadPool *m_pool;
        CellTools m_tools;
        terminal::CellRect m_area;
        std::vector<Cell> m_shown;
        std::vector<Cell> m_coming; // m_shown once every part has arrived
        std::vector<Part> m_parts;
        uint32_t m_arrived = 0; // rows
        std::vector<Seen> m_seen;
        std::vector<Area> m_areas;
        std::vector<uint8_t> m_shapes;
        std::vector<Scratch> m_scratch;
        std::vector<Band> m_bands;
        PairSet m_known;
        size_t m_last_bytes = 0;
    };
} // namespace blocks
