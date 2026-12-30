#pragma once

#include "src/output/buffer.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/compiler.h"

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sixel
{
    using Registers = std::bitset<MAX_REGISTERS + 1>;

    // The rows of register numbers a band shows. Pixels taller than one row fill several.
    struct BandRows
    {
        std::array<const uint8_t *, BAND_ROWS> row{};
        std::array<uint8_t, BAND_ROWS> bits{}; // the rows of the band each one fills
        size_t count = 0;
    };

    // How far the columns of a band reach.
    struct BandWidth
    {
        uint32_t columns = 0; // register numbers in a row
        uint32_t pixel = 1;   // pixels each one is wide
        uint32_t pixels = 0;  // the band's width, which cuts off the last column
    };

    // Writes the characters of a band. A color drawn later covers what an earlier one drew too much,
    // so runs reach across pixels that are still to come.
    class BandWriter
    {
      public:
        void append(std::string &out, const BandRows &rows, BandWidth width);
        // The registers the last band used.
        [[nodiscard]] const Registers &used() const noexcept { return m_used; }

      private:
        // One register's rows in a segment, which is a range of columns without a change.
        struct Part
        {
            uint16_t segment;
            uint8_t bits;
            uint8_t color;
        };
        struct ColorParts
        {
            uint8_t color = 0;
            uint32_t begin = 0; // in m_by_color
            uint32_t count = 0;
            uint32_t pixels = 0;
        };
        // Text of one color without a long gap.
        struct Piece
        {
            uint32_t segment;
            uint32_t from; // columns of pixels
            uint32_t to;
            uint32_t text_begin;
            uint32_t text_end;
            int32_t next; // with the same first segment
            uint32_t sweep;
            uint8_t color;
        };
        // Parts drawn as one run.
        struct Run
        {
            uint32_t last_part; // behind it
            uint32_t last_segment;
            uint8_t bits;
        };

        [[nodiscard]] char *text() const noexcept;
        void find_segments(const BandRows &rows, BandWidth width);
        void collect_parts(const BandRows &rows);
        void order_colors();
        void draw_color(const ColorParts &color, uint32_t pixel);
        // Runs are short, so a call for each would load the members again and again.
        [[nodiscard]] RASTERMINAL_ALWAYS_INLINE Run
        run_from(const ColorParts &color, uint32_t part, uint32_t most_gap) const;
        // Puts it into the lowest sweep above every earlier piece it shares a column with.
        void finish_piece(Piece &piece, uint32_t last_segment, uint32_t least_sweep);
        void order_pieces();
        void join(std::string &out);

        // Per column, and never smaller than before.
        std::vector<uint8_t> m_changes; // not 0 where any row differs from the column before
        std::vector<uint32_t> m_starts; // of the segments, and the width behind them
        uint32_t m_segments = 0;
        std::vector<Part> m_parts;
        std::vector<Part> m_by_color;
        uint32_t m_part_count = 0;
        std::vector<ColorParts> m_colors;
        // Per segment.
        std::vector<uint8_t> m_painted; // the rows no later color may touch
        std::vector<uint16_t> m_sweeps; // the highest so far
        std::vector<int32_t> m_first;   // the first piece that starts there
        std::vector<Piece> m_pieces;
        std::vector<uint32_t> m_counts; // of the pieces of each sweep
        std::vector<uint32_t> m_order;  // of the pieces
        output::detail::ByteBuffer m_text;
        char *m_end = nullptr; // of the text so far
        Registers m_used;
    };
} // namespace sixel
