#include "src/output/sixel/bands.h"

#include "src/output/escape.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/compiler.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace sixel
{
    namespace
    {
        // Columns of a color's own width. A gap this long ends a piece. foot, WezTerm and contour walk
        // every skipped column, so a color far away is cheaper in a pass it shares with others.
        constexpr uint32_t PIECE_GAP = 8;
        // A run reaches across at most this many columns that later colors draw over.
        constexpr uint32_t COVERED_GAP = 16;

        constexpr char SKIP = '?';
        constexpr char FIRST_CHARACTER = '?'; // no row, and one more for each combination

        // The most characters a number or a run takes: "!", up to 5 digits and one more.
        constexpr size_t LONGEST_RUN = 7;
        // "$", "#255" and a gap.
        constexpr size_t BEFORE_PIECE = 1 + 4 + LONGEST_RUN;

        // Numbers with their length, since most of a stream is numbers.
        struct Digits
        {
            std::array<char, 3> text{};
            uint8_t count = 0;
        };
        constexpr std::array<Digits, 1000> all_numbers() noexcept
        {
            std::array<Digits, 1000> numbers{};
            for (uint32_t i = 0; i < numbers.size(); i++)
            {
                Digits &digits = numbers[i];
                for (uint32_t unit = i < 10 ? 1 : i < 100 ? 10 : 100; unit != 0; unit /= 10)
                {
                    digits.text[digits.count++] = static_cast<char>('0' + (i / unit % 10));
                }
            }
            return numbers;
        }
        constexpr std::array<Digits, 1000> NUMBERS = all_numbers();

        char *put_number(char *to, uint32_t value) noexcept
        {
            if (value >= NUMBERS.size())
            {
                return to + output::detail::write_uint(to, value);
            }
            const Digits &digits = NUMBERS[value];
            std::memcpy(to, digits.text.data(), digits.text.size());
            return to + digits.count;
        }

        char *put_run(char *to, uint32_t length, char character) noexcept
        {
            if (length <= 3)
            {
                std::memset(to, character, 3);
                return to + length;
            }
            *to++ = '!';
            to = put_number(to, length);
            *to++ = character;
            return to;
        }

        // Makes room for this many without writing any.
        template <class T> T *room_for(std::vector<T> &values, size_t count)
        {
            if (values.size() < count)
            {
                values.resize(count);
            }
            return values.data();
        }

        // The rows painted in any of the segments, or enough of them to clash with `rows`.
        uint32_t painted_in(const uint8_t *painted, uint32_t begin, uint32_t end, uint32_t rows) noexcept
        {
            uint32_t all = 0;
            for (; begin < end && (all & rows) == 0; begin++)
            {
                all |= painted[begin];
            }
            return all;
        }
    } // namespace

    void BandWriter::find_segments(const BandRows &rows, BandWidth width)
    {
        const uint32_t columns = width.columns;
        // One more, since the search below reads eight at a time.
        constexpr uint32_t STEP = 8;
        m_changes.assign(size_t{ columns } + STEP, 0);
        uint8_t *const changes = m_changes.data();
        for (size_t r = 0; r < rows.count; r++)
        {
            const uint8_t *const row = rows.row[r];
            for (uint32_t x = 1; x < columns; x++)
            {
                changes[x] |= static_cast<uint8_t>(row[x] ^ row[x - 1]);
            }
        }
        uint32_t *const starts = room_for(m_starts, size_t{ columns } + 1);
        uint32_t count = 0;
        starts[count++] = 0;
        for (uint32_t x = 0; x < columns; x += STEP)
        {
            uint64_t any = 0;
            std::memcpy(&any, changes + x, STEP);
            if (any == 0)
            {
                continue;
            }
            for (uint32_t k = x; k < x + STEP; k++)
            {
                // Written every time and kept only at a change, since textures make a branch
                // unpredictable.
                starts[count] = k;
                count += changes[k] != 0 ? 1 : 0;
            }
        }
        starts[count] = columns;
        m_segments = count;
    }

    void BandWriter::collect_parts(const BandRows &rows)
    {
        std::array<uint32_t, MAX_REGISTERS + 1> last{}; // behind the color's last part, 0 without one
        std::array<uint32_t, MAX_REGISTERS + 1> pixels{};
        std::array<uint32_t, MAX_REGISTERS + 1> counts{};
        std::array<uint32_t, BAND_ROWS> heights{};
        std::ranges::transform(
            rows.bits, heights.begin(), [](uint8_t bits) { return static_cast<uint32_t>(std::popcount(bits)); }
        );
        Part *const parts = room_for(m_parts, m_segments * rows.count);
        const uint32_t *const starts = m_starts.data();
        uint32_t count = 0;
        m_colors.clear();
        for (uint32_t segment = 0; segment < m_segments; segment++)
        {
            const uint32_t begin = count;
            const uint32_t width = starts[segment + 1] - starts[segment];
            for (size_t r = 0; r < rows.count; r++)
            {
                const uint8_t color = rows.row[r][starts[segment]];
                pixels[color] += width * heights[r];
                const uint32_t before = last[color];
                if (before > begin)
                {
                    parts[before - 1].bits |= rows.bits[r];
                    continue;
                }
                if (before == 0)
                {
                    m_colors.push_back({ .color = color });
                }
                counts[color]++;
                parts[count++] = { .segment = static_cast<uint16_t>(segment), .bits = rows.bits[r], .color = color };
                last[color] = count;
            }
        }
        for (ColorParts &color : m_colors)
        {
            color.count = counts[color.color];
            color.pixels = pixels[color.color];
        }
        m_part_count = count;
    }

    // Large colors first, since the others can cover them.
    void BandWriter::order_colors()
    {
        std::ranges::stable_sort(m_colors, std::ranges::greater{}, &ColorParts::pixels);
        std::array<uint32_t, MAX_REGISTERS + 1> next{};
        uint32_t begin = 0;
        m_used.reset();
        for (ColorParts &color : m_colors)
        {
            color.begin = begin;
            next[color.color] = begin;
            begin += color.count;
            m_used.set(color.color);
        }
        Part *const by_color = room_for(m_by_color, m_part_count);
        const Part *const parts = m_parts.data();
        for (uint32_t i = 0; i < m_part_count; i++)
        {
            by_color[next[parts[i].color]++] = parts[i];
        }
    }

    // As many of the color's parts as one run can draw. It paints all their rows over its whole
    // length, so none of them may be painted there already.
    RASTERMINAL_ALWAYS_INLINE BandWriter::Run
    BandWriter::run_from(const ColorParts &color, uint32_t part, uint32_t most_gap) const
    {
        const Part *const parts = &m_by_color[color.begin];
        const uint8_t *const painted = m_painted.data();
        const uint32_t *const starts = m_starts.data();
        uint32_t rows = parts[part].bits;
        uint32_t segment = parts[part].segment;
        uint32_t taken = painted[segment];
        uint32_t next = part + 1;
        for (; next < color.count; next++)
        {
            const uint32_t other = parts[next].segment;
            const uint32_t more = rows | parts[next].bits;
            uint32_t clash = taken | painted[other];
            if (other > segment + 1)
            {
                if (starts[other] - starts[segment + 1] >= most_gap)
                {
                    break;
                }
                clash |= painted_in(painted, segment + 1, other, more);
            }
            if ((more & clash) != 0)
            {
                break;
            }
            rows = more;
            taken = clash;
            segment = other;
        }
        return { .last_part = next, .last_segment = segment, .bits = static_cast<uint8_t>(rows) };
    }

    char *BandWriter::text() const noexcept
    {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): a buffer of bytes for characters
        return reinterpret_cast<char *>(m_text.data());
    }

    void BandWriter::finish_piece(Piece &piece, uint32_t last_segment, uint32_t least_sweep)
    {
        piece.to = m_starts[last_segment + 1];
        piece.text_end = static_cast<uint32_t>(m_end - text());
        uint16_t *const sweeps = m_sweeps.data();
        uint16_t highest = 0;
        for (uint32_t segment = piece.segment; segment <= last_segment; segment++)
        {
            highest = std::max(highest, sweeps[segment]);
        }
        piece.sweep = std::max(highest + 1u, least_sweep);
        std::fill(sweeps + piece.segment, sweeps + last_segment + 1, static_cast<uint16_t>(piece.sweep));
        m_pieces.push_back(piece);
    }

    void BandWriter::draw_color(const ColorParts &color, uint32_t pixel)
    {
        const Part *const parts = &m_by_color[color.begin];
        const char *const begin_of_text = text();
        const uint32_t *const starts = m_starts.data();
        Piece piece{};
        bool open = false;
        uint32_t last_segment = 0;
        uint32_t sweep = 0;
        for (uint32_t part = 0; part < color.count;)
        {
            const Run run = run_from(color, part, COVERED_GAP * pixel);
            const uint32_t from = starts[parts[part].segment];
            if (open)
            {
                const uint32_t gap = from - starts[last_segment + 1];
                if (gap >= PIECE_GAP * pixel)
                {
                    finish_piece(piece, last_segment, sweep);
                    sweep = piece.sweep;
                    open = false;
                }
                else if (gap > 0)
                {
                    m_end = put_run(m_end, gap, SKIP);
                }
            }
            if (!open)
            {
                piece = { .segment = parts[part].segment,
                          .from = from,
                          .to = from,
                          .text_begin = static_cast<uint32_t>(m_end - begin_of_text),
                          .text_end = 0,
                          .next = -1,
                          .sweep = 0,
                          .color = color.color };
                open = true;
            }
            m_end = put_run(m_end, starts[run.last_segment + 1] - from, static_cast<char>(FIRST_CHARACTER + run.bits));
            last_segment = run.last_segment;
            part = run.last_part;
        }
        finish_piece(piece, last_segment, sweep);
        uint8_t *const painted = m_painted.data();
        for (uint32_t part = 0; part < color.count; part++)
        {
            painted[parts[part].segment] |= parts[part].bits;
        }
    }

    // By sweep, and from left to right in each.
    void BandWriter::order_pieces()
    {
        m_first.assign(m_segments, -1);
        uint32_t sweeps = 0;
        for (size_t i = m_pieces.size(); i-- > 0;)
        {
            Piece &piece = m_pieces[i];
            piece.next = m_first[piece.segment];
            m_first[piece.segment] = static_cast<int32_t>(i);
            sweeps = std::max(sweeps, piece.sweep);
        }
        m_counts.assign(size_t{ sweeps } + 2, 0);
        for (const Piece &piece : m_pieces)
        {
            m_counts[piece.sweep + 1]++;
        }
        for (size_t sweep = 1; sweep < m_counts.size(); sweep++)
        {
            m_counts[sweep] += m_counts[sweep - 1];
        }
        m_order.resize(m_pieces.size());
        for (const int32_t first : m_first)
        {
            for (int32_t i = first; i >= 0; i = m_pieces[static_cast<size_t>(i)].next)
            {
                m_order[m_counts[m_pieces[static_cast<size_t>(i)].sweep]++] = static_cast<uint32_t>(i);
            }
        }
    }

    void BandWriter::join(std::string &out)
    {
        const char *const begin_of_text = text();
        char *const begin = m_end;
        char *to = begin;
        int color = -1;
        uint32_t sweep = m_pieces[m_order[0]].sweep;
        uint32_t x = 0;
        for (const uint32_t i : m_order)
        {
            const Piece &piece = m_pieces[i];
            if (piece.sweep != sweep)
            {
                *to++ = '$';
                sweep = piece.sweep;
                x = 0;
            }
            if (piece.color != color)
            {
                *to++ = '#';
                to = put_number(to, piece.color);
                color = piece.color;
            }
            if (piece.from > x)
            {
                to = put_run(to, piece.from - x, SKIP);
            }
            const size_t size = piece.text_end - piece.text_begin;
            std::memcpy(to, begin_of_text + piece.text_begin, size);
            to += size;
            x = piece.to;
        }
        out.append(begin, to);
    }

    void BandWriter::append(std::string &out, const BandRows &rows, BandWidth width)
    {
        find_segments(rows, width);
        collect_parts(rows);
        order_colors();
        if (width.pixel != 1)
        {
            for (uint32_t i = 0; i <= m_segments; i++)
            {
                m_starts[i] = std::min(width.pixels, m_starts[i] * width.pixel);
            }
        }
        m_painted.assign(m_segments, 0);
        m_sweeps.assign(m_segments, 0);
        m_pieces.clear();
        // Every part is at most a gap and a run, and a piece of its own. The text is there twice, by
        // color and in order.
        const size_t most = m_part_count * ((4 * LONGEST_RUN) + BEFORE_PIECE);
        (void)m_text.reserve(most + LONGEST_RUN);
        m_end = text();
        for (const ColorParts &color : m_colors)
        {
            draw_color(color, width.pixel);
        }
        order_pieces();
        join(out);
    }
} // namespace sixel
