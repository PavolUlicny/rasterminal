#include "src/output/blocks/cell_painter.h"

#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"
#include "src/output/blocks/cell_fit.h"
#include "src/output/blocks/cell_writer.h"
#include "src/output/blocks/pair_set.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace blocks
{
    namespace
    {
        // What cells take in truecolor, in bytes with the way to them. Set over the frames of eight
        // scenes at 80x24 to 400x110 cells for the best picture at equal bytes.
        constexpr float DRAWN_FLAT = 14.0F;   // a cell on average, which one that stays saves
        constexpr float DRAWN_SHAPE = 24.0F;  // the same with a character
        constexpr float FRESH_FLAT = 18.0F;   // with its own color
        constexpr float FRESH_SHAPE = 35.0F;  // with two of its own
        constexpr float SECOND_COLOR = 17.0F; // what a shape costs over a blank
        constexpr float ONE_COLOR = 15.0F;    // setting it
        constexpr float CHARACTER = 2.0F;     // over a space
        // The same for the fixed colors, which are shorter.
        constexpr float FIXED_FLAT = 8.0F;
        constexpr float FIXED_SHAPE = 11.0F;
        constexpr float FIXED_COLOR = 8.0F;

        // How far around a cell its neighbors' pairs are tried in its place.
        constexpr uint32_t NEAR_COLUMNS = 2;
        constexpr uint32_t NEAR_ROWS = 1;

        // More than the error of a float with a cell's sums.
        constexpr float ROUNDING = 4.0F;
    } // namespace

    CellPainter::Picture CellPainter::flat(const CellSums &sums) const
    {
        const Code code = m_tools.codes.code(mean(sums.total, SAMPLES));
        const Channels color = m_tools.codes.channels(code);
        const int32_t error = sums.square - (2 * dot(color, sums.total)) + (SAMPLES * dot(color, color));
        return { .shape = BLANK, .fore = color, .back = color, .fore_code = code, .back_code = code, .error = error };
    }

    // The least error of all.
    CellPainter::Picture CellPainter::best(const CellSums &sums, const Fit &fit) const
    {
        if (m_tools.codes.indexed())
        {
            return best_fixed(sums, fit);
        }
        const auto shape = static_cast<uint32_t>(fit.shape);
        if (shape != BLANK)
        {
            const Regions regions(sums, shape);
            const Channels fore = regions.fore();
            const Channels back = regions.back();
            const Code fore_code = m_tools.codes.code(fore);
            const Code back_code = m_tools.codes.code(back);
            if (fore_code != back_code)
            {
                return { .shape = shape,
                         .fore = fore,
                         .back = back,
                         .fore_code = fore_code,
                         .back_code = back_code,
                         .error = regions.error(sums, fore, back) };
            }
        }
        return flat(sums);
    }

    // With few colors the best shape depends on how near each region has one.
    CellPainter::Picture CellPainter::best_fixed(const CellSums &sums, const Fit &fit) const
    {
        Picture found = flat(sums);
        if (fit.shape == BLANK)
        {
            return found;
        }
        const auto consider = [&](uint32_t shape)
        {
            const Regions regions(sums, shape);
            const Code fore = m_tools.codes.code(regions.fore());
            const Code back = m_tools.codes.code(regions.back());
            const Channels fore_shown = m_tools.codes.channels(fore);
            const Channels back_shown = m_tools.codes.channels(back);
            const int32_t error = regions.error(sums, fore_shown, back_shown);
            // Equal errors go to the lower shape, whatever the order.
            if (fore != back && (error < found.error || (error == found.error && shape < found.shape)))
            {
                found = { .shape = shape,
                          .fore = fore_shown,
                          .back = back_shown,
                          .fore_code = fore,
                          .back_code = back,
                          .error = error };
            }
        };
        // The best shape in any colors is mostly also the best here, and then rules out the others: none
        // has less error in fixed colors than in its own.
        consider(static_cast<uint32_t>(fit.shape));
        const float in_one_color = static_cast<float>(sums.square) -
                                   (static_cast<float>(dot(sums.total, sums.total)) / static_cast<float>(SAMPLES));
        for (uint32_t i = 0; i < m_tools.rules.count; i++)
        {
            const uint32_t shape = m_tools.rules.shapes[i];
            if (in_one_color - fit.gains[shape] <= static_cast<float>(found.error) + ROUNDING &&
                shape != static_cast<uint32_t>(fit.shape))
            {
                consider(shape);
            }
        }
        return found;
    }

    CellPainter::Picture CellPainter::picture_of(const CellSums &sums, const Cell &cell) const
    {
        const Cell plain = cell.plain();
        Picture picture{ .shape = plain.shape,
                         .fore = m_tools.codes.channels(plain.fore),
                         .back = m_tools.codes.channels(plain.back),
                         .fore_code = plain.fore,
                         .back_code = plain.back };
        picture.error = Regions(sums, picture.shape).error(sums, picture.fore, picture.back);
        return picture;
    }

    bool CellPainter::same(const Cell &cell, const Picture &picture)
    {
        const Cell plain = cell.plain();
        return plain.shape == picture.shape && plain.back == picture.back_code &&
               (picture.shape == BLANK || plain.fore == picture.fore_code);
    }

    // How much farther than the nearest color there is.
    int32_t CellPainter::off(const Channels &mean, const Channels &color) const
    {
        const int32_t apart = farthest(mean, color);
        return m_tools.codes.indexed() ? apart - farthest(mean, m_tools.codes.channels(m_tools.codes.code(mean)))
                                       : apart;
    }

    int32_t CellPainter::off(const CellSums &sums, const Picture &picture) const
    {
        const Regions regions(sums, picture.shape);
        const int32_t back = off(regions.back(), picture.back);
        return picture.shape == BLANK ? back : std::max(back, off(regions.fore(), picture.fore));
    }

    // Whether `offer` is close enough to `wanted` to save the bytes between them.
    bool CellPainter::good_enough(
        const CellSums &sums, const Picture &offer, const Picture &wanted, Limits limits, float bytes
    ) const
    {
        if (m_tools.codes.indexed() && offer.error <= wanted.error)
        {
            return true;
        }
        return static_cast<float>(offer.error - wanted.error) < limits.byte * bytes && off(sums, offer) <= limits.off;
    }

    // Draws the cell in the two colors that are set, if new ones are not worth `fresh_cost`.
    bool CellPainter::reuse_colors(
        const CellSums &sums, float fresh_cost, uint32_t row, uint32_t column, Limits limits, Cell &shown
    )
    {
        const Code fore = m_writer.fore();
        const Code back = m_writer.back();
        if (fore == UNKNOWN || back == UNKNOWN)
        {
            return false;
        }
        const Pair colors{ .fore = m_tools.codes.channels(fore), .back = m_tools.codes.channels(back) };
        const float character = CHARACTER * limits.byte;
        Match match;
        if (m_tools.rules.halves_only)
        {
            match = match_half(sums, colors, static_cast<int32_t>(character));
        }
        else
        {
            if (static_cast<float>(error_floor(sums, colors)) >= fresh_cost)
            {
                return false; // as after the search below, which takes longer
            }
            m_tools.kernels.match(&sums, 1, m_tools.rules, colors, static_cast<int32_t>(character), &match, nullptr);
        }
        const float cost = static_cast<float>(match.error) + (match.shape == BLANK ? 0.0F : character);
        if (cost >= fresh_cost)
        {
            return false;
        }
        const Cell cell = make_cell(match.shape, fore, back);
        if (off(sums, picture_of(sums, cell)) > limits.off)
        {
            return false;
        }
        if (cell == shown)
        {
            return true;
        }
        m_writer.move(row, column);
        m_writer.put(match.shape);
        shown = cell;
        return true;
    }

    // Which of the set colors can stay for a picture, drawn with its complement or not.
    CellPainter::Kept
    CellPainter::kept_colors(const CellSums &sums, const Picture &picture, bool mirrored, Limits limits) const
    {
        const Code fore = m_writer.fore();
        const Code back = m_writer.back();
        const bool drawn = picture.shape != BLANK;
        if (limits.byte <= 0.0F)
        {
            return { .fore = !drawn || fore == (mirrored ? picture.back_code : picture.fore_code),
                     .back = back == (mirrored ? picture.fore_code : picture.back_code) };
        }
        const Channels set_fore = fore == UNKNOWN ? Channels{} : m_tools.codes.channels(fore);
        const Channels set_back = back == UNKNOWN ? Channels{} : m_tools.codes.channels(back);
        const Channels &want_fore = mirrored ? picture.back : picture.fore;
        const Channels &want_back = mirrored ? picture.fore : picture.back;
        if (m_tools.codes.indexed())
        {
            const auto fits = [&](const Channels &with_fore, const Channels &with_back)
            {
                if (with_fore == want_fore && with_back == want_back)
                {
                    return true;
                }
                Picture other = picture;
                other.fore = mirrored ? with_back : with_fore;
                other.back = mirrored ? with_fore : with_back;
                other.error = Regions(sums, picture.shape).error(sums, other.fore, other.back);
                return good_enough(sums, other, picture, limits, FIXED_COLOR);
            };
            Kept kept{ .fore = !drawn || (fore != UNKNOWN && fits(set_fore, want_back)),
                       .back = back != UNKNOWN && fits(want_fore, set_back) };
            // Each alone can be good enough and both together not.
            if (drawn && kept.fore && kept.back && !fits(set_fore, set_back))
            {
                kept.back = false;
            }
            return kept;
        }
        const int32_t covered = COVERED[picture.shape];
        const int32_t fore_count = mirrored ? SAMPLES - covered : covered;
        const auto close = [&](Code code, const Channels &set, const Channels &want, int32_t count)
        {
            return code != UNKNOWN && farthest(set, want) <= limits.off &&
                   static_cast<float>(count * distance(set, want)) < limits.byte * ONE_COLOR;
        };
        return { .fore = !drawn || close(fore, set_fore, want_fore, fore_count),
                 .back = close(back, set_back, want_back, SAMPLES - fore_count) };
    }

    void CellPainter::draw(const Picture &picture, bool mirrored, Kept kept, uint32_t row, uint32_t column, Cell &shown)
    {
        const Code fore = mirrored ? picture.back_code : picture.fore_code;
        const Code back = mirrored ? picture.fore_code : picture.back_code;
        const int shape = static_cast<int>(picture.shape) + (mirrored ? MIRROR : 0);
        // Colors that are only near what they should be can give what is there already.
        if (make_cell(shape, kept.fore ? m_writer.fore() : fore, kept.back ? m_writer.back() : back) == shown)
        {
            return;
        }
        m_writer.move(row, column);
        m_writer.colors(kept.fore ? std::nullopt : std::optional(fore), kept.back ? std::nullopt : std::optional(back));
        m_writer.put(shape);
        shown = make_cell(shape, m_writer.fore(), m_writer.back());
    }

    void
    CellPainter::paint(const CellSums &sums, const Fit &fit, uint32_t row, uint32_t column, Limits limits, Cell &shown)
    {
        const bool exact = limits.byte <= 0.0F;
        const bool indexed = m_tools.codes.indexed();
        Picture picture = best(sums, fit);
        if (shown.drawn())
        {
            if (same(shown, picture))
            {
                return;
            }
            if (!exact)
            {
                const Picture now = picture_of(sums, shown);
                const float bytes =
                    now.shape == BLANK ? (indexed ? FIXED_FLAT : DRAWN_FLAT) : (indexed ? FIXED_SHAPE : DRAWN_SHAPE);
                if (good_enough(sums, now, picture, limits, bytes))
                {
                    return;
                }
            }
        }
        if (!exact && !indexed)
        {
            const Picture plain = picture.shape == BLANK ? picture : flat(sums);
            const auto cost = [&](const Picture &what, float bytes)
            { return static_cast<float>(what.error) + (limits.byte * bytes); };
            const float fresh = std::min(cost(plain, FRESH_FLAT), cost(picture, FRESH_SHAPE));
            if (reuse_colors(sums, fresh, row, column, limits, shown))
            {
                return;
            }
            if (picture.shape != BLANK && cost(plain, 0) < cost(picture, SECOND_COLOR) &&
                std::max(farthest(picture.fore, plain.back), farthest(picture.back, plain.back)) <= limits.off)
            {
                picture = plain;
            }
        }
        Kept kept = kept_colors(sums, picture, false, limits);
        bool mirrored = false;
        if (picture.shape != BLANK && m_tools.rules.mirrored[picture.shape] == 0)
        {
            const Kept other = kept_colors(sums, picture, true, limits);
            mirrored = other.count() > kept.count();
            kept = mirrored ? other : kept;
        }
        draw(picture, mirrored, kept, row, column, shown);
    }

    void CellPainter::paint_known(
        const CellSums &sums,
        const Fit &fit,
        uint32_t row,
        uint32_t column,
        Limits limits,
        float price,
        Cell *shown,
        uint32_t columns,
        uint32_t rows,
        PairSet &known
    )
    {
        const Picture wanted = best(sums, fit);
        if (shown->drawn())
        {
            if (same(*shown, wanted))
            {
                return;
            }
            const Picture now = picture_of(sums, *shown);
            if (limits.byte > 0.0F &&
                good_enough(sums, now, wanted, limits, now.shape == BLANK ? DRAWN_FLAT : DRAWN_SHAPE))
            {
                return;
            }
        }
        const auto cell_of = [](const Picture &picture, bool mirrored)
        {
            const Code one = picture.fore_code;
            const Code other = picture.back_code;
            const int shape = static_cast<int>(picture.shape);
            return mirrored ? make_cell(complement(shape), other, one) : make_cell(shape, one, other);
        };
        Cell cell = cell_of(wanted, false);
        if (wanted.shape != BLANK && !known.has(cell))
        {
            const Cell mirrored = cell_of(wanted, true);
            if (m_tools.rules.mirrored[wanted.shape] == 0 && known.has(mirrored))
            {
                cell = mirrored;
            }
            else if (price > 0.0F)
            {
                float least = static_cast<float>(wanted.error) + price;
                const auto consider = [&](const Picture &picture, const Cell &as)
                {
                    if (static_cast<float>(picture.error) < least)
                    {
                        least = static_cast<float>(picture.error);
                        cell = as;
                    }
                };
                const Picture plain = flat(sums);
                consider(plain, cell_of(plain, false));
                const uint32_t above = std::min(row, NEAR_ROWS);
                const uint32_t below = std::min(rows - 1 - row, NEAR_ROWS);
                const uint32_t left = std::min(column, NEAR_COLUMNS);
                const uint32_t right = std::min(columns - 1 - column, NEAR_COLUMNS);
                const Cell *line = shown - (static_cast<size_t>(above) * columns) - left;
                for (uint32_t y = 0; y <= above + below; y++, line += columns)
                {
                    for (uint32_t x = 0; x <= left + right; x++)
                    {
                        if (line[x].drawn() && line[x].shape != BLANK)
                        {
                            consider(picture_of(sums, line[x]), line[x]);
                        }
                    }
                }
            }
        }
        if (cell == *shown)
        {
            return;
        }
        m_writer.move(row, column);
        const Code fore = cell.fore;
        m_writer.colors(
            cell.shape == BLANK || m_writer.fore() == fore ? std::nullopt : std::optional(fore),
            m_writer.back() == cell.back ? std::nullopt : std::optional<Code>(cell.back)
        );
        m_writer.put(static_cast<int>(cell.shape));
        *shown = cell;
        if (cell.shape != BLANK)
        {
            known.add(cell);
        }
    }
} // namespace blocks
