#include "src/output/blocks/area_search.h"

#include "src/output/blocks/block_glyphs.h"
#include "src/output/blocks/cell_colors.h"
#include "src/output/blocks/cell_fit.h"
#include "src/output/blocks/cell_painter.h"
#include "src/output/blocks/cell_writer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace blocks
{
    namespace
    {
        // In bytes: setting one color and two, with what a lone cell saves by using colors that are set.
        struct ColorPrice
        {
            float one;
            float two;
            float two_alone;
        };
        constexpr ColorPrice TRUECOLOR_PRICE = { .one = 19.0F, .two = 42.0F, .two_alone = 20.0F };
        constexpr ColorPrice FIXED_PRICE = { .one = 10.0F, .two = 22.0F, .two_alone = 12.0F };

        constexpr float WAY = 5.0F;            // to an area
        constexpr float WAY_ALONE = 1.5F;      // to a cell, which is often the next one
        constexpr float NEXT_ROW = 7.0F;       // within an area
        constexpr float CHARACTER = 3.5F;      // against 1 for a blank
        constexpr float ERASED_ROW = 4.0F;     // whatever its length
        constexpr float SWAP = 6.0F;           // of the two colors
        constexpr int32_t CHARACTER_COST = 24; // squared error a character has to save

        // An error of so many bytes is not worth looking for anything better.
        constexpr float KEPT_WELL = 6.0F;
        constexpr float FLAT_WELL = 16.0F;
        constexpr float WHOLE_WELL = 20.0F;

        // Squared error, for a cell of which nothing is known.
        constexpr float NEVER = 1e30F;

        constexpr size_t FIRST_QUADRANT = 11;
        constexpr int32_t QUADRANT_SAMPLES = 8;

        Channels rounded_mean(const int32_t (&sum)[3], int32_t count)
        {
            const auto divided = [count](int32_t channel)
            { return static_cast<int16_t>((channel + (count / 2)) / count); };
            return { divided(sum[0]), divided(sum[1]), divided(sum[2]), 0 };
        }

        // The error of `count` samples with these sums in one color.
        int32_t flat_error(int32_t square, const int32_t (&sum)[3], int32_t count, const Channels &color)
        {
            const int32_t product = (color[0] * sum[0]) + (color[1] * sum[1]) + (color[2] * sum[2]);
            return square + ((count * dot(color, color)) - (2 * product));
        }
    } // namespace

    // How well each cell already shows the image.
    void AreaSearch::look_at_screen()
    {
        const auto off = [this](const Channels &mean, const Channels &color)
        {
            const Channels nearest = m_tools.codes.indexed() ? m_tools.codes.channels(m_tools.codes.code(mean)) : mean;
            return farthest(nearest, color);
        };
        for_cells(
            { .columns = m_tile.columns, .rows = m_tile.rows },
            [&](size_t cell, size_t place)
            {
                if (!m_tile.shown[place].drawn())
                {
                    m_kept[cell] = NEVER;
                    m_off[cell] = std::numeric_limits<int32_t>::max();
                    return;
                }
                const CellSums &sums = m_tile.sums[cell];
                const Cell shown = m_tile.shown[place].plain();
                const Regions regions(sums, shown.shape);
                const Channels fore = m_tools.codes.channels(shown.fore);
                const Channels back = m_tools.codes.channels(shown.back);
                m_kept[cell] = static_cast<float>(regions.error(sums, fore, back));
                m_off[cell] = off(regions.back(), back);
                if (shown.shape != BLANK)
                {
                    m_off[cell] = std::max(m_off[cell], off(regions.fore(), fore));
                }
            }
        );
    }

    void AreaSearch::search(const Tile &tile, Limits limits)
    {
        m_tile = tile;
        m_limits = limits;
        look_at_screen();
        solve({ .columns = tile.columns, .rows = tile.rows });
    }

    AreaSearch::Total AreaSearch::total(const Block &block) const
    {
        Total total;
        for_cells(
            block,
            [&](size_t cell, size_t place)
            {
                const CellSums &sums = m_tile.sums[cell];
                total.square += sums.square;
                total.color[0] += sums.total[0];
                total.color[1] += sums.total[1];
                total.color[2] += sums.total[2];
                total.kept += m_kept[cell];
                total.off = std::max(total.off, m_off[cell]);
                total.age = std::min<uint32_t>(total.age, m_tile.seen[place].age);
            }
        );
        return total;
    }

    // Two colors for a block: the means of its quadrants on either side of the middle, along the
    // direction in which they differ most.
    AreaSearch::Halves AreaSearch::split(const Block &block, const Total &total, const Channels &mean)
    {
        const size_t count = size_t{ block.cells() } * QUADRANTS;
        size_t next = 0;
        for_cells(
            block,
            [&](size_t cell, size_t)
            {
                const std::array<Channels, SHAPES> &shapes = m_tile.sums[cell].fore;
                for (size_t quadrant = 0; quadrant < QUADRANTS; quadrant++, next++)
                {
                    for (size_t channel = 0; channel < 3; channel++)
                    {
                        m_apart[channel][next] = static_cast<int16_t>(
                            shapes[FIRST_QUADRANT + quadrant][channel] - (QUADRANT_SAMPLES * mean[channel])
                        );
                    }
                }
            }
        );

        // At most 2040 squared for each of 512 quadrants, which 31 bits just hold.
        const auto product = [&](size_t a, size_t b)
        {
            int32_t sum = 0;
            for (size_t i = 0; i < count; i++)
            {
                sum += m_apart[a][i] * m_apart[b][i];
            }
            return sum;
        };
        const std::array<int32_t, 3> spread = { product(0, 0), product(1, 1), product(2, 2) };
        const auto widest = static_cast<size_t>(std::ranges::max_element(spread) - spread.begin());
        std::array<int32_t, 3> axis = { product(widest, 0), product(widest, 1), product(widest, 2) };
        // Down to 16 bits, so that the way along it fits 32.
        const int spare = std::max(0, std::bit_width(static_cast<uint32_t>(spread[widest])) - 16);
        std::ranges::transform(
            axis, axis.begin(), [spare](int32_t channel) { return channel >> spare; } // NOLINT(hicpp-signed-bitwise)
        );

        int32_t fore_count = 0;
        int32_t fore[3] = {};
        for (size_t i = 0; i < count; i++)
        {
            const int32_t along = (m_apart[0][i] * axis[0]) + (m_apart[1][i] * axis[1]) + (m_apart[2][i] * axis[2]);
            const int32_t chosen = along > 0 ? 1 : 0;
            fore_count += chosen;
            fore[0] += chosen * m_apart[0][i];
            fore[1] += chosen * m_apart[1][i];
            fore[2] += chosen * m_apart[2][i];
        }
        const int32_t back_count = static_cast<int32_t>(count) - fore_count;
        if (fore_count == 0 || back_count == 0)
        {
            return { .fore = mean, .back = mean };
        }
        int32_t back[3];
        for (size_t channel = 0; channel < 3; channel++)
        {
            fore[channel] += fore_count * QUADRANT_SAMPLES * mean[channel];
            back[channel] = total.color[channel] - fore[channel];
        }
        return { .fore = rounded_mean(fore, fore_count * QUADRANT_SAMPLES),
                 .back = rounded_mean(back, back_count * QUADRANT_SAMPLES) };
    }

    // The shape of every cell in the two colors. A character shows either the first as the foreground or,
    // with the colors swapped, the other, so the choice is a path between the two with a price on swaps.
    AreaSearch::Fitted AreaSearch::fit_shapes(const Block &block, const Pair &colors, float price)
    {
        for (uint32_t row = 0; row < block.rows; row++)
        {
            const CellSums *sums = &m_tile.sums[(static_cast<size_t>(block.row + row) * m_tile.columns) + block.column];
            const size_t to = static_cast<size_t>(row) * block.columns;
            m_tools.kernels.match(
                sums, block.columns, m_tools.rules, colors, CHARACTER_COST, &m_matches[0][to], &m_matches[1][to]
            );
        }
        const float swap = SWAP * price;
        std::array<float, 2> cost{};
        for (size_t i = 0; i < block.cells(); i++)
        {
            const std::array<float, 2> before = cost;
            for (size_t way = 0; way < 2; way++)
            {
                const Match &match = m_matches[way][i];
                m_swaps[way][i] = before[1 - way] + swap < before[way];
                cost[way] = std::min(before[way], before[1 - way] + swap) + static_cast<float>(match.error) +
                            (price * (match.shape == BLANK ? 1.0F : CHARACTER));
            }
        }
        size_t way = cost[1] < cost[0] ? 1 : 0;
        Fitted fitted{ .cost = cost[way] };
        for (size_t i = block.cells(); i-- > 0;)
        {
            const Match &match = m_matches[way][i];
            fitted.error += match.error;
            m_tried[i] = static_cast<uint8_t>(way == 1 ? complement(match.shape) : match.shape);
            way = m_swaps[way][i] ? 1 - way : way;
        }
        return fitted;
    }

    // Fits every cell's shape to the colors and then the colors to the shapes, twice.
    void AreaSearch::try_two_colors(const Block &block, const Total &total, Halves colors, float price, Choice &best)
    {
        const ColorPrice &setting = m_tools.codes.indexed() ? FIXED_PRICE : TRUECOLOR_PRICE;
        const bool alone = block.cells() == 1;
        const float around = (alone ? setting.two_alone + WAY_ALONE : setting.two + WAY) +
                             (NEXT_ROW * static_cast<float>(block.rows - 1));
        const auto samples = static_cast<int32_t>(block.cells() * SAMPLES);
        struct
        {
            Code fore = UNKNOWN;
            Code back = UNKNOWN;
        } last;
        for (int pass = 0; pass < 2; pass++)
        {
            const Code fore = m_tools.codes.code(colors.fore);
            const Code back = m_tools.codes.code(colors.back);
            if (fore == back || (fore == last.fore && back == last.back))
            {
                return;
            }
            last = { .fore = fore, .back = back };
            const Fitted fitted = fit_shapes(
                block, { .fore = m_tools.codes.channels(fore), .back = m_tools.codes.channels(back) }, price
            );
            if (const float cost = fitted.cost + (price * around); cost < best.cost)
            {
                best = { .area = { .kind = Area::Kind::TwoColors,
                                   .columns = static_cast<uint8_t>(block.columns),
                                   .rows = static_cast<uint8_t>(block.rows),
                                   .fore = fore,
                                   .back = back },
                         .cost = cost,
                         .error = static_cast<float>(fitted.error) };
                m_chosen = m_tried;
            }

            int32_t fore_sum[3] = {};
            int32_t fore_count = 0;
            size_t next = 0;
            for_cells(
                block,
                [&](size_t cell, size_t)
                {
                    const uint32_t shape = m_tried[next++];
                    const Regions regions(m_tile.sums[cell], shape % MIRROR);
                    const bool mirrored = shape >= MIRROR;
                    const Channels &sum = mirrored ? regions.back_sum : regions.fore_sum;
                    fore_count += mirrored ? regions.back_count : regions.fore_count;
                    for (size_t channel = 0; channel < 3; channel++)
                    {
                        fore_sum[channel] += sum[channel];
                    }
                }
            );
            if (fore_count == 0 || fore_count == samples)
            {
                return;
            }
            int32_t back_sum[3];
            for (size_t channel = 0; channel < 3; channel++)
            {
                back_sum[channel] = total.color[channel] - fore_sum[channel];
            }
            colors = { .fore = rounded_mean(fore_sum, fore_count),
                       .back = rounded_mean(back_sum, samples - fore_count) };
        }
    }

    // Finds the cheapest way to draw the block, stores it and returns its cost: error and priced bytes.
    // NOLINTNEXTLINE(misc-no-recursion) halving ends at one cell, 7 levels down at most.
    float AreaSearch::solve(Block block)
    {
        const Total sum = total(block);
        const float still = still_share(sum.age);
        const float price = m_limits.byte * still;
        const Area nothing{ .kind = Area::Kind::None,
                            .columns = static_cast<uint8_t>(block.columns),
                            .rows = static_cast<uint8_t>(block.rows) };
        Choice best{ .area = nothing, .cost = NEVER, .error = sum.kept };
        if (static_cast<float>(sum.off) <= static_cast<float>(m_limits.off) * still)
        {
            best.cost = sum.kept;
            if (sum.kept <= price * KEPT_WELL)
            {
                store(block, best.area);
                return best.cost;
            }
        }

        const auto samples = static_cast<int32_t>(block.cells() * SAMPLES);
        const Channels average = rounded_mean(sum.color, samples);
        const Code code = m_tools.codes.code(average);
        const auto flat = static_cast<float>(flat_error(sum.square, sum.color, samples, m_tools.codes.channels(code)));
        const float row_bytes =
            m_erases && block.columns >= LEAST_ERASED ? ERASED_ROW : static_cast<float>(block.columns);
        const float setting = m_tools.codes.indexed() ? FIXED_PRICE.one : TRUECOLOR_PRICE.one;
        const auto rows = static_cast<float>(block.rows);
        const float bytes =
            setting + (block.cells() > 1 ? WAY : WAY_ALONE) + (row_bytes * rows) + (NEXT_ROW * (rows - 1.0F));
        if (const float cost = flat + (price * bytes); cost < best.cost)
        {
            best = { .area = nothing, .cost = cost, .error = flat };
            best.area.kind = Area::Kind::Flat;
            best.area.fore = best.area.back = code;
        }
        if (flat > price * FLAT_WELL)
        {
            try_two_colors(block, sum, split(block, sum, average), price, best);
        }
        // Drawing what is no better than the screen would only repeat itself, however far off that is.
        const auto store_best = [&]
        {
            if (sum.kept <= best.error)
            {
                best = { .area = nothing, .cost = sum.kept, .error = sum.kept };
            }
            store(block, best.area);
            return best.cost;
        };
        if (block.cells() == 1 || best.error <= price * WHOLE_WELL)
        {
            return store_best();
        }

        // Stored before the halves, which use the same memory and replace it where they are cheaper.
        const std::array<uint8_t, MOST_CELLS> shapes = m_chosen;
        Block first = block;
        Block second = block;
        if (block.rows > 1 && block.columns <= 2 * block.rows)
        {
            first.rows = block.rows / 2;
            second.row += first.rows;
            second.rows -= first.rows;
        }
        else
        {
            first.columns = block.columns / 2;
            second.column += first.columns;
            second.columns -= first.columns;
        }
        const float halves = solve(first) + solve(second);
        if (halves < best.cost)
        {
            return halves;
        }
        m_chosen = shapes;
        return store_best();
    }

    void AreaSearch::store(const Block &block, const Area &area)
    {
        if (area.kind == Area::Kind::TwoColors)
        {
            size_t next = 0;
            for_cells(block, [&](size_t, size_t place) { m_tile.shapes[place] = m_chosen[next++]; });
        }
        for_cells(block, [&](size_t, size_t place) { m_tile.areas[place] = Area{}; });
        m_tile.areas[(static_cast<size_t>(block.row) * m_tile.stride) + block.column] = area;
    }
} // namespace blocks
