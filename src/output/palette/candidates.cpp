#include "src/output/palette/candidates.h"

#include "src/output/palette/palette.h"
#include "src/output/palette/pixel.h"
#include "src/terminal/cielab.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace palette
{
    namespace
    {
        constexpr size_t CELLS = size_t{ 1 } << 15u;
        // Colors this much further from a cell's middle than the nearest one, in dE, are not nearest
        // to any pixel of it.
        constexpr float CELL_REACH = 7.0f;

        // Two colors further apart than this, or this different in lightness, show as a pattern.
        constexpr float PAIR_REACH = 2.5f;
        constexpr float PAIR_LIGHTNESS = 1.2f;
        constexpr float SAME = 1e-3f;
        // The noise of a pair, as a share of the distance between its colors.
        constexpr float PAIR_NOISE = 0.08f;
        // With more colors than this the four of a cell can miss the nearest to a pixel.
        constexpr size_t CROWDED = 128;

        // The matrix and the curve of cielab_from_linear.
        // NOLINTNEXTLINE(modernize-use-std-numbers)
        constexpr std::array<std::array<float, 3>, 3> XYZ = { { { 0.4339499f, 0.3762098f, 0.1898403f },
                                                                { 0.2126729f, 0.7151522f, 0.0721750f },
                                                                { 0.0177566f, 0.1094680f, 0.8727755f } } };
        constexpr float LINEAR_BELOW = 216.0f / 24389.0f;
        constexpr float LINEAR_SLOPE = 24389.0f / 27.0f / 116.0f;

        int16_t fixed(float cost, int16_t most) noexcept
        {
            const auto limit = static_cast<float>(most);
            return static_cast<int16_t>(
                std::lround(std::clamp(cost * static_cast<float>(Candidates::COST_SCALE), -limit, limit))
            );
        }

        // How far the cell's pixels are from its middle. The furthest is always a corner.
        float cell_radius(uint32_t pixel, Lab middle) noexcept
        {
            constexpr uint32_t LAST = Candidates::CELL_CODES - 1;
            constexpr uint32_t CHANNELS = 0x010101u;
            constexpr float ROUNDING = 1e-3f;
            float furthest = 0.0f;
            for (const uint32_t corner :
                 { 0x000000u, 0x000001u, 0x000100u, 0x000101u, 0x010000u, 0x010001u, 0x010100u, 0x010101u })
            {
                const uint32_t at = (pixel & ~(CHANNELS * LAST)) | (corner * LAST);
                furthest = std::max(furthest, squared_distance(lab_of_pixel(at), middle));
            }
            return std::sqrt(furthest) + ROUNDING;
        }

        float middle(uint32_t code) noexcept
        {
            constexpr auto HALF = static_cast<float>(Candidates::CELL_CODES - 1) / 2.0f;
            return static_cast<float>(code - (code % Candidates::CELL_CODES)) + HALF;
        }
    } // namespace

    Candidates::Candidates() : m_cells(CELLS) {}

    void Candidates::use(const Palette &palette)
    {
        if (m_ready != 0 && palette.colors == m_palette.colors && palette.background == m_palette.background)
        {
            return;
        }
        m_palette = palette;
        m_crowded = palette.colors.size() - palette.first() > CROWDED;
        m_ready += 2;
    }

    void Candidates::Near::insert(size_t index, float squared) noexcept
    {
        size_t at = std::min(count, COUNT - 1);
        while (at > 0 && distance[at - 1] > squared)
        {
            distance[at] = distance[at - 1];
            color[at] = color[at - 1];
            at--;
        }
        distance[at] = squared;
        color[at] = index;
        count = std::min(count + 1, COUNT);
    }

    Candidates::Near Candidates::nearest(const Distances &distances, float beyond) noexcept
    {
        const float reach = std::sqrt(distances.least) + beyond;
        float limit = reach * reach;
        Near near;
        for (size_t i = 0; i < distances.count; i++)
        {
            if (distances.squared[i] < limit)
            {
                near.insert(distances.color[i], distances.squared[i]);
                limit = near.count == COUNT ? near.distance[COUNT - 1] : limit;
            }
        }
        return near;
    }

    Candidates::Near Candidates::nearest_close(Lab color, const ColorSet &close) const noexcept
    {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init): filled below
        Distances distances;
        size_t count = 0;
        float least = std::numeric_limits<float>::max();
        for (size_t word = 0; word < close.size(); word++)
        {
            for (uint64_t bits = close[word]; bits != 0; bits &= bits - 1)
            {
                const size_t j = (word * 64) + static_cast<size_t>(std::countr_zero(bits));
                const float squared = squared_distance(m_palette.lab[j], color);
                distances.squared[count] = squared;
                distances.color[count] = static_cast<uint8_t>(j);
                least = std::min(least, squared);
                count++;
            }
        }
        distances.count = count;
        distances.least = least;
        return nearest(distances, PAIR_REACH);
    }

    const Candidates::Cell &Candidates::fill(Cell &cell, uint32_t pixel, Cell &spare) noexcept
    {
        uint32_t state = cell.state.load(std::memory_order_relaxed);
        if (state < m_ready - 1 && cell.state.compare_exchange_strong(state, m_ready - 1, std::memory_order_relaxed))
        {
            compute(cell, pixel);
            cell.state.store(m_ready, std::memory_order_release);
            return cell;
        }
        if (cell.state.load(std::memory_order_acquire) == m_ready)
        {
            return cell;
        }
        compute(spare, pixel);
        return spare;
    }

    // The difference of two squared distances is linear in CIELAB. Its slope along each code follows
    // from the derivative of the way from codes to CIELAB in the middle of the cell.
    void Candidates::compute(Cell &cell, uint32_t pixel) const noexcept
    {
        const std::array<LinearLight, 3> light = { linear_light_at(middle(red(pixel))),
                                                   linear_light_at(middle(green(pixel))),
                                                   linear_light_at(middle(blue(pixel))) };
        std::array<float, 3> curve{};
        for (size_t i = 0; i < 3; i++)
        {
            const float value =
                (XYZ[i][0] * light[0].value) + (XYZ[i][1] * light[1].value) + (XYZ[i][2] * light[2].value);
            const float root = std::cbrt(value);
            curve[i] = value > LINEAR_BELOW ? 1.0f / (3.0f * root * root) : LINEAR_SLOPE;
        }
        const Lab color = cielab_from_linear(light[0].value, light[1].value, light[2].value);
        const size_t skipped = m_palette.first();
        const size_t count = m_palette.colors.size() - skipped;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init): filled below
        Distances distances;
        distances.count = count;
        distances.least = std::numeric_limits<float>::max();
        for (size_t i = 0; i < count; i++)
        {
            distances.squared[i] = squared_distance(m_palette.lab[skipped + i], color);
            distances.color[i] = static_cast<uint8_t>(skipped + i);
        }
        // A loop of its own, so that the compiler uses vectors for the one above.
        for (size_t i = 0; i < count; i++)
        {
            distances.least = std::min(distances.least, distances.squared[i]);
        }
        const Near near = nearest(distances, CELL_REACH);
        if (m_crowded)
        {
            // Seen from a pixel, its nearest color can be a radius further away than the middle's, and
            // any color a radius nearer.
            const float reach = std::sqrt(near.distance[0]) + PAIR_REACH + (2.0f * cell_radius(pixel, color));
            cell.close = {};
            for (size_t i = 0; i < count; i++)
            {
                const size_t j = skipped + i;
                cell.close[j / 64] |= uint64_t{ distances.squared[i] < reach * reach } << (j % 64);
            }
        }
        const Lab first = m_palette.lab[near.color[0]];
        for (size_t k = 0; k < COUNT; k++)
        {
            const size_t index = near.color[k < near.count ? k : 0];
            cell.color[k] = static_cast<uint8_t>(index);
            cell.index[k] = static_cast<int16_t>(index);
            if (k >= near.count)
            {
                cell.base[k] = MOST_BASE;
                cell.red[k] = cell.green[k] = cell.blue[k] = 0;
                continue;
            }
            cell.base[k] = fixed(near.distance[k] - near.distance[0], MOST_BASE);
            const Lab other = m_palette.lab[index];
            const float L = 2.0f * (first.L - other.L);
            const float a = 2.0f * (first.a - other.a);
            const float b = 2.0f * (first.b - other.b);
            const std::array<float, 3> along = { 500.0f * a * curve[0],
                                                 ((116.0f * L) - (500.0f * a) + (200.0f * b)) * curve[1],
                                                 -200.0f * b * curve[2] };
            const auto slope = [&](size_t channel)
            {
                const float whole =
                    (along[0] * XYZ[0][channel]) + (along[1] * XYZ[1][channel]) + (along[2] * XYZ[2][channel]);
                return fixed(whole * light[channel].slope * 0.5f, MOST_SLOPE);
            };
            cell.red[k] = slope(0);
            cell.green[k] = slope(1);
            cell.blue[k] = slope(2);
        }
    }

    Pair Candidates::pair_for(uint32_t pixel, Cell &spare) noexcept
    {
        const Lab color = lab_of_pixel(pixel);
        const LabColors &colors = m_palette.lab;
        const Lookup cells(*this);
        const Cell &cell = cells.at(pixel, spare);
        Near near;
        if (m_crowded)
        {
            near = nearest_close(color, cell.close);
        }
        else
        {
            for (size_t k = 0; k < COUNT; k++)
            {
                if (k == 0 || cell.base[k] < MOST_BASE)
                {
                    near.insert(cell.color[k], squared_distance(colors[cell.color[k]], color));
                }
            }
        }
        Pair pair{ .first = static_cast<uint8_t>(near.color[0]), .second = static_cast<uint8_t>(near.color[0]) };
        float best = std::sqrt(near.distance[0]);
        for (size_t i = 0; i < near.count; i++)
        {
            for (size_t j = i + 1; j < near.count; j++)
            {
                size_t from = near.color[i];
                size_t to = near.color[j];
                const Lab start = colors[from];
                const Lab way = { colors[to].L - start.L, colors[to].a - start.a, colors[to].b - start.b };
                const float length = squared_distance(colors[to], start);
                if (length > PAIR_REACH * PAIR_REACH || length < SAME * SAME || std::fabs(way.L) > PAIR_LIGHTNESS)
                {
                    continue;
                }
                float share =
                    (((color.L - start.L) * way.L) + ((color.a - start.a) * way.a) + ((color.b - start.b) * way.b)) /
                    length;
                if (share <= 0.0f || share >= 1.0f)
                {
                    continue;
                }
                const Lab mixed = { start.L + (share * way.L), start.a + (share * way.a), start.b + (share * way.b) };
                const float cost = std::sqrt(squared_distance(mixed, color)) + (PAIR_NOISE * std::sqrt(length));
                if (cost < best)
                {
                    best = cost;
                    // In a fixed order, so that neighbors with the same two do not swap turns.
                    if (from > to)
                    {
                        std::swap(from, to);
                        share = 1.0f - share;
                    }
                    pair = { .first = static_cast<uint8_t>(from),
                             .second = static_cast<uint8_t>(to),
                             .share = static_cast<uint8_t>(share * 255.0f) };
                }
            }
        }
        return pair;
    }
} // namespace palette
