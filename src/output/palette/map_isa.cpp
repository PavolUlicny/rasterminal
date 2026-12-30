#include "src/output/palette/candidates.h"
#include "src/output/palette/map.h"
#include "src/output/palette/palette.h"
#include "src/output/palette/pixel.h"
#include "src/output/palette/sample.h"
#include "src/render/image.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/output/palette/map_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/simd/begin.h"

// Integers only: the colors must not depend on the level.
namespace palette::HWY_NAMESPACE
{
    namespace
    {
        using Cell = Candidates::Cell;

        // Costs stay in here, so that sums and a slot number below them fit into 16 bits.
        constexpr int LEAST_COST = -6000;
        constexpr int MOST_COST = 8000;

        constexpr uint32_t NO_PIXEL = 0xFFFFFFFFu;

        // Stands for a neighbor that is not there.
        constexpr uint32_t NO_COLOR = 255;
        static_assert(MAX_COLORS <= NO_COLOR);

        constexpr uint32_t four_times(uint32_t color) noexcept
        {
            return color * 0x01010101u;
        }

        // What a pixel's color has to consider besides the pixel.
        struct Neighbors
        {
            uint32_t left;  // the color four times
            uint32_t above; // the color
            int16_t price;
        };

#if HWY_MAX_BYTES >= 16
        namespace hn = hwy::HWY_NAMESPACE;

        // The cheapest of the cell's colors, or the left neighbor's while that saves more than it
        // costs. The first of equal ones wins.
        HWY_INLINE uint8_t choose(const Cell &cell, uint32_t pixel, Neighbors near)
        {
            const hn::FixedTag<int16_t, Candidates::COUNT> d;
            const hn::Repartition<uint32_t, decltype(d)> d32;
            // half_codes of red and blue in the low and the high half of each pair, then of green.
            const auto both = hn::Set(d32, pixel & 0x070007u);
            const auto codes = hn::BitCast(d, both);
            const auto middle = hn::Set(d, static_cast<int16_t>(Candidates::CELL_CODES - 1));
            const auto half = hn::Sub(hn::Add(codes, codes), middle);
            constexpr bool LITTLE = std::endian::native == std::endian::little;
            const auto r = hn::Broadcast < LITTLE ? 0 : 1 > (half);
            const auto b = hn::Broadcast < LITTLE ? 1 : 0 > (half);
            const auto g = hn::Set(d, static_cast<int16_t>(Candidates::half_codes(green(pixel))));
            const auto index = hn::LoadU(d, cell.index.data());
            auto cost = hn::Add(hn::LoadU(d, cell.base.data()), hn::Mul(hn::LoadU(d, cell.red.data()), r));
            cost = hn::Add(cost, hn::Mul(hn::LoadU(d, cell.green.data()), g));
            cost = hn::Add(cost, hn::Mul(hn::LoadU(d, cell.blue.data()), b));
            const auto price = hn::Set(d, near.price);
            const auto same_above = hn::Eq(index, hn::Set(d, static_cast<int16_t>(near.above)));
            cost = hn::Sub(cost, hn::IfThenElseZero(same_above, price));
            cost = hn::Min(hn::Max(cost, hn::Set(d, LEAST_COST)), hn::Set(d, MOST_COST));

            const auto slots = hn::Or(hn::ShiftLeft<2>(cost), hn::Iota(d, 0));
            auto least = hn::Min(slots, hn::Reverse2(d, slots));
            least = hn::Min(least, hn::Reverse4(d, least));
            const auto dear = hn::Gt(cost, hn::Add(hn::ShiftRight<2>(least), price));

            // Each pixel waits for the color of the one before it, so the comparison with that stays out
            // of the vectors: the way there and back would take longer than all of the above.
            const hn::Rebind<int8_t, decltype(d)> d8;
            const hn::Repartition<uint32_t, decltype(d8)> whole;
            const uint32_t too_dear = hn::GetLane(hn::BitCast(whole, hn::DemoteTo(d8, hn::VecFromMask(d, dear))));
            uint32_t colors = 0;
            std::memcpy(&colors, cell.color.data(), sizeof colors);
            const uint32_t differs = (colors ^ near.left) | too_dear;
            // Not 0 when a byte is.
            const uint32_t stays = (differs - 0x01010101u) & ~differs & 0x80808080u;
            const uint32_t best = cell.color[static_cast<size_t>(hn::GetLane(least)) % Candidates::COUNT];
            // Not a branch, which textures make unpredictable.
            const uint32_t mask = 0u - static_cast<uint32_t>(stays != 0);
            return static_cast<uint8_t>(best ^ ((best ^ near.left) & mask));
        }
#else
        HWY_INLINE uint8_t choose(const Cell &cell, uint32_t pixel, Neighbors near)
        {
            const int r = Candidates::half_codes(red(pixel));
            const int g = Candidates::half_codes(green(pixel));
            const int b = Candidates::half_codes(blue(pixel));
            std::array<int, Candidates::COUNT> cost{};
            size_t best = 0;
            for (size_t k = 0; k < cost.size(); k++)
            {
                const int plain = cell.base[k] + (cell.red[k] * r) + (cell.green[k] * g) + (cell.blue[k] * b);
                cost[k] = std::clamp(plain - (cell.color[k] == near.above ? near.price : 0), LEAST_COST, MOST_COST);
                best = cost[k] < cost[best] ? k : best;
            }
            for (size_t k = 0; k < cost.size(); k++)
            {
                if (cell.color[k] == (near.left & 0xFFu) && cost[k] <= cost[best] + near.price)
                {
                    return cell.color[k];
                }
            }
            return cell.color[best];
        }
#endif

        // The part of a row that is not background, from the area's left edge.
        struct Span
        {
            size_t begin;
            size_t end;
        };

        class Rows
        {
          public:
            Rows(const detail::MapJob &job, Candidates &candidates, Mapper::Scratch &scratch)
                : m_job(job), m_candidates(candidates), m_scratch(scratch),
                  m_background(candidates.palette().background)
            {
            }

            void map()
            {
                const size_t width = m_job.area.width;
                find_span();
                m_scratch.smooth.assign(width, 0);
                m_scratch.changes.assign(width, 0);
                if (m_span.begin < m_span.end)
                {
                    copy_green();
                }
                for (uint32_t r = 0; r < m_job.area.height; r++)
                {
                    uint8_t *to = m_job.to + (r * width);
                    uint8_t *second = m_job.second == nullptr ? nullptr : m_job.second + (r * width);
                    for (uint8_t *row : { to, second })
                    {
                        if (row != nullptr) // color 0 is the background's
                        {
                            std::memset(row, 0, m_span.begin);
                            std::memset(row + m_span.end, 0, width - m_span.end);
                        }
                    }
                    if (m_span.begin < m_span.end)
                    {
                        map_row(r, to, second);
                    }
                }
            }

          private:
            [[nodiscard]] const uint8_t *pixels(uint32_t r) const
            {
                return m_job.picture.row(m_job.area.y + r) + (size_t{ m_job.area.x } * 4);
            }

            void find_span()
            {
                const size_t width = m_job.area.width;
                m_span = { .begin = 0, .end = width };
                if (!m_background)
                {
                    return;
                }
                const OtherPixels others(*m_background);
                m_span = { .begin = width, .end = 0 };
                for (uint32_t r = 0; r < m_job.area.height; r++)
                {
                    const uint8_t *row = pixels(r);
                    m_span.begin = others.first(row, 0, m_span.begin);
                    m_span.end = others.last(row, m_span.end, width);
                }
                m_span.end = std::max(m_span.begin, m_span.end);
            }

            // Rows of the green codes from two above the area to two below, repeated at the picture's edge.
            void copy_green()
            {
                const size_t width = m_job.area.width;
                const size_t rows = size_t{ m_job.area.height } + 4;
                m_scratch.green.resize(rows * width);
                for (size_t r = 0; r < rows; r++)
                {
                    const size_t y =
                        std::min<size_t>(std::max<size_t>(m_job.area.y + r, 2) - 2, size_t{ m_job.picture.height } - 1);
                    const uint8_t *from = m_job.picture.row(static_cast<uint32_t>(y)) + (size_t{ m_job.area.x } * 4);
                    uint8_t *codes = m_scratch.green.data() + (r * width);
                    for (size_t x = m_span.begin; x < m_span.end; x++)
                    {
                        codes[x] = from[(x * 4) + 1];
                    }
                }
            }

            // Two pixels at each side of the span are not smooth, which is the background's edge or
            // the area's.
            void find_smooth(uint32_t r)
            {
                const size_t width = m_job.area.width;
                const uint8_t *HWY_RESTRICT row = m_scratch.green.data() + ((size_t{ r } + 2) * width);
                const uint8_t *HWY_RESTRICT above = row - (2 * width);
                const uint8_t *HWY_RESTRICT below = row + (2 * width);
                uint8_t *HWY_RESTRICT smooth = m_scratch.smooth.data();
                size_t x = m_span.begin + 2;
#if HWY_MAX_BYTES >= 16
                const hn::FixedTag<uint8_t, 16> d;
                const auto range = hn::Set(d, static_cast<uint8_t>(SMOOTH_RANGE));
                for (; x + 2 + hn::MaxLanes(d) <= m_span.end; x += hn::MaxLanes(d))
                {
                    const auto middle = hn::LoadU(d, row + x);
                    const auto left = hn::LoadU(d, row + x - 2);
                    const auto right = hn::LoadU(d, row + x + 2);
                    const auto up = hn::LoadU(d, above + x);
                    const auto down = hn::LoadU(d, below + x);
                    const auto low = hn::Min(middle, hn::Min(hn::Min(left, right), hn::Min(up, down)));
                    const auto high = hn::Max(middle, hn::Max(hn::Max(left, right), hn::Max(up, down)));
                    hn::StoreU(hn::VecFromMask(d, hn::Le(hn::Sub(high, low), range)), d, smooth + x);
                }
#endif
                for (; x + 2 < m_span.end; x++)
                {
                    const auto [low, high] = std::minmax({ row[x], row[x - 2], row[x + 2], above[x], below[x] });
                    smooth[x] = static_cast<uint32_t>(high - low) <= SMOOTH_RANGE ? 255 : 0;
                }
            }

            // Where the color can differ from the left neighbor's.
            void find_changes(const uint8_t *HWY_RESTRICT from, const uint8_t *HWY_RESTRICT above)
            {
                const uint8_t *HWY_RESTRICT smooth = m_scratch.smooth.data();
                uint8_t *HWY_RESTRICT changes = m_scratch.changes.data();
                const uint8_t noisy = m_job.noise == nullptr ? 0 : 255;
                for (size_t x = m_span.begin + 1; x < m_span.end; x++)
                {
                    const bool other = pixel_at(from, x) != pixel_at(from, x - 1);
                    const uint32_t flags = (other ? 255u : 0u) | (uint32_t{ smooth[x] } ^ smooth[x - 1]);
                    changes[x] = static_cast<uint8_t>(flags | (uint32_t{ smooth[x] } & noisy));
                }
                if (above == nullptr)
                {
                    return;
                }
                for (size_t x = m_span.begin + 1; x < m_span.end; x++)
                {
                    changes[x] |= static_cast<uint8_t>((above[x] != above[x - 1] ? 255u : 0u) & (smooth[x] ^ 255u));
                }
            }

            [[nodiscard]] Pair pair_for(uint32_t pixel)
            {
                Mapper::KnownPair &known = m_scratch.pairs[(pixel * 0x9E3779B1u) >> 20u];
                if (known.pixel != pixel || known.generation != m_candidates.generation())
                {
                    known = { .pixel = pixel,
                              .generation = m_candidates.generation(),
                              .pair = m_candidates.pair_for(pixel, m_scratch.spare) };
                }
                return known.pair;
            }

            // The colors of one pixel in the row and in the second one.
            struct Colors
            {
                uint8_t color;
                uint8_t second;
            };

            // Of a pixel in a smooth area.
            [[nodiscard]] Colors mixed(uint32_t pixel, size_t x, uint32_t y)
            {
                const Pair pair = pair_for(pixel);
                if (m_job.noise != nullptr)
                {
                    const uint8_t *noise = m_job.noise + (size_t{ y % detail::NOISE_SIDE } * detail::NOISE_SIDE);
                    const uint8_t limit = noise[(m_job.area.x + x) % detail::NOISE_SIDE];
                    const uint8_t color = pair.share > limit ? pair.second : pair.first;
                    return { .color = color, .second = color };
                }
                // Even rows take the second color from a share of a quarter on, odd ones from three
                // quarters.
                const auto turn = [&pair](bool odd)
                { return pair.share > (odd ? 191 : 64) ? pair.second : pair.first; };
                return { .color = turn(m_job.second == nullptr && y % 2 != 0), .second = turn(true) };
            }

            // The place of the first byte with its high bit set, which it clears.
            static size_t take_first(uint64_t &flags) noexcept
            {
                if constexpr (std::endian::native == std::endian::little)
                {
                    const auto place = static_cast<size_t>(std::countr_zero(flags)) / 8;
                    flags &= flags - 1;
                    return place;
                }
                const auto place = static_cast<size_t>(std::countl_zero(flags)) / 8;
                flags &= ~(uint64_t{ 0x80 } << (56 - (8 * place)));
                return place;
            }

            void map_row(uint32_t r, uint8_t *to, uint8_t *second)
            {
                const uint8_t *const from = pixels(r);
                const uint8_t *const above = r == 0 ? nullptr : to - m_job.area.width;
                const uint32_t y = m_job.area.y + r;
                find_smooth(r);
                find_changes(from, above);
                m_scratch.changes[m_span.begin] = 255;

                const Candidates::Lookup candidates(m_candidates);
                const uint8_t *const smooth = m_scratch.smooth.data();
                const uint8_t *const changes = m_scratch.changes.data();
                const uint32_t background = m_background.value_or(NO_PIXEL);
                const int16_t price = m_job.run_price;
                Colors last{ .color = 0, .second = 0 };
                uint32_t left = four_times(NO_COLOR);
                const auto next = [&](size_t x) HWY_ATTR
                {
                    const uint32_t pixel = pixel_at(from, x);
                    if (pixel == background)
                    {
                        last = { .color = 0, .second = 0 };
                    }
                    else if (smooth[x] != 0)
                    {
                        last = mixed(pixel, x, y);
                    }
                    else
                    {
                        const Neighbors near{ .left = left,
                                              .above = above == nullptr ? NO_COLOR : above[x],
                                              .price = price };
                        last.color = choose(candidates.at(pixel, m_scratch.spare), pixel, near);
                        last.second = last.color;
                    }
                    left = four_times(last.color);
                };
                constexpr size_t STEP = 8;
                constexpr int DENSE = 5;
                constexpr uint64_t HIGH_BITS = 0x8080808080808080u;
                // The color goes to all pixels up to the next change, and up to a step further.
                const auto fill = [&](size_t x)
                {
                    std::memset(to + x, last.color, STEP);
                    if (second != nullptr)
                    {
                        std::memset(second + x, last.second, STEP);
                    }
                };
                size_t x = m_span.begin;
                for (; x + (2 * STEP) <= m_span.end; x += STEP)
                {
                    uint64_t flags = 0;
                    std::memcpy(&flags, changes + x, STEP);
                    flags &= HIGH_BITS;
                    // A pixel without a change gets the same color again, which costs less than an
                    // unpredictable number of rounds.
                    if (second == nullptr && std::popcount(flags) >= DENSE)
                    {
                        for (size_t k = x; k < x + STEP; k++)
                        {
                            next(k);
                            to[k] = last.color;
                        }
                        continue;
                    }
                    fill(x);
                    while (flags != 0)
                    {
                        const size_t place = x + take_first(flags);
                        next(place);
                        fill(place);
                    }
                }
                for (; x < m_span.end; x++)
                {
                    if (changes[x] != 0)
                    {
                        next(x);
                    }
                    to[x] = last.color;
                    if (second != nullptr)
                    {
                        second[x] = last.second;
                    }
                }
            }

            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            const detail::MapJob &m_job;
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            Candidates &m_candidates;
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            Mapper::Scratch &m_scratch;
            std::optional<uint32_t> m_background;
            Span m_span{};
        };

        void map_rows(const detail::MapJob &job, Candidates &candidates, Mapper::Scratch &scratch)
        {
            Rows(job, candidates, scratch).map();
        }
    } // namespace

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    detail::MapKernel level_map()
    {
        return &map_rows;
    }
} // namespace palette::HWY_NAMESPACE

#include "src/simd/end.h"

#if HWY_ONCE
namespace palette
{
    HWY_EXPORT(level_map);

    detail::MapKernel detail::dispatched_map()
    {
        return HWY_DYNAMIC_DISPATCH(level_map)();
    }
} // namespace palette
#endif
