#include "src/output/palette/fit.h"

#include "src/output/palette/palette.h"
#include "src/output/palette/sample.h"
#include "src/output/parallel.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/cielab.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace palette
{
    namespace
    {
        constexpr int SPLIT_PASSES = 2;
        // A point moves when its cells' mean is further away than this, squared dE.
        constexpr float MOVES = 1.0f;
        // The points that take the place of two others in one step, and the most a palette grows by.
        constexpr int SWAPS = 2;
        constexpr size_t GROWTH = 32;
        // What a swap has to gain for each unit it loses, or points would wander for nothing.
        constexpr double SWAP_GAIN = 1.5;

        // The sum of weighted colors.
        struct Moments
        {
            double weight = 0.0;
            std::array<double, 3> sum{};

            void add(Lab color, double amount) noexcept
            {
                weight += amount;
                sum[0] += amount * static_cast<double>(color.L);
                sum[1] += amount * static_cast<double>(color.a);
                sum[2] += amount * static_cast<double>(color.b);
            }
            [[nodiscard]] Moments without(const Moments &part) const noexcept
            {
                return { .weight = weight - part.weight,
                         .sum = { sum[0] - part.sum[0], sum[1] - part.sum[1], sum[2] - part.sum[2] } };
            }
            // How much of the squares' sum the mean explains.
            [[nodiscard]] double explained() const noexcept
            {
                return ((sum[0] * sum[0]) + (sum[1] * sum[1]) + (sum[2] * sum[2])) / weight;
            }
            [[nodiscard]] Lab mean() const noexcept
            {
                return { static_cast<float>(sum[0] / weight), static_cast<float>(sum[1] / weight),
                         static_cast<float>(sum[2] / weight) };
            }
        };

        constexpr size_t AXES = 3;

        // Cells that will share a point: a range that holds the same ones in each axis' order.
        struct Group
        {
            size_t begin = 0;
            size_t end = 0;
            Moments moments;
            double variance = 0.0; // times the weight
        };

        // Wu's rule: cut the worst group at the plane across an axis that leaves the least variance.
        class Splitter
        {
          public:
            Splitter(const Cells &cells, platform::ThreadPool *pool)
                : m_cells(cells), m_right(cells.size()), m_moved(cells.size())
            {
                const std::array<const std::vector<float> *, AXES> values = { &cells.L, &cells.a, &cells.b };
                output::detail::for_ranges(
                    pool, AXES, 1,
                    [&](size_t begin, size_t end, size_t /*slot*/)
                    {
                        for (size_t axis = begin; axis < end; axis++)
                        {
                            m_orders[axis] = sorted(*values[axis]);
                        }
                    }
                );
            }

            std::vector<Lab> split(size_t count)
            {
                std::vector<Group> groups;
                groups.reserve(count);
                groups.push_back(group(m_orders[0], 0, m_cells.size()));
                while (groups.size() < count)
                {
                    const auto worst = std::ranges::max_element(groups, {}, &Group::variance);
                    if (worst->variance <= 0.0)
                    {
                        break;
                    }
                    const auto [left, right] = cut(*worst);
                    *worst = left;
                    groups.push_back(right);
                }
                std::vector<Lab> points(groups.size());
                std::ranges::transform(groups, points.begin(), [](const Group &group) { return group.moments.mean(); });
                return points;
            }

          private:
            using Order = std::vector<uint32_t>;

            static constexpr uint32_t SIGN = 1u << 31u;
            static Order sorted(const std::vector<float> &values)
            {
                // The value's bits above the index, which sorts faster than pairs of both. Colors are
                // never -0, which would come before 0.
                std::vector<uint64_t> keys(values.size());
                for (size_t i = 0; i < keys.size(); i++)
                {
                    const auto bits = std::bit_cast<uint32_t>(values[i]);
                    const uint32_t ordered = (bits & SIGN) != 0 ? ~bits : bits | SIGN;
                    keys[i] = (uint64_t{ ordered } << 32u) | i;
                }
                std::ranges::sort(keys);
                Order order(keys.size());
                std::ranges::transform(keys, order.begin(), [](uint64_t key) { return static_cast<uint32_t>(key); });
                return order;
            }

            [[nodiscard]] Group group(const Order &order, size_t begin, size_t end) const
            {
                Group made{ .begin = begin, .end = end };
                double squares = 0.0;
                for (size_t i = begin; i < end; i++)
                {
                    const Lab color = m_cells[order[i]];
                    const auto weight = static_cast<double>(m_cells.weight[order[i]]);
                    made.moments.add(color, weight);
                    squares += weight * static_cast<double>(squared_distance(color, {}));
                }
                // The difference of two large sums leaves a little even for a single cell.
                made.variance = end - begin < 2 ? 0.0 : squares - made.moments.explained();
                return made;
            }

            std::pair<Group, Group> cut(const Group &whole)
            {
                double best = -1.0;
                size_t best_axis = 0;
                size_t middle = whole.begin;
                for (size_t axis = 0; axis < AXES; axis++)
                {
                    const Order &order = m_orders[axis];
                    Moments left;
                    for (size_t i = whole.begin; i + 1 < whole.end; i++)
                    {
                        left.add(m_cells[order[i]], static_cast<double>(m_cells.weight[order[i]]));
                        const double explained = left.explained() + whole.moments.without(left).explained();
                        if (explained > best)
                        {
                            best = explained;
                            best_axis = axis;
                            middle = i + 1;
                        }
                    }
                }
                const Order &along = m_orders[best_axis];
                for (size_t i = whole.begin; i < whole.end; i++)
                {
                    m_right[along[i]] = static_cast<uint8_t>(i >= middle);
                }
                for (size_t axis = 0; axis < AXES; axis++)
                {
                    if (axis != best_axis)
                    {
                        divide(m_orders[axis], whole.begin, whole.end);
                    }
                }
                return { group(along, whole.begin, middle), group(along, middle, whole.end) };
            }

            // Moves the right part's cells behind the left one's. Both stay sorted.
            void divide(Order &order, size_t begin, size_t end)
            {
                size_t left = begin;
                size_t moved = 0;
                for (size_t i = begin; i < end; i++)
                {
                    const uint32_t cell = order[i];
                    const size_t right = m_right[cell];
                    order[left] = cell;
                    m_moved[moved] = cell;
                    left += 1 - right;
                    moved += right;
                }
                std::copy_n(m_moved.begin(), moved, order.begin() + static_cast<std::ptrdiff_t>(left));
            }

            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            const Cells &m_cells;
            std::array<Order, AXES> m_orders;
            std::vector<uint8_t> m_right; // of each cell, whether it is in the right part
            Order m_moved;
        };

        // The nearest point of each cell, and the squared distances to it and to the second.
        struct Nearest
        {
            std::vector<int32_t> point;
            std::vector<float> distance;
            std::vector<float> second;
        };

        // Fixed, so that the results do not depend on the threads.
        constexpr size_t BLOCK = 512;

        void assign_block(const Cells &cells, const std::vector<Lab> &points, size_t begin, Nearest &nearest) noexcept
        {
            const size_t count = std::min(BLOCK, cells.size() - begin);
            const float *L = cells.L.data() + begin;
            const float *a = cells.a.data() + begin;
            const float *b = cells.b.data() + begin;
            std::array<int32_t, BLOCK> point{};
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init): filled below
            std::array<float, BLOCK> distance;
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init): filled below
            std::array<float, BLOCK> second;
            distance.fill(std::numeric_limits<float>::max());
            second.fill(std::numeric_limits<float>::max());
            for (size_t j = 0; j < points.size(); j++)
            {
                const Lab at = points[j];
                const auto index = static_cast<int32_t>(j);
                // Selections instead of branches let the compiler use vectors.
                for (size_t i = 0; i < count; i++)
                {
                    const float dL = L[i] - at.L;
                    const float da = a[i] - at.a;
                    const float db = b[i] - at.b;
                    const float d = (dL * dL) + (da * da) + (db * db);
                    const bool closer = d < distance[i];
                    const float other = closer ? distance[i] : d;
                    second[i] = other < second[i] ? other : second[i];
                    point[i] = closer ? index : point[i];
                    distance[i] = closer ? d : distance[i];
                }
            }
            std::copy_n(point.data(), count, nearest.point.data() + begin);
            std::copy_n(distance.data(), count, nearest.distance.data() + begin);
            std::copy_n(second.data(), count, nearest.second.data() + begin);
        }

        Nearest assign(const Cells &cells, const std::vector<Lab> &points, platform::ThreadPool *pool)
        {
            Nearest nearest{ .point = std::vector<int32_t>(cells.size()),
                             .distance = std::vector<float>(cells.size()),
                             .second = std::vector<float>(cells.size()) };
            output::detail::for_ranges(
                pool, (cells.size() + BLOCK - 1) / BLOCK, 1,
                [&](size_t begin, size_t end, size_t /*slot*/)
                {
                    for (size_t block = begin; block < end; block++)
                    {
                        assign_block(cells, points, block * BLOCK, nearest);
                    }
                }
            );
            return nearest;
        }

        // Lloyd's k-means.
        void refine(const Cells &cells, std::vector<Lab> &points, int passes, platform::ThreadPool *pool)
        {
            for (int pass = 0; pass < passes; pass++)
            {
                const Nearest nearest = assign(cells, points, pool);
                std::vector<Moments> moments(points.size());
                for (size_t i = 0; i < cells.size(); i++)
                {
                    moments[static_cast<size_t>(nearest.point[i])].add(cells[i], static_cast<double>(cells.weight[i]));
                }
                for (size_t j = 0; j < points.size(); j++)
                {
                    if (moments[j].weight > 0)
                    {
                        points[j] = moments[j].mean();
                    }
                }
            }
        }

        // One step of a Follower. Errors are sums of squared distances times weights.
        class Step
        {
          public:
            Step(const Cells &cells, std::vector<Lab> &points, platform::ThreadPool *pool)
                : m_cells(cells), m_points(points), m_nearest(assign(cells, points, pool)), m_error(points.size()),
                  m_missed(points.size()), m_changed(points.size())
            {
                std::vector<Moments> moments(points.size());
                for (size_t i = 0; i < cells.size(); i++)
                {
                    const auto j = static_cast<size_t>(m_nearest.point[i]);
                    const auto weight = static_cast<double>(cells.weight[i]);
                    moments[j].add(cells[i], weight);
                    m_error[j] += weight * static_cast<double>(m_nearest.distance[i]);
                    m_missed[j] += weight * static_cast<double>(m_nearest.second[i] - m_nearest.distance[i]);
                }
                for (size_t j = 0; j < points.size(); j++)
                {
                    if (moments[j].weight > 0 && squared_distance(moments[j].mean(), points[j]) > MOVES)
                    {
                        points[j] = moments[j].mean();
                    }
                }
            }

            void grow(size_t count)
            {
                const size_t added = std::min(GROWTH, count - m_points.size());
                for (size_t i = 0; i < added; i++)
                {
                    const std::optional<size_t> worst = take(m_error, std::ranges::greater{});
                    if (!worst || m_error[*worst] <= 0)
                    {
                        return;
                    }
                    if (const auto halves = halve(*worst, 0.0))
                    {
                        m_points[*worst] = halves->first;
                        m_points.push_back(halves->second);
                    }
                }
            }

            // Drops the points whose cells lose the least by going to their second nearest.
            void shrink(size_t count)
            {
                std::vector<size_t> order(m_points.size());
                std::iota(order.begin(), order.end(), size_t{ 0 });
                std::ranges::stable_sort(order, std::ranges::greater{}, [this](size_t j) { return m_missed[j]; });
                order.resize(count);
                std::ranges::sort(order);
                std::vector<Lab> kept(count);
                std::ranges::transform(order, kept.begin(), [this](size_t j) { return m_points[j]; });
                m_points = std::move(kept);
            }

            // Gives the points nobody would miss to the cells that are shown worst.
            void swap()
            {
                for (int i = 0; i < SWAPS; i++)
                {
                    const std::optional<size_t> worst = take(m_error, std::ranges::greater{});
                    if (!worst)
                    {
                        return;
                    }
                    const std::optional<size_t> useless = find(m_missed, std::ranges::less{});
                    if (!useless)
                    {
                        return;
                    }
                    if (const auto halves = halve(*worst, SWAP_GAIN * m_missed[*useless]))
                    {
                        m_changed[*useless] = true;
                        m_points[*worst] = halves->first;
                        m_points[*useless] = halves->second;
                    }
                }
            }

          private:
            // The unchanged point whose value comes first.
            template <class Order>
            [[nodiscard]] std::optional<size_t> find(const std::vector<double> &values, Order before) const
            {
                std::optional<size_t> found;
                for (size_t j = 0; j < values.size(); j++)
                {
                    if (!m_changed[j] && (!found || before(values[j], values[*found])))
                    {
                        found = j;
                    }
                }
                return found;
            }
            template <class Order>
            [[nodiscard]] std::optional<size_t> take(const std::vector<double> &values, Order before)
            {
                const std::optional<size_t> found = find(values, before);
                if (found)
                {
                    m_changed[*found] = true;
                }
                return found;
            }

            // Two points for the cells of one, if they show them better by at least `gain`.
            [[nodiscard]] std::optional<std::pair<Lab, Lab>> halve(size_t point, double gain) const
            {
                Cells members;
                for (size_t i = 0; i < m_cells.size(); i++)
                {
                    if (static_cast<size_t>(m_nearest.point[i]) == point)
                    {
                        members.add(m_cells[i], m_cells.weight[i]);
                    }
                }
                if (members.size() < 2)
                {
                    return std::nullopt;
                }
                std::vector<Lab> halves = Splitter(members, nullptr).split(2);
                if (halves.size() < 2)
                {
                    return std::nullopt;
                }
                refine(members, halves, SPLIT_PASSES, nullptr);
                double error = 0.0;
                for (size_t i = 0; i < members.size(); i++)
                {
                    error +=
                        static_cast<double>(members.weight[i]) *
                        static_cast<double>(
                            std::min(squared_distance(members[i], halves[0]), squared_distance(members[i], halves[1]))
                        );
                }
                if (m_error[point] - error < gain)
                {
                    return std::nullopt;
                }
                return std::pair{ halves[0], halves[1] };
            }

            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            const Cells &m_cells;
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            std::vector<Lab> &m_points;
            Nearest m_nearest;
            std::vector<double> m_error;  // of each point's cells
            std::vector<double> m_missed; // what the picture would lose without it
            std::vector<bool> m_changed;
        };
    } // namespace

    std::vector<Lab> fit(const Cells &cells, size_t count, int passes, platform::ThreadPool *pool)
    {
        std::vector<Lab> points = Splitter(cells, pool).split(count);
        refine(cells, points, passes, pool);
        return points;
    }

    void Follower::step(const Cells &cells, size_t count, int passes, platform::ThreadPool *pool)
    {
        if (cells.size() == 0)
        {
            m_points.resize(std::min(m_points.size(), count));
            return;
        }
        if (m_points.empty())
        {
            m_points = fit(cells, count, passes, pool);
            return;
        }
        Step step(cells, m_points, pool);
        if (m_points.size() < count)
        {
            step.grow(count);
        }
        else if (m_points.size() > count)
        {
            step.shrink(count);
        }
        else
        {
            step.swap();
        }
    }
} // namespace palette
