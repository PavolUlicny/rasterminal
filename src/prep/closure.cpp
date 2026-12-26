#include "src/prep/closure.h"

#include "src/math/bounds.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numbers>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace prep
{
    namespace
    {
        using scene::NONE;

        // The reach within which border points become one, as a share of the mesh's diagonal.
        constexpr double SEAM = 1e-5;
        // The share of the surface that closing its holes may take.
        constexpr double LIDS = 0.05;

        // Triangles use the edge `uses` times more often from `from` to `to` than back.
        struct Edge
        {
            uint32_t from = 0;
            uint32_t to = 0;
            uint32_t uses = 0;
        };

        // The edges among `count` directed ones, `edge(i)` over `points` points, that do not cancel out.
        // Those are the borders: each neighbor of a closed surface runs along their common edge the other
        // way.
        template <class EdgeAt> std::vector<Edge> border_of(size_t count, size_t points, const EdgeAt &edge)
        {
            struct Use
            {
                uint32_t to = 0; // the higher of the edge's points
                int32_t net = 0;
            };
            std::vector<size_t> first(points + 1, 0);
            for (size_t i = 0; i < count; ++i)
            {
                const Edge e = edge(i);
                if (e.from != e.to)
                {
                    ++first[size_t{ std::min(e.from, e.to) } + 1];
                }
            }
            std::partial_sum(first.begin(), first.end(), first.begin());
            std::vector<Use> uses(first[points]);
            std::vector<size_t> next(first.begin(), first.end() - 1);
            for (size_t i = 0; i < count; ++i)
            {
                const Edge e = edge(i);
                if (e.from != e.to)
                {
                    const auto net = static_cast<int32_t>(e.uses);
                    uses[next[std::min(e.from, e.to)]++] = { std::max(e.from, e.to), e.from < e.to ? net : -net };
                }
            }
            std::vector<Edge> out;
            for (size_t p = 0; p < points; ++p)
            {
                const std::span<Use> mine = std::span(uses).subspan(first[p], first[p + 1] - first[p]);
                std::ranges::sort(mine, {}, &Use::to);
                for (size_t i = 0; i < mine.size();)
                {
                    const uint32_t to = mine[i].to;
                    int32_t net = 0;
                    for (; i < mine.size() && mine[i].to == to; ++i)
                    {
                        net += mine[i].net;
                    }
                    const auto from = static_cast<uint32_t>(p);
                    if (net != 0)
                    {
                        out.push_back({ net > 0 ? from : to, net > 0 ? to : from, static_cast<uint32_t>(std::abs(net)) }
                        );
                    }
                }
            }
            return out;
        }

        // Disjoint sets of points.
        class Sets
        {
          public:
            explicit Sets(size_t count) : m_parent(count)
            {
                std::iota(m_parent.begin(), m_parent.end(), uint32_t{ 0 });
            }

            uint32_t find(uint32_t i)
            {
                while (m_parent[i] != i)
                {
                    m_parent[i] = m_parent[m_parent[i]];
                    i = m_parent[i];
                }
                return i;
            }

            void unite(uint32_t a, uint32_t b)
            {
                a = find(a);
                b = find(b);
                m_parent[std::max(a, b)] = std::min(a, b);
            }

          private:
            std::vector<uint32_t> m_parent;
        };

        // Unites the points closer than `reach`: those in the same cell of a grid that fine or in cells that
        // touch, which takes in some up to 3.5 times as far apart.
        Sets seams(std::span<const dvec3> points, const dvec3 &corner, double reach)
        {
            // At most 1 / SEAM cells along an axis, so a cell and its neighbors fit 21 bits each.
            constexpr uint64_t ROW = uint64_t{ 1 } << 21U;
            constexpr uint64_t LAYER = ROW * ROW;
            std::vector<std::pair<uint64_t, uint32_t>> cells(points.size());
            for (size_t i = 0; i < points.size(); ++i)
            {
                const dvec3 at = (points[i] - corner) * (1.0 / reach);
                const auto index = [](double v) { return static_cast<uint64_t>(std::max(v, 0.0)) + 1; };
                cells[i] = { index(at.x) + (index(at.y) * ROW) + (index(at.z) * LAYER), static_cast<uint32_t>(i) };
            }
            std::ranges::sort(cells);
            Sets sets(points.size());
            for (size_t i = 1; i < cells.size(); ++i)
            {
                if (cells[i].first - cells[i - 1].first <= 1)
                {
                    sets.unite(cells[i].second, cells[i - 1].second);
                }
            }
            // The other neighbors in cell order, the middle one of each row of three. The cells are sorted, so
            // each row only moves on.
            for (const uint64_t row : { ROW, LAYER - ROW, LAYER, LAYER + ROW })
            {
                size_t next = 0;
                for (size_t i = 0; i < cells.size(); ++i)
                {
                    // The points of one cell are united already.
                    if (i > 0 && cells[i].first == cells[i - 1].first)
                    {
                        continue;
                    }
                    const uint64_t middle = cells[i].first + row;
                    while (next < cells.size() && cells[next].first + 1 < middle)
                    {
                        ++next;
                    }
                    for (size_t j = next; j < cells.size() && cells[j].first <= middle + 1; ++j)
                    {
                        sets.unite(cells[i].second, cells[j].second);
                    }
                }
            }
            return sets;
        }

        // The area of the triangles from the center of each connected border to its edges. They add up by
        // size, not direction, or the two rims of a tube that a slit connects would cancel out.
        double lid_area(std::span<const Edge> border, std::span<const dvec3> points)
        {
            Sets loops(points.size());
            for (const Edge &e : border)
            {
                loops.unite(e.from, e.to);
            }
            std::vector<dvec3> center(points.size());
            std::vector<double> count(points.size(), 0.0);
            for (const Edge &e : border)
            {
                const uint32_t loop = loops.find(e.from);
                center[loop] = center[loop] + points[e.from];
                count[loop] += 1.0;
            }
            double area = 0.0;
            for (const Edge &e : border)
            {
                const uint32_t loop = loops.find(e.from);
                const dvec3 middle = center[loop] * (1.0 / count[loop]);
                area += length(cross(points[e.from] - middle, points[e.to] - middle)) * 0.5 * e.uses;
            }
            return area;
        }
    } // namespace

    Closure
    closure_of(std::span<const vec3> positions, std::span<const uint32_t> welded, std::span<const uint32_t> triangles)
    {
        const auto at = [&](size_t corner) { return to_dvec3(positions[triangles[corner]]); };
        dbox box;
        for (size_t c = 0; c < triangles.size(); ++c)
        {
            box.extend(at(c));
        }
        // Twice the area and six times the volume, about the center to lose fewer digits.
        const dvec3 middle = box.center();
        double area = 0.0;
        double volume = 0.0;
        for (size_t c = 0; c < triangles.size(); c += 3)
        {
            const dvec3 a = at(c) - middle;
            const dvec3 b = at(c + 1) - middle;
            const dvec3 d = at(c + 2) - middle;
            const dvec3 normal = cross(b - a, d - a);
            area += length(normal);
            volume += dot(a, normal);
        }
        if (!(area > 0.0))
        {
            return Closure::Open;
        }
        const Closure closed = volume < 0.0 ? Closure::InsideOut : Closure::Closed;

        std::vector<Edge> border = border_of(
            triangles.size(), positions.size(),
            [&](size_t i) { return Edge{ welded[triangles[i]], welded[triangles[i % 3 == 2 ? i - 2 : i + 1]], 1 }; }
        );
        if (border.empty())
        {
            return closed;
        }
        std::vector<uint32_t> local(positions.size(), NONE);
        std::vector<dvec3> points;
        for (Edge &e : border)
        {
            for (uint32_t *end : { &e.from, &e.to })
            {
                if (local[*end] == NONE)
                {
                    local[*end] = static_cast<uint32_t>(points.size());
                    points.push_back(to_dvec3(positions[*end]));
                }
                *end = local[*end];
            }
        }
        const double reach = SEAM * 2.0 * box.radius();
        Sets merged = seams(points, box.min, reach);
        // The boxes around points that became one, and per point the box of those it stands for.
        std::vector<dbox> spread;
        std::vector<uint32_t> spread_of(points.size(), NONE);
        for (uint32_t i = 0; i < points.size(); ++i)
        {
            const uint32_t kept = merged.find(i);
            if (kept == i)
            {
                continue;
            }
            if (spread_of[kept] == NONE)
            {
                spread_of[kept] = static_cast<uint32_t>(spread.size());
                spread.emplace_back().extend(points[kept]);
            }
            spread[spread_of[kept]].extend(points[i]);
        }
        // A whole border can chain into one point, as when a stray triangle makes the mesh look large. The
        // disc around what became one point stands for the holes that vanished with it.
        const double hidden = std::accumulate(
            spread.begin(), spread.end(), 0.0,
            [](double sum, const dbox &b) { return sum + (std::numbers::pi * b.radius() * b.radius()); }
        );
        border = border_of(
            border.size(), points.size(),
            [&](size_t i) { return Edge{ merged.find(border[i].from), merged.find(border[i].to), border[i].uses }; }
        );
        return lid_area(border, points) + hidden < LIDS * 0.5 * area ? closed : Closure::Open;
    }
} // namespace prep
