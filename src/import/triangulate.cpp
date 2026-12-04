#include "src/import/triangulate.h"

#include "src/math/linalg.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

// Orientation signs must be exact (see CMakeLists.txt): keep /fp:fast's reassociation and
// contraction out of this file.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace importer
{
    namespace
    {
        constexpr uint32_t NONE = UINT32_MAX;

        // At or below this many corners an ear test scans the remaining ring instead of the
        // k-d tree.
        constexpr size_t kTreeCorners = 64;

        constexpr uint32_t kLeafCorners = 8;

        // A spike tip whose turn is within this many float roundings of its coordinates counts
        // as flat: positions arrive as floats, so a smaller turn is rounding, not shape. Without
        // it a zero-width spike in a plane that is not axis-aligned bends into a sliver that
        // crosses itself, and the search admits an ear across the fold. Corners on a straight
        // edge keep the exact test: on a densely sampled curve every turn is that small, and
        // clipping them unchecked would add up the slivers.
        constexpr double kFlatTolerance = 4.0 / 16777216.0;

        // The sine of the sharpest turn a reflex spike tip may make and still count as flat
        // (under a degree). Rounding bends spikes a few hundred roundings long far less, and a
        // notch that sharp closes almost no area.
        constexpr double kThinReflexTip = 1.0 / 64.0;

        // Bounds the ear search: one unit per ear test, k-d node or candidate corner. A valid
        // polygon of n corners usually needs at most about sqrt(n) per corner (a long sliver ear
        // crosses that many k-d cells; a random star of 2^20 corners uses 0.9 sqrt(n)), a
        // self-intersecting one about n, and a fuzzed file can hold one face with millions of
        // corners. Past the budget the remaining corners are clipped in ring order, which still
        // gives corners - 2 triangles but no longer covers the polygon exactly.
        constexpr double kBudgetPerCorner = 64.0;
        constexpr double kBudgetPerRootCorner = 2.0;

        // A comb turned 45 degrees needs about n / 6 per corner: the axis-aligned k-d boxes
        // around its sparse diagonal tooth ends overlap every long ear along a tooth. So the
        // budget is at least n^2 up to this many units, about 25 ms, which keeps such combs
        // exact up to about 5000 corners. Above it this term adds at most its square root, 2048
        // units, per corner, about what a face of a million corners gets anyway.
        constexpr double kQuadraticBudget = 4194304.0;

        // Failed ear tests in a row, after a clip, before the search looks back at the corners
        // beside the clip. Walking on past a clip keeps convex outlines from fanning around
        // one corner; looking back finds the ear a clip opens in spirals, where the rest of
        // the ring may hold none for a long way.
        constexpr size_t kLookBack = 8;

        struct NewellNormal
        {
            double x = 0.0;
            double y = 0.0;
            double z = 0.0;
        };

        NewellNormal newell_normal(const vec3 *corners, size_t count) noexcept
        {
            NewellNormal normal;
            for (size_t i = 0; i < count; i++)
            {
                const vec3 &a = corners[i];
                const vec3 &b = corners[(i + 1) % count];
                normal.x += (static_cast<double>(a.y) - static_cast<double>(b.y)) *
                            (static_cast<double>(a.z) + static_cast<double>(b.z));
                normal.y += (static_cast<double>(a.z) - static_cast<double>(b.z)) *
                            (static_cast<double>(a.x) + static_cast<double>(b.x));
                normal.z += (static_cast<double>(a.x) - static_cast<double>(b.x)) *
                            (static_cast<double>(a.y) + static_cast<double>(b.y));
            }
            return normal;
        }

        struct Point2
        {
            double x = 0.0;
            double y = 0.0;
        };

        // Drops the normal's dominant axis and swaps the kept axes for a negative component,
        // so the projected polygon keeps the winding of the 3D one. The normal stays in double:
        // its components are products of coordinates, past float range above about 1e19.
        Point2 project(const vec3 &point, const NewellNormal &normal) noexcept
        {
            const auto px = static_cast<double>(point.x);
            const auto py = static_cast<double>(point.y);
            const auto pz = static_cast<double>(point.z);
            const double x = std::fabs(normal.x);
            const double y = std::fabs(normal.y);
            const double z = std::fabs(normal.z);
            if (x >= y && x >= z)
            {
                return normal.x >= 0.0 ? Point2{ py, pz } : Point2{ pz, py };
            }
            if (y >= z)
            {
                return normal.y >= 0.0 ? Point2{ pz, px } : Point2{ px, pz };
            }
            return normal.z >= 0.0 ? Point2{ px, py } : Point2{ py, px };
        }

        double cross(double ux, double uy, double vx, double vy) noexcept
        {
            return (ux * vy) - (uy * vx);
        }

        double dot(double ux, double uy, double vx, double vy) noexcept
        {
            return (ux * vx) + (uy * vy);
        }

        void emit_triangle(uint32_t a, uint32_t b, uint32_t c, std::vector<uint32_t> &out)
        {
            out.push_back(a);
            out.push_back(b);
            out.push_back(c);
        }

        void emit_fan(size_t count, std::vector<uint32_t> &out)
        {
            for (size_t k = 1; k + 1 < count; k++)
            {
                emit_triangle(0, static_cast<uint32_t>(k), static_cast<uint32_t>(k + 1), out);
            }
        }

        double length_sq(const vec3 &a, const vec3 &b) noexcept
        {
            const double x = static_cast<double>(b.x) - static_cast<double>(a.x);
            const double y = static_cast<double>(b.y) - static_cast<double>(a.y);
            const double z = static_cast<double>(b.z) - static_cast<double>(a.z);
            return (x * x) + (y * y) + (z * z);
        }

        void triangulate_quad(const vec3 *corners, const NewellNormal &normal, std::vector<uint32_t> &out)
        {
            Point2 projected[4];
            for (int i = 0; i < 4; i++)
            {
                projected[i] = project(corners[i], normal);
            }

            int reflex = -1;
            for (int i = 0; i < 4; i++)
            {
                const Point2 &a = projected[(i + 3) % 4];
                const Point2 &b = projected[i];
                const Point2 &c = projected[(i + 1) % 4];
                if (cross(b.x - a.x, b.y - a.y, c.x - b.x, c.y - b.y) < 0.0)
                {
                    reflex = i;
                    break;
                }
            }

            bool along_02 = true;
            if (reflex < 0)
            {
                // The shorter diagonal usually gives the less sliver-shaped pair of triangles.
                along_02 = length_sq(corners[0], corners[2]) < length_sq(corners[1], corners[3]);
            }
            else
            {
                along_02 = reflex == 0 || reflex == 2;
            }

            if (along_02)
            {
                emit_triangle(0, 1, 2, out);
                emit_triangle(0, 2, 3, out);
            }
            else
            {
                emit_triangle(0, 1, 3, out);
                emit_triangle(1, 2, 3, out);
            }
        }

        // Whether direction d lies strictly inside the angle swept counter-clockwise from s to
        // e. Opposite directions span a half-plane; equal ones span nothing (spike tips never
        // reach an ear test: they are clipped as flat).
        bool strictly_inside(double dx, double dy, double sx, double sy, double ex, double ey) noexcept
        {
            const double turn = cross(sx, sy, ex, ey);
            if (turn > 0.0)
            {
                return cross(sx, sy, dx, dy) > 0.0 && cross(dx, dy, ex, ey) > 0.0;
            }
            if (turn < 0.0)
            {
                return cross(sx, sy, dx, dy) > 0.0 || cross(dx, dy, ex, ey) > 0.0;
            }
            return dot(sx, sy, ex, ey) < 0.0 && cross(sx, sy, dx, dy) > 0.0;
        }

        bool starts_inside(double dx, double dy, double sx, double sy, double ex, double ey) noexcept
        {
            const bool along_start = cross(dx, dy, sx, sy) == 0.0 && dot(dx, dy, sx, sy) > 0.0;
            return along_start || strictly_inside(dx, dy, sx, sy, ex, ey);
        }
    } // namespace

    void PolygonTriangulator::triangulate(const vec3 *corners, size_t count, std::vector<uint32_t> &out)
    {
        if (count == 3)
        {
            emit_triangle(0, 1, 2, out);
            return;
        }

        const NewellNormal normal = newell_normal(corners, count);
        const double normal_sq = (normal.x * normal.x) + (normal.y * normal.y) + (normal.z * normal.z);
        // A face with no area fans. So can one whose coordinates differ so much in size that the
        // sum loses its small terms, such as 2^60 next to 2^-60: the large ones may cancel to a
        // zero normal. Such a face is left fanned, concave or not.
        if (!(normal_sq > 0.0) || !std::isfinite(normal_sq))
        {
            emit_fan(count, out);
            return;
        }

        if (count == 4)
        {
            triangulate_quad(corners, normal, out);
            return;
        }

        x_.resize(count);
        y_.resize(count);
        prev_.resize(count);
        next_.resize(count);
        for (size_t i = 0; i < count; i++)
        {
            const Point2 point = project(corners[i], normal);
            x_[i] = point.x;
            y_[i] = point.y;
            prev_[i] = static_cast<uint32_t>(i == 0 ? count - 1 : i - 1);
            next_[i] = static_cast<uint32_t>(i + 1 == count ? 0 : i + 1);
        }
        clipped_.assign(count, 0);
        remaining_ = count;
        work_ = 0;
        indexed_ = count > kTreeCorners;
        if (indexed_)
        {
            build_tree();
        }
        build_groups();
        out.reserve(out.size() + ((count - 2) * 3));

        flat_.clear();
        for (uint32_t i = 0; i < count; i++)
        {
            if (clippable_flat(i))
            {
                flat_.push_back(i);
            }
        }
        clip_flats(out);
        clip_polygon(out);
    }

    void PolygonTriangulator::build_groups()
    {
        const size_t count = x_.size();
        members_.resize(count);
        std::iota(members_.begin(), members_.end(), uint32_t{ 0 });
        std::sort(
            members_.begin(), members_.end(),
            [this](uint32_t a, uint32_t b)
            {
                if (x_[a] != x_[b])
                {
                    return x_[a] < x_[b];
                }
                if (y_[a] != y_[b])
                {
                    return y_[a] < y_[b];
                }
                return a < b;
            }
        );
        group_.resize(count);
        group_left_.clear();
        group_begin_.clear();
        for (size_t k = 0; k < count; k++)
        {
            const uint32_t corner = members_[k];
            if (k == 0 || x_[corner] != x_[members_[k - 1]] || y_[corner] != y_[members_[k - 1]])
            {
                group_begin_.push_back(static_cast<uint32_t>(k));
                group_left_.push_back(0);
            }
            group_[corner] = static_cast<uint32_t>(group_left_.size() - 1);
            group_left_.back()++;
        }
    }

    // Splits at the median of the longer side until a node holds at most kLeafCorners.
    void PolygonTriangulator::build_tree()
    {
        const size_t count = x_.size();
        order_.resize(count);
        std::iota(order_.begin(), order_.end(), uint32_t{ 0 });
        leaf_.resize(count);
        nodes_.clear();
        nodes_.push_back({ 0.0, 0.0, 0.0, 0.0, 0, static_cast<uint32_t>(count), NONE, NONE, NONE, 0 });
        stack_.clear();
        stack_.push_back(0);
        while (!stack_.empty())
        {
            const uint32_t index = stack_.back();
            stack_.pop_back();
            Node node = nodes_[index];
            node.min_x = node.max_x = x_[order_[node.begin]];
            node.min_y = node.max_y = y_[order_[node.begin]];
            for (uint32_t k = node.begin + 1; k < node.end; k++)
            {
                node.min_x = std::min(node.min_x, x_[order_[k]]);
                node.min_y = std::min(node.min_y, y_[order_[k]]);
                node.max_x = std::max(node.max_x, x_[order_[k]]);
                node.max_y = std::max(node.max_y, y_[order_[k]]);
            }
            node.alive = node.end - node.begin;
            if (node.alive <= kLeafCorners)
            {
                for (uint32_t k = node.begin; k < node.end; k++)
                {
                    leaf_[order_[k]] = index;
                }
                nodes_[index] = node;
                continue;
            }

            const std::vector<double> &axis = node.max_x - node.min_x >= node.max_y - node.min_y ? x_ : y_;
            const uint32_t middle = node.begin + (node.alive / 2);
            std::nth_element(
                order_.data() + node.begin, order_.data() + middle, order_.data() + node.end,
                [&axis](uint32_t a, uint32_t b) { return axis[a] != axis[b] ? axis[a] < axis[b] : a < b; }
            );
            node.left = static_cast<uint32_t>(nodes_.size());
            node.right = node.left + 1;
            nodes_[index] = node;
            nodes_.push_back({ 0.0, 0.0, 0.0, 0.0, node.begin, middle, NONE, NONE, index, 0 });
            nodes_.push_back({ 0.0, 0.0, 0.0, 0.0, middle, node.end, NONE, NONE, index, 0 });
            stack_.push_back(node.left);
            stack_.push_back(node.right);
        }
    }

    // A flat corner (no turn; see kFlatTolerance for spike tips) is safe to clip without an
    // ear test when its zero-area triangle leaves the outline's shape as it was: a duplicate of
    // a neighbour, the tip of a zero-width spike, or a corner on a straight edge. The last only
    // while no other corner shares its position: where an outline touches itself there, the
    // corner is the vertex the touching edges meet at, and clipping it leaves an edge running
    // through another corner, which can leave the polygon without an ear.
    bool PolygonTriangulator::clippable_flat(uint32_t corner) const
    {
        const uint32_t a = prev_[corner];
        const uint32_t c = next_[corner];
        const double turn = orient(a, corner, c);
        const double into = dot(x_[corner] - x_[a], y_[corner] - y_[a], x_[c] - x_[corner], y_[c] - y_[corner]);
        if (into > 0.0)
        {
            return turn == 0.0 && group_left_[group_[corner]] == 1;
        }
        // A spike tip or a duplicate: the outline turns back on itself, by more than 135
        // degrees, and its triangle is a sliver within rounding of the coordinates, so clipping
        // it costs no visible area even when rounding has folded it. The angle keeps out a
        // real corner whose edges are only a few roundings long, as far from the origin.
        if (turn == 0.0)
        {
            return true;
        }
        const double scale = std::max({ std::fabs(x_[a]), std::fabs(y_[a]), std::fabs(x_[corner]),
                                        std::fabs(y_[corner]), std::fabs(x_[c]), std::fabs(y_[c]) });
        const double before = std::hypot(x_[corner] - x_[a], y_[corner] - y_[a]);
        const double after = std::hypot(x_[c] - x_[corner], y_[c] - y_[corner]);
        const double size = std::fabs(turn);
        // A reflex tip's clip also covers the notch it closes, so it has to be thin as well.
        // Rounding bends a spike by about one rounding over its length, and a sharp turn
        // within the tolerance means edges only a few roundings long, which a real notch far
        // from the origin has too.
        // Known limits, all within a few roundings of the coordinates: a real notch thinner
        // than kThinReflexTip is filled, a folded spike tip sharper than it keeps the ear test
        // and can admit an ear across the fold, and a small convex tip is clipped even with a
        // corner inside its triangle. Accepted: requiring the spike to cross the edge next to
        // it instead fixed those cases, but on rounded zero-width spikes that overlap other
        // edges it covered about twice the area in thousands of cases where this rule stays
        // within half again.
        return size < -into && size <= kFlatTolerance * scale * (before + after) &&
               (turn > 0.0 || size <= kThinReflexTip * before * after);
    }

    void PolygonTriangulator::clip(uint32_t corner, std::vector<uint32_t> &out)
    {
        const uint32_t a = prev_[corner];
        const uint32_t c = next_[corner];
        emit_triangle(a, corner, c, out);
        next_[a] = c;
        prev_[c] = a;
        clipped_[corner] = 1;
        remaining_--;
        if (indexed_)
        {
            for (uint32_t node = leaf_[corner]; node != NONE; node = nodes_[node].parent)
            {
                nodes_[node].alive--;
            }
        }
        // The last corner left at a position may now be a straight-edge corner safe to clip.
        const uint32_t group = group_[corner];
        if (--group_left_[group] == 1)
        {
            for (uint32_t k = group_begin_[group]; group_[members_[k]] == group; k++)
            {
                if (clipped_[members_[k]] == 0)
                {
                    flat_.push_back(members_[k]);
                    break;
                }
            }
        }
    }

    void PolygonTriangulator::clip_flats(std::vector<uint32_t> &out)
    {
        while (!flat_.empty() && remaining_ > 3)
        {
            const uint32_t corner = flat_.back();
            flat_.pop_back();
            if (clipped_[corner] != 0 || !clippable_flat(corner))
            {
                continue;
            }
            const uint32_t a = prev_[corner];
            const uint32_t c = next_[corner];
            clip(corner, out);
            flat_.push_back(a);
            flat_.push_back(c);
        }
        flat_.clear();
    }

    // A clipped corner's next link still names the corner that followed it when it was
    // clipped, so the chain always reaches a remaining corner.
    uint32_t PolygonTriangulator::live(uint32_t corner) const
    {
        while (clipped_[corner] != 0)
        {
            corner = next_[corner];
        }
        return corner;
    }

    void PolygonTriangulator::clip_polygon(std::vector<uint32_t> &out)
    {
        const auto corners = static_cast<double>(x_.size());
        // Both sides stay 64-bit: a budget for millions of corners exceeds 2^32.
        const auto budget = static_cast<uint64_t>(std::max(
            corners * (kBudgetPerCorner + (kBudgetPerRootCorner * std::sqrt(corners))),
            std::min(corners * corners, kQuadraticBudget)
        ));
        uint32_t ear = live(0);
        uint32_t before = NONE;
        uint32_t after = NONE;
        size_t failures = 0;
        // Failed tests that count as a full lap. A valid polygon rarely runs a lap dry, but
        // self-intersecting input does again and again, so each dry lap halves the next.
        size_t lap = x_.size();
        while (remaining_ > 3)
        {
            if (work_ > budget)
            {
                while (remaining_ > 3)
                {
                    const uint32_t following = next_[ear];
                    clip(ear, out);
                    ear = following;
                }
                break;
            }

            uint32_t chosen = NONE;
            if (failures == kLookBack && before != NONE)
            {
                for (const uint32_t side : { live(before), live(after) })
                {
                    if (side != ear && is_ear(side))
                    {
                        chosen = side;
                        break;
                    }
                }
            }
            if (chosen == NONE && is_ear(ear))
            {
                chosen = ear;
            }
            else if (chosen == NONE && ++failures >= std::min(lap, remaining_))
            {
                lap = std::max(2 * kLookBack, std::min(lap, remaining_) / 2);
                // A lap found no ear (after a dry lap the next is shorter, so an ear may remain
                // unseen). In exact arithmetic a simple polygon always has one (any
                // triangulation has two triangles with two outline edges each), but the polygon
                // may intersect itself, or rounding may have hidden the ear. Clipping the corner
                // with the smallest triangle keeps the count at corners - 2 and emits the
                // smallest triangle on offer.
                // An outline that touches itself at a corner with its lobes crossed over, as
                // in a figure eight, also ends here: each pass through the shared position
                // pairs one lobe's edge with the other's, and the angles there block every
                // ear that touches it, so the fallback can cover area outside. Accepted:
                // telling the right pairing from the position alone fails once another edge
                // or a third pass touches it, and ruling those out would test every corner
                // against every edge.
                chosen = ear;
                double smallest = std::fabs(orient(prev_[ear], ear, next_[ear]));
                uint32_t candidate = next_[ear];
                for (size_t k = 1; k < remaining_; k++)
                {
                    work_++;
                    const double size = std::fabs(orient(prev_[candidate], candidate, next_[candidate]));
                    if (size < smallest)
                    {
                        smallest = size;
                        chosen = candidate;
                    }
                    candidate = next_[candidate];
                }
            }

            if (chosen == NONE)
            {
                ear = next_[ear];
                continue;
            }
            before = prev_[chosen];
            after = next_[chosen];
            clip(chosen, out);
            flat_.push_back(before);
            flat_.push_back(after);
            clip_flats(out);
            ear = next_[live(after)];
            failures = 0;
        }
        const uint32_t last = live(ear);
        emit_triangle(prev_[last], last, next_[last], out);
    }

    bool PolygonTriangulator::is_ear(uint32_t corner)
    {
        work_++;
        const uint32_t a = prev_[corner];
        const uint32_t c = next_[corner];
        if (!(orient(a, corner, c) > 0.0))
        {
            return false;
        }
        const double min_x = std::min({ x_[a], x_[corner], x_[c] });
        const double min_y = std::min({ y_[a], y_[corner], y_[c] });
        const double max_x = std::max({ x_[a], x_[corner], x_[c] });
        const double max_y = std::max({ y_[a], y_[corner], y_[c] });
        const auto blocked = [&](uint32_t p)
        {
            work_++;
            return p != a && p != corner && p != c && x_[p] >= min_x && x_[p] <= max_x && y_[p] >= min_y &&
                   y_[p] <= max_y && blocks(p, a, corner, c);
        };

        if (!indexed_)
        {
            for (uint32_t p = next_[c]; p != a; p = next_[p])
            {
                if (blocked(p))
                {
                    return false;
                }
            }
            return true;
        }

        stack_.clear();
        stack_.push_back(0);
        while (!stack_.empty())
        {
            const Node &node = nodes_[stack_.back()];
            stack_.pop_back();
            work_++;
            if (node.alive == 0 || node.max_x < min_x || node.min_x > max_x || node.max_y < min_y ||
                node.min_y > max_y || outside_edge(node, a, corner) || outside_edge(node, corner, c) ||
                outside_edge(node, c, a))
            {
                continue;
            }
            if (node.left == NONE)
            {
                for (uint32_t k = node.begin; k < node.end; k++)
                {
                    if (clipped_[order_[k]] == 0 && blocked(order_[k]))
                    {
                        return false;
                    }
                }
                continue;
            }
            stack_.push_back(node.left);
            stack_.push_back(node.right);
        }
        return true;
    }

    // Whether the node's box lies strictly on the outer side of the triangle edge u -> v, so
    // none of its corners can touch the triangle.
    bool PolygonTriangulator::outside_edge(const Node &node, uint32_t u, uint32_t v) const
    {
        const double ex = x_[v] - x_[u];
        const double ey = y_[v] - y_[u];
        const auto side = [&](double px, double py) { return cross(ex, ey, px - x_[u], py - y_[u]) < 0.0; };
        return side(node.min_x, node.min_y) && side(node.max_x, node.min_y) && side(node.min_x, node.max_y) &&
               side(node.max_x, node.max_y);
    }

    // Whether remaining corner `point` stops the counter-clockwise triangle a b c from being
    // an ear. A corner strictly inside always blocks. A corner on the boundary, on an edge or
    // at the position of a, b or c (bridges and outlines that touch themselves put corners
    // there), blocks when its own interior angle overlaps the triangle next to it: moved a
    // little into its interior, as if the touching outline were pulled apart, it would lie
    // inside. Deciding by position alone either blocks every ear of such polygons or lets
    // a clip run the outline through another corner.
    bool PolygonTriangulator::blocks(uint32_t point, uint32_t a, uint32_t b, uint32_t c) const
    {
        const double ab = orient(a, b, point);
        const double bc = orient(b, c, point);
        const double ca = orient(c, a, point);
        if (ab < 0.0 || bc < 0.0 || ca < 0.0)
        {
            return false;
        }
        if (ab > 0.0 && bc > 0.0 && ca > 0.0)
        {
            return true;
        }

        // The triangle's angle at the point, counter-clockwise from `from` to `to`: its
        // wedge at a corner, or the half-plane on the inner side of the edge u -> v.
        Sector inside{};
        if (ab == 0.0 && ca == 0.0)
        {
            inside = { x_[b] - x_[a], y_[b] - y_[a], x_[c] - x_[a], y_[c] - y_[a] };
        }
        else if (ab == 0.0 && bc == 0.0)
        {
            inside = { x_[c] - x_[b], y_[c] - y_[b], x_[a] - x_[b], y_[a] - y_[b] };
        }
        else if (bc == 0.0 && ca == 0.0)
        {
            inside = { x_[a] - x_[c], y_[a] - y_[c], x_[b] - x_[c], y_[b] - y_[c] };
        }
        else
        {
            const uint32_t u = ab == 0.0 ? a : (bc == 0.0 ? b : c);
            const uint32_t v = ab == 0.0 ? b : (bc == 0.0 ? c : a);
            inside = { x_[v] - x_[u], y_[v] - y_[u], x_[u] - x_[v], y_[u] - y_[v] };
        }
        return overlaps(interior(point), inside);
    }

    // The polygon's interior at a corner: counter-clockwise from the edge to the next corner
    // round to the edge to the previous one.
    PolygonTriangulator::Sector PolygonTriangulator::interior(uint32_t corner) const
    {
        const uint32_t a = prev_[corner];
        const uint32_t c = next_[corner];
        return { x_[c] - x_[corner], y_[c] - y_[corner], x_[a] - x_[corner], y_[a] - y_[corner] };
    }

    // Two open angles overlap when either one's starting direction lies in the other.
    bool PolygonTriangulator::overlaps(const Sector &p, const Sector &q)
    {
        return starts_inside(p.from_x, p.from_y, q.from_x, q.from_y, q.to_x, q.to_y) ||
               starts_inside(q.from_x, q.from_y, p.from_x, p.from_y, p.to_x, p.to_y);
    }

    // Rounding the two products never flips the sign, because rounding is monotonic (fused
    // multiply-adds would break that): collinear corners give exactly zero, and corners
    // within a rounding of collinear may too. That holds while the differences are exact,
    // which float coordinates whose binary exponents are at most 29 apart guarantee. Past
    // that, as with 2^30 next to 2^-30, a corner that close to collinear can get the wrong
    // sign and an ear test can admit a sliver wound backwards. Accepted: only three corners
    // collinear to within about 2^-53 of their size are affected, though they can sit in an
    // otherwise well-shaped face.
    double PolygonTriangulator::orient(uint32_t a, uint32_t b, uint32_t c) const
    {
        return cross(x_[b] - x_[a], y_[b] - y_[a], x_[c] - x_[a], y_[c] - y_[a]);
    }
} // namespace importer
