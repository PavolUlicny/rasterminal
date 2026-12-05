#include "tests/test.h"

#include "src/import/triangulate.h"
#include "src/math/linalg.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace
{
    std::vector<uint32_t> triangulate(const std::vector<vec3> &corners)
    {
        importer::PolygonTriangulator triangulator;
        std::vector<uint32_t> triangles;
        triangulator.triangulate(corners.data(), corners.size(), triangles);
        return triangles;
    }

    vec3 newell_normal(const std::vector<vec3> &corners)
    {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        for (size_t i = 0; i < corners.size(); i++)
        {
            const vec3 &a = corners[i];
            const vec3 &b = corners[(i + 1) % corners.size()];
            x += (static_cast<double>(a.y) - static_cast<double>(b.y)) *
                 (static_cast<double>(a.z) + static_cast<double>(b.z));
            y += (static_cast<double>(a.z) - static_cast<double>(b.z)) *
                 (static_cast<double>(a.x) + static_cast<double>(b.x));
            z += (static_cast<double>(a.x) - static_cast<double>(b.x)) *
                 (static_cast<double>(a.y) + static_cast<double>(b.y));
        }
        return { static_cast<float>(x), static_cast<float>(y), static_cast<float>(z) };
    }

    double triangle_area(const vec3 &a, const vec3 &b, const vec3 &c)
    {
        return 0.5 * static_cast<double>(cross(b - a, c - a).length());
    }

    double total_area(const std::vector<vec3> &corners, const std::vector<uint32_t> &triangles)
    {
        double total = 0.0;
        for (size_t i = 0; i < triangles.size(); i += 3)
        {
            total += triangle_area(corners[triangles[i]], corners[triangles[i + 1]], corners[triangles[i + 2]]);
        }
        return total;
    }

    double polygon_area(const std::vector<vec3> &corners)
    {
        double twice = 0.0;
        for (size_t i = 0; i < corners.size(); i++)
        {
            const vec3 &a = corners[i];
            const vec3 &b = corners[(i + 1) % corners.size()];
            twice += (static_cast<double>(a.x) * static_cast<double>(b.y)) -
                     (static_cast<double>(b.x) * static_cast<double>(a.y));
        }
        return std::fabs(twice) * 0.5;
    }

    void check_triangles(const std::vector<vec3> &corners, const std::vector<uint32_t> &triangles)
    {
        ASSERT_EQ(triangles.size(), (corners.size() - 2) * 3);
        const vec3 normal = newell_normal(corners);
        const auto polygon = static_cast<double>(normal.length());
        for (size_t i = 0; i < triangles.size(); i += 3)
        {
            const vec3 &a = corners[triangles[i]];
            const vec3 &b = corners[triangles[i + 1]];
            const vec3 &c = corners[triangles[i + 2]];
            const vec3 triangle_normal = cross(b - a, c - a);
            // Clipping a flat corner emits a zero-area triangle. Turned out of the XY plane it
            // becomes a sliver whose sign depends on rounding, which differs between compilers
            // (fused multiply-adds, -ffast-math), so slivers below 1e-6 of the area may face
            // either way.
            const bool sliver = static_cast<double>(triangle_normal.length()) <= 1e-6 * polygon;
            ASSERT_TRUE(dot(triangle_normal, normal) >= 0.0f || sliver);
        }
    }

    std::vector<vec3> rotate(const std::vector<vec3> &corners)
    {
        const quat rotation = quat::from_axis_angle(normalize(vec3{ 0.3f, -0.4f, 0.5f }), 0.7f);
        std::vector<vec3> rotated;
        rotated.reserve(corners.size());
        for (const vec3 &corner : corners)
        {
            rotated.push_back(rotation.rotate(corner));
        }
        return rotated;
    }
    // Triangle areas summed with a double cross product: the float helper loses precision
    // over tens of thousands of triangles.
    double exact_area(const std::vector<vec3> &corners, const std::vector<uint32_t> &triangles)
    {
        double total = 0.0;
        for (size_t i = 0; i < triangles.size(); i += 3)
        {
            const vec3 &a = corners[triangles[i]];
            const vec3 &b = corners[triangles[i + 1]];
            const vec3 &c = corners[triangles[i + 2]];
            const double ux = static_cast<double>(b.x) - static_cast<double>(a.x);
            const double uy = static_cast<double>(b.y) - static_cast<double>(a.y);
            const double vx = static_cast<double>(c.x) - static_cast<double>(a.x);
            const double vy = static_cast<double>(c.y) - static_cast<double>(a.y);
            total += 0.5 * std::fabs((ux * vy) - (uy * vx));
        }
        return total;
    }

    double shoelace_area(const std::vector<vec3> &corners)
    {
        double twice = 0.0;
        for (size_t i = 0; i < corners.size(); i++)
        {
            const vec3 &a = corners[i];
            const vec3 &b = corners[(i + 1) % corners.size()];
            twice += (static_cast<double>(a.x) * static_cast<double>(b.y)) -
                     (static_cast<double>(b.x) * static_cast<double>(a.y));
        }
        return std::fabs(twice) * 0.5;
    }

    // Every corner - 2 triangles, every corner used, and each triangle wound as the polygon
    // (in the XY plane) or of zero area: clipping a flat corner emits one.
    void check_xy_triangles(const std::vector<vec3> &corners, const std::vector<uint32_t> &triangles)
    {
        ASSERT_EQ(triangles.size(), (corners.size() - 2) * 3);
        double twice = 0.0;
        for (size_t i = 0; i < corners.size(); i++)
        {
            const vec3 &a = corners[i];
            const vec3 &b = corners[(i + 1) % corners.size()];
            twice += (static_cast<double>(a.x) * static_cast<double>(b.y)) -
                     (static_cast<double>(b.x) * static_cast<double>(a.y));
        }
        std::vector<uint8_t> used(corners.size(), 0);
        bool wound = true;
        for (size_t i = 0; i < triangles.size(); i += 3)
        {
            const vec3 &a = corners[triangles[i]];
            const vec3 &b = corners[triangles[i + 1]];
            const vec3 &c = corners[triangles[i + 2]];
            const double turn = ((static_cast<double>(b.x) - static_cast<double>(a.x)) *
                                 (static_cast<double>(c.y) - static_cast<double>(a.y))) -
                                ((static_cast<double>(b.y) - static_cast<double>(a.y)) *
                                 (static_cast<double>(c.x) - static_cast<double>(a.x)));
            wound = wound && turn * twice >= 0.0;
            for (size_t k = 0; k < 3; k++)
            {
                used[triangles[i + k]] = 1;
            }
        }
        ASSERT_TRUE(wound);
        ASSERT_TRUE(std::all_of(used.begin(), used.end(), [](uint8_t u) { return u != 0; }));
    }

    // A fixed linear congruential generator: the shapes must be the same with every standard
    // library, which std::uniform_real_distribution does not promise.
    struct Lcg
    {
        uint32_t state;

        float unit()
        {
            state = (state * 1664525u) + 1013904223u;
            return static_cast<float>(static_cast<double>(state) / 4294967296.0);
        }
    };

    std::vector<vec3> star(size_t count, Lcg *rng)
    {
        constexpr double pi = 3.14159265358979323846;
        std::vector<vec3> corners;
        corners.reserve(count);
        for (size_t i = 0; i < count; i++)
        {
            const double angle = (2.0 * pi * static_cast<double>(i)) / static_cast<double>(count);
            const double radius = rng ? 0.2 + (0.8 * static_cast<double>(rng->unit())) : (i % 2 == 0 ? 1.0 : 0.5);
            corners.emplace_back(
                static_cast<float>(radius * std::cos(angle)), static_cast<float>(radius * std::sin(angle)), 0.0f
            );
        }
        return corners;
    }

    // `teeth` teeth of width 1 and height 10 with gaps of 1 above a base of height 1,
    // counter-clockwise.
    std::vector<vec3> comb(size_t teeth)
    {
        std::vector<vec3> corners = { { 0.0f, 0.0f, 0.0f }, { static_cast<float>((2 * teeth) - 1), 0.0f, 0.0f } };
        for (size_t t = teeth; t-- > 0;)
        {
            const auto x = static_cast<float>(2 * t);
            corners.emplace_back(x + 1.0f, 1.0f, 0.0f);
            corners.emplace_back(x + 1.0f, 11.0f, 0.0f);
            corners.emplace_back(x, 11.0f, 0.0f);
            corners.emplace_back(x, 1.0f, 0.0f);
        }
        corners.pop_back();
        return corners;
    }

    // A (2k + 1)-square with k x k unit-square holes in one polygon, as Maya writes holes:
    // each column of holes hangs off a spine that rises from the bottom edge and visits the
    // holes on its way back down, from the side the column's interior faces. Every junction
    // of a stub with the spine is a position three corners share.
    std::vector<vec3> maze(int k)
    {
        std::vector<vec3> corners;
        const auto side = static_cast<float>((2 * k) + 1);
        const auto add = [&](float x, float y) { corners.emplace_back(x, y, 0.0f); };
        for (int i = 0; i < k; i++)
        {
            const float spine = (2.0f * static_cast<float>(i)) + 0.5f;
            const float left = (2.0f * static_cast<float>(i)) + 1.0f;
            add(spine, 0.0f);
            for (int j = 0; j < k; j++)
            {
                add(spine, (2.0f * static_cast<float>(j)) + 1.5f);
            }
            for (int j = k; j-- > 0;)
            {
                const float low = (2.0f * static_cast<float>(j)) + 1.0f;
                const float middle = low + 0.5f;
                add(spine, middle);
                add(left, middle);
                add(left, low + 1.0f);
                add(left + 1.0f, low + 1.0f);
                add(left + 1.0f, low);
                add(left, low);
                add(left, middle);
                add(spine, middle);
            }
            add(spine, 0.0f);
        }
        add(side, 0.0f);
        add(side, side);
        add(0.0f, side);
        add(0.0f, 0.0f);
        return corners;
    }

    // A corner of a lattice polygon, small enough that every cross product below is exact.
    struct Lattice
    {
        int64_t x;
        int64_t y;
    };

    int64_t lattice_cross(const Lattice &o, const Lattice &a, const Lattice &b)
    {
        return ((a.x - o.x) * (b.y - o.y)) - ((a.y - o.y) * (b.x - o.x));
    }

    bool same_point(const Lattice &a, const Lattice &b)
    {
        return a.x == b.x && a.y == b.y;
    }

    // Whether p lies on the closed segment a b.
    bool on_segment(const Lattice &a, const Lattice &b, const Lattice &p)
    {
        return lattice_cross(a, b, p) == 0 && std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) &&
               std::min(a.y, b.y) <= p.y && p.y <= std::max(a.y, b.y);
    }

    // Whether segments a b and c d share a point. Segments with a common end share only that
    // end unless they run along each other, which counts as meeting.
    bool segments_meet(const Lattice &a, const Lattice &b, const Lattice &c, const Lattice &d)
    {
        const std::array<std::array<Lattice, 4>, 4> ends = {
            { { a, b, c, d }, { a, b, d, c }, { b, a, c, d }, { b, a, d, c } }
        };
        for (const std::array<Lattice, 4> &end : ends)
        {
            if (same_point(end[0], end[2]))
            {
                const Lattice &s = end[0];
                const Lattice &t = end[1];
                const Lattice &v = end[3];
                return lattice_cross(s, t, v) == 0 && ((t.x - s.x) * (v.x - s.x)) + ((t.y - s.y) * (v.y - s.y)) > 0;
            }
        }
        const int64_t d1 = lattice_cross(a, b, c);
        const int64_t d2 = lattice_cross(a, b, d);
        const int64_t d3 = lattice_cross(c, d, a);
        const int64_t d4 = lattice_cross(c, d, b);
        const bool cross = ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
        return cross || on_segment(a, b, c) || on_segment(a, b, d) || on_segment(c, d, a) || on_segment(c, d, b);
    }

    // Whether segment a b meets no edge of the ring except where it shares an end.
    bool clear_of(const std::vector<Lattice> &ring, const Lattice &a, const Lattice &b, size_t skip)
    {
        for (size_t i = 0; i < ring.size(); i++)
        {
            if (i != skip && segments_meet(a, b, ring[i], ring[(i + 1) % ring.size()]))
            {
                return false;
            }
        }
        return true;
    }

    // Whether p is none of the ring's corners. Segments that end at a common corner meet only
    // there, so a new corner on an old one would pass every other check as a pinch.
    bool fresh(const std::vector<Lattice> &ring, const Lattice &p)
    {
        return std::none_of(ring.begin(), ring.end(), [&](const Lattice &corner) { return same_point(corner, p); });
    }

    size_t pick(Lcg &rng, size_t below)
    {
        return std::min(below - 1, static_cast<size_t>(rng.unit() * static_cast<float>(below)));
    }

    // Grows a counter-clockwise triangle into a polygon of `count` corners that neither
    // touches nor crosses itself: each new corner goes near the middle of a random edge and is
    // kept only where its two edges meet the rest of the outline nowhere but at their ends.
    std::vector<Lattice> grow_polygon(size_t count, int64_t size, Lcg &rng)
    {
        std::vector<Lattice> ring = { { 0, 0 }, { size, 0 }, { size / 2, size } };
        const int64_t reach = std::max<int64_t>(2, size / 8);
        const auto span = static_cast<size_t>((2 * reach) + 1);
        while (ring.size() < count)
        {
            const size_t edge = pick(rng, ring.size());
            const Lattice a = ring[edge];
            const Lattice b = ring[(edge + 1) % ring.size()];
            const Lattice p = { ((a.x + b.x) / 2) + static_cast<int64_t>(pick(rng, span)) - reach,
                                ((a.y + b.y) / 2) + static_cast<int64_t>(pick(rng, span)) - reach };
            if (p.x >= 0 && p.y >= 0 && p.x <= size && p.y <= size && lattice_cross(a, p, b) != 0 && fresh(ring, p) &&
                clear_of(ring, a, p, edge) && clear_of(ring, p, b, edge))
            {
                ring.insert(ring.begin() + static_cast<std::ptrdiff_t>(edge + 1), p);
            }
        }
        return ring;
    }

    bool lattice_inside(const std::vector<Lattice> &ring, const Lattice &p)
    {
        bool inside = false;
        for (size_t i = 0; i < ring.size(); i++)
        {
            const Lattice &a = ring[i];
            const Lattice &b = ring[(i + 1) % ring.size()];
            if ((a.y > p.y) != (b.y > p.y) && (lattice_cross(a, b, p) > 0) == (b.y > a.y))
            {
                inside = !inside;
            }
        }
        return inside;
    }

    int64_t lattice_twice_area(const std::vector<Lattice> &ring)
    {
        int64_t twice = 0;
        for (size_t i = 0; i < ring.size(); i++)
        {
            const Lattice &a = ring[i];
            const Lattice &b = ring[(i + 1) % ring.size()];
            twice += (a.x * b.y) - (b.x * a.y);
        }
        return twice;
    }

    // Cuts a hole into the ring as Maya writes one: the hole, wound the other way, joins the
    // outline through a zero-width bridge from an outline corner to a hole corner, both of
    // which the ring then passes twice. Returns false when the random hole does not fit.
    bool add_hole(std::vector<Lattice> &ring, int64_t size, Lcg &rng)
    {
        const int64_t hole_size = std::max<int64_t>(4, size / 6);
        std::vector<Lattice> hole = grow_polygon(3 + pick(rng, 12), hole_size, rng);
        const auto dx = static_cast<int64_t>(pick(rng, static_cast<size_t>(size) - static_cast<size_t>(hole_size)));
        const auto dy = static_cast<int64_t>(pick(rng, static_cast<size_t>(size) - static_cast<size_t>(hole_size)));
        for (Lattice &corner : hole)
        {
            corner = { corner.x + dx, corner.y + dy };
            if (!fresh(ring, corner) || !lattice_inside(ring, corner))
            {
                return false;
            }
        }
        for (size_t i = 0; i < hole.size(); i++)
        {
            if (!clear_of(ring, hole[i], hole[(i + 1) % hole.size()], ring.size()))
            {
                return false;
            }
        }
        // With no edges meeting, a ring corner inside the hole means an earlier hole inside it.
        if (std::any_of(ring.begin(), ring.end(), [&](const Lattice &corner) { return lattice_inside(hole, corner); }))
        {
            return false;
        }
        if ((lattice_twice_area(hole) > 0) == (lattice_twice_area(ring) > 0))
        {
            std::reverse(hole.begin(), hole.end());
        }
        for (int attempt = 0; attempt < 32; attempt++)
        {
            const size_t from = pick(rng, ring.size());
            const size_t to = pick(rng, hole.size());
            const Lattice &a = ring[from];
            const Lattice &b = hole[to];
            // The bridge's ends must be positions the ring passes once, so bridges never share
            // a position.
            bool single = true;
            for (size_t k = 0; k < ring.size(); k++)
            {
                single = single && (k == from || !same_point(ring[k], a));
            }
            if (!single || !clear_of(ring, a, b, ring.size()) || !clear_of(hole, a, b, hole.size()))
            {
                continue;
            }
            std::vector<Lattice> joined(ring.begin(), ring.begin() + static_cast<std::ptrdiff_t>(from + 1));
            for (size_t k = 0; k <= hole.size(); k++)
            {
                joined.push_back(hole[(to + k) % hole.size()]);
            }
            joined.insert(joined.end(), ring.begin() + static_cast<std::ptrdiff_t>(from), ring.end());
            ring = joined;
            return true;
        }
        return false;
    }
} // namespace

TEST(triangulate, triangle_passes_through)
{
    const std::vector<vec3> corners = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } };
    const std::vector<uint32_t> expected = { 0, 1, 2 };
    ASSERT_TRUE(triangulate(corners) == expected);
}

TEST(triangulate, convex_quad_uses_shorter_diagonal)
{
    const std::vector<vec3> along_02 = { { 0, 0, 0 }, { 4, 0, 0 }, { 1, 1, 0 }, { 0, 1, 0 } };
    const std::vector<uint32_t> expected_02 = { 0, 1, 2, 0, 2, 3 };
    ASSERT_TRUE(triangulate(along_02) == expected_02);
    check_triangles(along_02, expected_02);
    ASSERT_NEAR(total_area(along_02, expected_02), polygon_area(along_02), 1e-5);

    const std::vector<vec3> along_13 = { { 0, 0, 0 }, { 1, 0, 0 }, { 4, 1, 0 }, { 0, 1, 0 } };
    const std::vector<uint32_t> expected_13 = { 0, 1, 3, 1, 2, 3 };
    ASSERT_TRUE(triangulate(along_13) == expected_13);
    check_triangles(along_13, expected_13);
    ASSERT_NEAR(total_area(along_13, expected_13), polygon_area(along_13), 1e-5);

    // Non-planar: the diagonals differ in length in 3D, so the shorter one still wins.
    const std::vector<vec3> folded = { { 0, 0, 0 }, { 2, 0, 0 }, { 2, 1, 0 }, { 0, 1, 1 } };
    const std::vector<uint32_t> expected_folded = { 0, 1, 2, 0, 2, 3 };
    ASSERT_TRUE(triangulate(folded) == expected_folded);
    check_triangles(folded, expected_folded);
}

TEST(triangulate, concave_quad_splits_at_reflex_corner)
{
    const vec3 dart[4] = { { 0, 0, 0 }, { 2, 1, 0 }, { 0, 2, 0 }, { 1, 1, 0 } };
    const std::vector<uint32_t> diagonal_02 = { 0, 1, 2, 0, 2, 3 };
    const std::vector<uint32_t> diagonal_13 = { 0, 1, 3, 1, 2, 3 };
    const size_t starts[4] = { 3, 2, 1, 0 };
    for (size_t reflex = 0; reflex < 4; reflex++)
    {
        std::vector<vec3> corners;
        corners.reserve(4);
        for (size_t k = 0; k < 4; k++)
        {
            corners.push_back(dart[(k + starts[reflex]) % 4]);
        }
        const std::vector<uint32_t> triangles = triangulate(corners);
        const std::vector<uint32_t> &expected = (reflex == 0 || reflex == 2) ? diagonal_02 : diagonal_13;
        ASSERT_TRUE(triangles == expected);
        ASSERT_NEAR(total_area(corners, triangles), polygon_area(corners), 1e-5);
        check_triangles(corners, triangles);
    }
}

TEST(triangulate, concave_polygon_keeps_its_area)
{
    const std::vector<vec3> l_shape = { { 0, 0, 0 }, { 2, 0, 0 }, { 2, 1, 0 }, { 1, 1, 0 }, { 1, 2, 0 }, { 0, 2, 0 } };
    const std::vector<vec3> comb = { { 0, 0, 0 }, { 5, 0, 0 }, { 5, 2, 0 }, { 4, 2, 0 }, { 4, 1, 0 }, { 3, 1, 0 },
                                     { 3, 2, 0 }, { 2, 2, 0 }, { 2, 1, 0 }, { 1, 1, 0 }, { 1, 2, 0 }, { 0, 2, 0 } };
    // A square with a square hole joined by a zero-width bridge from (0, 0) to (1, 1).
    const std::vector<vec3> bridged = { { 0, 0, 0 }, { 4, 0, 0 }, { 4, 4, 0 }, { 0, 4, 0 }, { 0, 0, 0 },
                                        { 1, 1, 0 }, { 1, 3, 0 }, { 3, 3, 0 }, { 3, 1, 0 }, { 1, 1, 0 } };
    // Two holes joined by stubs to the top of one zero-width cut up from the bottom edge: three
    // corners meet where the stubs leave the cut. The west stub comes first, as the outline
    // must run to keep the interior on its left.
    const std::vector<vec3> t_cut = { { 2.5f, 0, 0 },    { 2.5f, 1.5f, 0 }, { 1.5f, 1.5f, 0 }, { 1.5f, 1, 0 },
                                      { 0.5f, 1, 0 },    { 0.5f, 2, 0 },    { 1.5f, 2, 0 },    { 1.5f, 1.5f, 0 },
                                      { 2.5f, 1.5f, 0 }, { 3.5f, 1.5f, 0 }, { 3.5f, 2, 0 },    { 4.5f, 2, 0 },
                                      { 4.5f, 1, 0 },    { 3.5f, 1, 0 },    { 3.5f, 1.5f, 0 }, { 2.5f, 1.5f, 0 },
                                      { 2.5f, 0, 0 },    { 5, 0, 0 },       { 5, 3, 0 },       { 0, 3, 0 },
                                      { 0, 0, 0 } };
    const std::vector<std::vector<vec3>> shapes = { l_shape, comb, bridged, t_cut };
    for (const std::vector<vec3> &shape : shapes)
    {
        const double area = polygon_area(shape);
        for (const bool turn : { false, true })
        {
            for (const bool reverse : { false, true })
            {
                std::vector<vec3> corners = turn ? rotate(shape) : shape;
                if (reverse)
                {
                    std::reverse(corners.begin(), corners.end());
                }
                const std::vector<uint32_t> triangles = triangulate(corners);
                check_triangles(corners, triangles);
                ASSERT_NEAR(total_area(corners, triangles), area, 1e-5 * area);
            }
        }
    }
}

TEST(triangulate, collinear_and_duplicate_corners)
{
    const std::vector<vec3> collinear_edge = { { 0, 0, 0 }, { 1, 0, 0 }, { 2, 0, 0 }, { 2, 2, 0 }, { 0, 2, 0 } };
    const std::vector<uint32_t> first = triangulate(collinear_edge);
    ASSERT_EQ(first.size(), size_t{ 9 });
    ASSERT_NEAR(total_area(collinear_edge, first), 4.0, 1e-5);
    check_triangles(collinear_edge, first);

    const std::vector<vec3> duplicate = { { 0, 0, 0 }, { 2, 0, 0 }, { 2, 2, 0 }, { 0, 2, 0 }, { 0, 0, 0 } };
    const std::vector<uint32_t> second = triangulate(duplicate);
    ASSERT_EQ(second.size(), size_t{ 9 });
    ASSERT_NEAR(total_area(duplicate, second), 4.0, 1e-5);
    check_triangles(duplicate, second);
}

TEST(triangulate, self_intersecting_polygon_still_yields_n_minus_2)
{
    constexpr double pi = 3.14159265358979323846;
    std::vector<vec3> pentagon;
    for (int i = 0; i < 5; i++)
    {
        const double angle = (2.0 * pi * i) / 5.0;
        pentagon.emplace_back(static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle)), 0.0f);
    }
    const std::vector<vec3> star = { pentagon[0], pentagon[2], pentagon[4], pentagon[1], pentagon[3] };
    const std::vector<uint32_t> triangles = triangulate(star);
    ASSERT_EQ(triangles.size(), size_t{ 9 });
}

TEST(triangulate, degenerate_polygon_fans)
{
    const std::vector<vec3> line = { { 0, 0, 0 }, { 1, 0, 0 }, { 2, 0, 0 }, { 3, 0, 0 } };
    const std::vector<uint32_t> expected = { 0, 1, 2, 0, 2, 3 };
    ASSERT_TRUE(triangulate(line) == expected);
}

// Far above the 4096 corners the old quadratic ear search could afford, past which it fanned
// and covered area outside every concave polygon.
TEST(triangulate, huge_polygons_keep_their_area)
{
    constexpr size_t count = 50000;
    Lcg rng{ 7 };
    const std::vector<std::vector<vec3>> shapes = { star(count, nullptr), star(count, &rng), comb(count / 4) };
    for (const std::vector<vec3> &shape : shapes)
    {
        for (const bool reverse : { false, true })
        {
            std::vector<vec3> corners = shape;
            if (reverse)
            {
                std::reverse(corners.begin(), corners.end());
            }
            const std::vector<uint32_t> triangles = triangulate(corners);
            check_xy_triangles(corners, triangles);
            const double area = shoelace_area(corners);
            ASSERT_NEAR(exact_area(corners, triangles), area, 1e-9 * area);
        }
    }
}

// Each spike runs out and back along one line: (4, 0) -> (0, 4) -> (2, 2) and
// (0, 10) -> (4, 10) -> (2, 10). The old triangulator let the spikes block or admit the
// wrong ears and covered up to 56 instead of 16.
TEST(triangulate, zero_width_spikes)
{
    const std::vector<vec3> spikes = {
        { 4, 0, 0 }, { 0, 4, 0 }, { 2, 2, 0 }, { 0, 10, 0 }, { 4, 10, 0 }, { 2, 10, 0 }
    };
    for (const bool reverse : { false, true })
    {
        for (size_t start = 0; start < spikes.size(); start++)
        {
            std::vector<vec3> corners = spikes;
            if (reverse)
            {
                std::reverse(corners.begin(), corners.end());
            }
            std::rotate(corners.begin(), corners.begin() + static_cast<std::ptrdiff_t>(start), corners.end());
            const std::vector<uint32_t> triangles = triangulate(corners);
            check_xy_triangles(corners, triangles);
            ASSERT_NEAR(exact_area(corners, triangles), 16.0, 1e-12);
        }
    }

    // Turned out of the axis-aligned plane, rounding bends each spike into a sliver that may
    // cross itself; the old exact flat test then admitted ears across the fold (area 48).
    for (int step = 0; step < 64; step++)
    {
        const quat turn = quat::from_axis_angle(
            normalize(vec3{ 0.3f, -0.4f, 0.5f + static_cast<float>(step) }), 0.1f * static_cast<float>(step + 1)
        );
        std::vector<vec3> corners;
        corners.reserve(spikes.size());
        for (const vec3 &corner : spikes)
        {
            corners.push_back(turn.rotate(corner));
        }
        const std::vector<uint32_t> triangles = triangulate(corners);
        ASSERT_EQ(triangles.size(), size_t{ 12 });
        ASSERT_NEAR(total_area(corners, triangles), 16.0, 1e-4);
    }
}

TEST(triangulate, bridged_maze_keeps_its_area)
{
    for (const int k : { 1, 2, 4, 20, 60 })
    {
        const std::vector<vec3> corners = maze(k);
        const auto area = static_cast<double>((((2 * k) + 1) * ((2 * k) + 1)) - (k * k));
        ASSERT_NEAR(shoelace_area(corners), area, 1e-9 * area);
        const std::vector<uint32_t> triangles = triangulate(corners);
        check_xy_triangles(corners, triangles);
        ASSERT_NEAR(exact_area(corners, triangles), area, 1e-9 * area);
    }

    // Rotated out of the XY plane, rounding tilts the zero-area triangles of flat corners
    // either way, so only the count and the area are checked.
    std::vector<vec3> turned = rotate(maze(4));
    std::reverse(turned.begin(), turned.end());
    const std::vector<uint32_t> triangles = triangulate(turned);
    ASSERT_EQ(triangles.size(), (turned.size() - 2) * 3);
    ASSERT_NEAR(total_area(turned, triangles), 65.0, 1e-5 * 65.0);
}

// No right area exists for random corners. Nearly every lap of the ear search runs dry, and
// it must still end with corners - 2 triangles that use every corner.
TEST(triangulate, garbage_polygon_still_yields_n_minus_2)
{
    constexpr size_t count = 2000;
    Lcg rng{ 11 };
    std::vector<vec3> corners;
    corners.reserve(count);
    for (size_t i = 0; i < count; i++)
    {
        const float x = rng.unit();
        corners.emplace_back(x, rng.unit(), 0.0f);
    }
    const std::vector<uint32_t> triangles = triangulate(corners);
    ASSERT_EQ(triangles.size(), (count - 2) * 3);
    std::vector<uint8_t> used(count, 0);
    for (const uint32_t corner : triangles)
    {
        ASSERT_TRUE(corner < count);
        used[corner] = 1;
    }
    ASSERT_TRUE(std::all_of(used.begin(), used.end(), [](uint8_t u) { return u != 0; }));
}

// One triangulator reused across sizes must not carry state from one polygon to the next.
TEST(triangulate, scratch_is_reused_across_polygons)
{
    importer::PolygonTriangulator triangulator;
    const std::vector<vec3> big = maze(4);
    const std::vector<vec3> l_shape = { { 0, 0, 0 }, { 2, 0, 0 }, { 2, 1, 0 }, { 1, 1, 0 }, { 1, 2, 0 }, { 0, 2, 0 } };
    std::vector<uint32_t> first;
    std::vector<uint32_t> second;
    triangulator.triangulate(big.data(), big.size(), first);
    triangulator.triangulate(l_shape.data(), l_shape.size(), second);
    ASSERT_TRUE(second == triangulate(l_shape));
    std::vector<uint32_t> again;
    triangulator.triangulate(big.data(), big.size(), again);
    ASSERT_TRUE(again == first);
}

// At 1e20 the Newell normal's components pass float range and the quad's crosses would
// too; the concave quad still splits at its reflex corner and the L keeps its area.
TEST(triangulate, coordinates_near_1e20)
{
    constexpr float kScale = 1e20f;
    std::vector<vec3> dart = { { 0, 0, 0 }, { 2, 1, 0 }, { 0, 2, 0 }, { 1, 1, 0 } };
    for (vec3 &corner : dart)
    {
        corner = corner * kScale;
    }
    const std::vector<uint32_t> split = triangulate(dart);
    ASSERT_TRUE(split == (std::vector<uint32_t>{ 0, 1, 3, 1, 2, 3 }));

    std::vector<vec3> corners = { { 0, 0, 0 }, { 2, 0, 0 }, { 2, 1, 0 }, { 1, 1, 0 }, { 1, 2, 0 }, { 0, 2, 0 } };
    for (vec3 &corner : corners)
    {
        corner = corner * kScale;
    }
    const std::vector<uint32_t> triangles = triangulate(corners);
    check_xy_triangles(corners, triangles);
    const double area = shoelace_area(corners);
    ASSERT_NEAR(exact_area(corners, triangles), area, 1e-9 * area);
}

// Far from the origin an L whose edges are a few float roundings long has right-angle corners
// within the spike tolerance; they are corners, not spike tips, and need the ear test.
TEST(triangulate, small_corners_far_from_the_origin)
{
    for (const float offset : { 16777216.0f, 33554432.0f })
    {
        for (const float size : { 4.0f, 8.0f })
        {
            std::vector<vec3> corners = {
                { 0, 0, 0 }, { 2, 0, 0 }, { 2, 1, 0 }, { 1, 1, 0 }, { 1, 2, 0 }, { 0, 2, 0 }
            };
            for (vec3 &corner : corners)
            {
                corner = { (corner.x * size) + offset, (corner.y * size) + offset, 0.0f };
            }
            const std::vector<uint32_t> triangles = triangulate(corners);
            check_xy_triangles(corners, triangles);
            ASSERT_NEAR(exact_area(corners, triangles), 3.0 * static_cast<double>(size * size), 1e-9);
        }
    }
}

// A notch whose sharp reflex tip at (8, 8) is within the spike tolerance at 2^24, where its
// edges are a few float roundings long. Every coordinate is exact (2^25 would round them),
// so the tip is a real corner: clipping it as flat emits a backward triangle of area 16 over
// the polygon.
TEST(triangulate, sharp_notch_far_from_the_origin)
{
    const std::vector<vec3> notch = { { 0, 0, 0 }, { 16, 0, 0 }, { 16, 16, 0 }, { 10, 16, 0 },
                                      { 8, 8, 0 }, { 6, 16, 0 }, { 0, 16, 0 } };
    for (const float offset : { 0.0f, 16777216.0f })
    {
        for (size_t start = 0; start < notch.size(); start++)
        {
            std::vector<vec3> corners;
            for (size_t k = 0; k < notch.size(); k++)
            {
                const vec3 &corner = notch[(start + k) % notch.size()];
                corners.emplace_back(corner.x + offset, corner.y + offset, 0.0f);
            }
            const std::vector<uint32_t> triangles = triangulate(corners);
            check_xy_triangles(corners, triangles);
            ASSERT_NEAR(exact_area(corners, triangles), 240.0, 1e-9);
        }
    }
}

// 2000 teeth of falling length turned 45 degrees: the axis-aligned k-d boxes around the
// diagonal tooth ends overlap every ear along a tooth, so each ear test there visits far more
// of the tree than in most valid polygons. A cap on the search sized for other polygons
// stopped it early and covered 98 times its area. Every coordinate stays an integer below
// 2^24, exact in a float.
TEST(triangulate, turned_comb_keeps_its_area)
{
    constexpr int teeth = 2000;
    std::vector<vec3> corners = { { 0, 0, 0 } };
    for (int i = 0; i < teeth; i++)
    {
        const auto length = static_cast<float>(4000 * (teeth + 1 - i));
        const auto y = static_cast<float>(2 * i);
        corners.emplace_back(1.0f, y, 0.0f);
        corners.emplace_back(length, y, 0.0f);
        corners.emplace_back(length, y + 1.0f, 0.0f);
        corners.emplace_back(1.0f, y + 1.0f, 0.0f);
    }
    corners.emplace_back(0.0f, static_cast<float>((2 * teeth) - 1), 0.0f);
    for (vec3 &corner : corners)
    {
        corner = vec3{ corner.x - corner.y, corner.x + corner.y, 0 };
    }
    const double area = shoelace_area(corners);
    const std::vector<uint32_t> triangles = triangulate(corners);
    check_xy_triangles(corners, triangles);
    ASSERT_NEAR(exact_area(corners, triangles), area, 1e-9 * area);
}

// The contract the known limits leave: an outline that neither crosses nor touches itself,
// except through zero-width bridges to holes, is covered exactly. Lattice polygons up to 256
// across keep every turn far above the spike tolerance, at any power-of-two scale, and the
// offset of 2^12 lattice units keeps them exact floats away from the origin.
TEST(triangulate, random_lattice_polygons_keep_their_area)
{
    Lcg rng{ 2026 };
    for (int trial = 0; trial < 600; trial++)
    {
        const size_t count = 4 + pick(rng, trial % 3 == 0 ? 200 : 40);
        std::vector<Lattice> ring = grow_polygon(count, 255, rng);
        for (size_t holes = pick(rng, 3); holes > 0; holes--)
        {
            static_cast<void>(add_hole(ring, 255, rng));
        }
        const float scale = std::ldexp(1.0f, (((trial / 3) % 3) - 1) * 8);
        const float offset = trial % 2 == 0 ? 0.0f : scale * 4096.0f;
        const int plane = (trial / 9) % 3;
        const float flip = trial % 5 < 2 ? -1.0f : 1.0f;
        std::vector<vec3> corners;
        std::vector<vec3> placed;
        corners.reserve(ring.size());
        placed.reserve(ring.size());
        for (const Lattice &corner : ring)
        {
            const float x = offset + (scale * static_cast<float>(corner.x));
            const float y = flip * (offset + (scale * static_cast<float>(corner.y)));
            corners.emplace_back(x, y, 0.0f);
            placed.push_back(plane == 0 ? vec3{ x, y, 0.0f } : plane == 1 ? vec3{ 0.0f, x, y } : vec3{ y, 0.0f, x });
        }
        if (trial % 4 == 1)
        {
            std::reverse(corners.begin(), corners.end());
            std::reverse(placed.begin(), placed.end());
        }
        const auto start = static_cast<std::ptrdiff_t>(pick(rng, corners.size()));
        std::rotate(corners.begin(), corners.begin() + start, corners.end());
        std::rotate(placed.begin(), placed.begin() + start, placed.end());
        const double area = shoelace_area(corners);
        const std::vector<uint32_t> triangles = triangulate(placed);
        check_xy_triangles(corners, triangles);
        ASSERT_NEAR(exact_area(corners, triangles), area, 1e-9 * area);
    }
}
