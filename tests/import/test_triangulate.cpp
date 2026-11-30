#include "tests/test.h"

#include "src/import/triangulate.h"
#include "src/math/linalg.h"

#include <algorithm>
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

// No right area exists for random corners; the search must still end with corners - 2
// triangles inside its work budget.
TEST(triangulate, garbage_polygon_still_yields_n_minus_2)
{
    constexpr size_t count = 50000;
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
