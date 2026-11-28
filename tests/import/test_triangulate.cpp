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
        for (size_t i = 0; i < triangles.size(); i += 3)
        {
            const vec3 &a = corners[triangles[i]];
            const vec3 &b = corners[triangles[i + 1]];
            const vec3 &c = corners[triangles[i + 2]];
            const vec3 triangle_normal = cross(b - a, c - a);
            ASSERT_TRUE(dot(triangle_normal, normal) >= 0.0f || triangle_normal.length_sq() == 0.0f);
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
    const std::vector<std::vector<vec3>> shapes = { l_shape, comb };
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

TEST(triangulate, huge_polygon_fans)
{
    constexpr size_t count = 5000;
    constexpr double pi = 3.14159265358979323846;
    std::vector<vec3> circle;
    circle.reserve(count);
    for (size_t i = 0; i < count; i++)
    {
        const double angle = (2.0 * pi * static_cast<double>(i)) / static_cast<double>(count);
        circle.emplace_back(static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle)), 0.0f);
    }
    const std::vector<uint32_t> triangles = triangulate(circle);
    ASSERT_EQ(triangles.size(), size_t{ 14994 });
    for (size_t i = 0; i < triangles.size(); i += 3)
    {
        ASSERT_EQ(triangles[i], uint32_t{ 0 });
    }
}
