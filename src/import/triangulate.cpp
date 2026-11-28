#include "src/import/triangulate.h"

#include "src/math/linalg.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace importer
{
    namespace
    {
        // Ear clipping is quadratic; a fuzzed file can hold one face with millions of corners.
        constexpr size_t kMaxEarClipCorners = 4096;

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

        // Drops the normal's dominant axis and swaps the kept axes for a negative component,
        // so the projected polygon keeps the winding of the 3D one.
        vec2 project(const vec3 &point, const vec3 &normal) noexcept
        {
            const float x = std::fabs(normal.x);
            const float y = std::fabs(normal.y);
            const float z = std::fabs(normal.z);
            if (x >= y && x >= z)
            {
                return normal.x >= 0.0f ? vec2{ point.y, point.z } : vec2{ point.z, point.y };
            }
            if (y >= z)
            {
                return normal.y >= 0.0f ? vec2{ point.z, point.x } : vec2{ point.x, point.z };
            }
            return normal.z >= 0.0f ? vec2{ point.x, point.y } : vec2{ point.y, point.x };
        }

        float cross2(const vec2 &a, const vec2 &b) noexcept
        {
            return (a.x * b.y) - (a.y * b.x);
        }

        double orient2(const vec2 &a, const vec2 &b, const vec2 &c) noexcept
        {
            return ((static_cast<double>(b.x) - static_cast<double>(a.x)) *
                    (static_cast<double>(c.y) - static_cast<double>(a.y))) -
                   ((static_cast<double>(b.y) - static_cast<double>(a.y)) *
                    (static_cast<double>(c.x) - static_cast<double>(a.x)));
        }

        bool inside_triangle(const vec2 &point, const vec2 &a, const vec2 &b, const vec2 &c) noexcept
        {
            return orient2(a, b, point) >= 0.0 && orient2(b, c, point) >= 0.0 && orient2(c, a, point) >= 0.0;
        }

        bool same_position(const vec2 &a, const vec2 &b) noexcept
        {
            return a.x == b.x && a.y == b.y;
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

        void triangulate_quad(const vec3 *corners, const vec3 &normal, std::vector<uint32_t> &out)
        {
            vec2 projected[4];
            for (int i = 0; i < 4; i++)
            {
                projected[i] = project(corners[i], normal);
            }

            int reflex = -1;
            for (int i = 0; i < 4; i++)
            {
                const vec2 &a = projected[(i + 3) % 4];
                const vec2 &b = projected[i];
                const vec2 &c = projected[(i + 1) % 4];
                if (cross2(b - a, c - b) < 0.0f)
                {
                    reflex = i;
                    break;
                }
            }

            bool along_02 = true;
            if (reflex < 0)
            {
                // tinyobjloader's choice: split along the shorter diagonal.
                along_02 = (corners[2] - corners[0]).length_sq() < (corners[3] - corners[1]).length_sq();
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

        bool
        is_ear(const std::vector<vec2> &projected, const std::vector<uint32_t> &remaining, size_t position) noexcept
        {
            const size_t count = remaining.size();
            const uint32_t prev = remaining[(position + count - 1) % count];
            const uint32_t cur = remaining[position];
            const uint32_t next = remaining[(position + 1) % count];
            const vec2 &a = projected[prev];
            const vec2 &b = projected[cur];
            const vec2 &c = projected[next];
            if (cross2(b - a, c - b) <= 0.0f)
            {
                return false;
            }
            const bool blocked = std::any_of(
                remaining.begin(), remaining.end(),
                [&](uint32_t other)
                {
                    if (other == prev || other == cur || other == next)
                    {
                        return false;
                    }
                    const vec2 &point = projected[other];
                    // Duplicated positions are common in OBJ and must not block every ear.
                    if (same_position(point, a) || same_position(point, b) || same_position(point, c))
                    {
                        return false;
                    }
                    return inside_triangle(point, a, b, c);
                }
            );
            return !blocked;
        }

        void triangulate_ears(
            const vec3 *corners,
            size_t count,
            const vec3 &normal,
            std::vector<vec2> &projected,
            std::vector<uint32_t> &remaining,
            std::vector<uint32_t> &out
        )
        {
            projected.resize(count);
            for (size_t i = 0; i < count; i++)
            {
                projected[i] = project(corners[i], normal);
            }
            remaining.resize(count);
            for (size_t i = 0; i < count; i++)
            {
                remaining[i] = static_cast<uint32_t>(i);
            }

            // The search resumes at the clipped corner's predecessor, the corner most likely to
            // have become an ear. Restarting at corner 0 made a 4096-corner spiral take 20 s.
            size_t start = 0;
            while (remaining.size() > 3)
            {
                const size_t ring = remaining.size();
                start = start < ring ? start : 0;
                size_t clipped = ring;
                for (size_t step = 0; step < ring; step++)
                {
                    const size_t i = start + step < ring ? start + step : start + step - ring;
                    if (is_ear(projected, remaining, i))
                    {
                        clipped = i;
                        break;
                    }
                }
                // Self-intersecting or collinear input can leave no ear; clipping the start
                // corner anyway keeps the count at corners - 2.
                if (clipped == ring)
                {
                    clipped = start;
                }
                const size_t prev_index = clipped == 0 ? ring - 1 : clipped - 1;
                const size_t next_index = clipped + 1 == ring ? 0 : clipped + 1;
                emit_triangle(remaining[prev_index], remaining[clipped], remaining[next_index], out);
                remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(clipped));
                start = clipped == 0 ? remaining.size() - 1 : clipped - 1;
            }
            emit_triangle(remaining[0], remaining[1], remaining[2], out);
        }
    } // namespace

    void PolygonTriangulator::triangulate(const vec3 *corners, size_t count, std::vector<uint32_t> &out)
    {
        if (count == 3)
        {
            emit_triangle(0, 1, 2, out);
            return;
        }
        if (count > kMaxEarClipCorners)
        {
            emit_fan(count, out);
            return;
        }

        const NewellNormal plane = newell_normal(corners, count);
        const double length_sq = (plane.x * plane.x) + (plane.y * plane.y) + (plane.z * plane.z);
        const vec3 normal{ static_cast<float>(plane.x), static_cast<float>(plane.y), static_cast<float>(plane.z) };
        if (!(length_sq > 0.0) || !std::isfinite(length_sq) || !std::isfinite(normal.x) || !std::isfinite(normal.y) ||
            !std::isfinite(normal.z))
        {
            emit_fan(count, out);
            return;
        }

        if (count == 4)
        {
            triangulate_quad(corners, normal, out);
            return;
        }
        triangulate_ears(corners, count, normal, projected_, remaining_, out);
    }
} // namespace importer
