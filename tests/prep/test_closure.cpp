#include "tests/test.h"

#include "src/math/linalg.h"
#include "src/prep/closure.h"
#include "src/prep/geometry.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

namespace
{
    using prep::Closure;

    struct Mesh
    {
        std::vector<vec3> positions;
        std::vector<uint32_t> triangles;
    };

    Closure closure(const Mesh &mesh)
    {
        std::vector<uint32_t> welded(mesh.positions.size());
        for (uint32_t i = 0; i < welded.size(); ++i)
        {
            const vec3 &p = mesh.positions[i];
            welded[i] = static_cast<uint32_t>(
                std::ranges::find_if(
                    mesh.positions, [&p](const vec3 &q) { return p.x == q.x && p.y == q.y && p.z == q.z; }
                ) -
                mesh.positions.begin()
            );
        }
        return prep::closure_of(mesh.positions, welded, mesh.triangles);
    }

    // `at(u, v)` over [0, 1] squared in `columns` by `rows` quads, wound counter-clockwise where u runs to
    // the right and v up.
    template <class At> Mesh patch(uint32_t columns, uint32_t rows, const At &at)
    {
        Mesh m;
        for (uint32_t y = 0; y <= rows; ++y)
        {
            for (uint32_t x = 0; x <= columns; ++x)
            {
                m.positions.push_back(
                    at(static_cast<float>(x) / static_cast<float>(columns),
                       static_cast<float>(y) / static_cast<float>(rows))
                );
            }
        }
        for (uint32_t y = 0; y < rows; ++y)
        {
            for (uint32_t x = 0; x < columns; ++x)
            {
                const uint32_t a = (y * (columns + 1)) + x;
                const uint32_t c = a + columns + 1;
                m.triangles.insert(m.triangles.end(), { a, a + 1, c + 1, a, c + 1, c });
            }
        }
        return m;
    }

    Mesh sheet(uint32_t steps)
    {
        return patch(steps, steps, [](float u, float v) { return vec3{ u, v, 0.0f }; });
    }

    void append(Mesh &to, const Mesh &from)
    {
        const auto base = static_cast<uint32_t>(to.positions.size());
        to.positions.insert(to.positions.end(), from.positions.begin(), from.positions.end());
        for (const uint32_t i : from.triangles)
        {
            to.triangles.push_back(base + i);
        }
    }

    Mesh turned_over(Mesh m)
    {
        for (size_t t = 0; t < m.triangles.size(); t += 3)
        {
            std::swap(m.triangles[t + 1], m.triangles[t + 2]);
        }
        return m;
    }

    // Six faces with corners of their own, as files with hard edges or UV seams have them. The bottom face
    // is the last.
    Mesh box()
    {
        Mesh m;
        const auto face = [&m](vec3 corner, vec3 right, vec3 up)
        { append(m, patch(1, 1, [&](float u, float v) { return corner + (right * u) + (up * v); })); };
        face({ 0, 0, 1 }, { 1, 0, 0 }, { 0, 1, 0 });
        face({ 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 });
        face({ 1, 0, 1 }, { 0, 0, -1 }, { 0, 1, 0 });
        face({ 0, 0, 0 }, { 0, 0, 1 }, { 0, 1, 0 });
        face({ 0, 1, 1 }, { 1, 0, 0 }, { 0, 0, -1 });
        face({ 0, 0, 0 }, { 1, 0, 0 }, { 0, 0, 1 });
        return m;
    }

    // Around the y axis over `turn` of a circle, with radius 1 and height 4.
    Mesh tube(float turn)
    {
        return patch(
            48, 8,
            [turn](float u, float v)
            {
                const float angle = 2.0f * std::numbers::pi_v<float> * turn * u;
                return vec3{ std::sin(angle), 4.0f * v, std::cos(angle) };
            }
        );
    }

    // From the pole at +y down to `reach` of the way to the other one.
    Mesh sphere(uint32_t steps, float reach)
    {
        return patch(
            steps * 2, steps,
            [reach](float u, float v)
            {
                const float around = 2.0f * std::numbers::pi_v<float> * u;
                const float down = std::numbers::pi_v<float> * reach * (1.0f - v);
                return vec3{ std::sin(down) * std::sin(around), std::cos(down), std::sin(down) * std::cos(around) };
            }
        );
    }

    scene::Primitive primitive_of(const Mesh &mesh)
    {
        scene::Primitive p;
        p.vertices.positions = mesh.positions;
        p.indices = mesh.triangles;
        return p;
    }

    // Scene material 0 is plain and 1 transmits diffuse light.
    std::vector<prep::PreparedPrimitive> prepare(scene::Primitive primitive, uint32_t max_elements)
    {
        scene::Scene s;
        s.materials.resize(2);
        s.materials[1].diffuse_transmission.emplace().factor = 0.5f;
        s.variants = { { "lit" } };
        scene::Mesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        s.meshes.push_back(std::move(mesh));
        const prep::MaterialResult materials = prep::prepare_materials(s, nullptr);
        return prep::detail::prepare_geometry(s, materials, {}, nullptr, nullptr, max_elements).meshes[0].primitives;
    }
} // namespace

TEST(prep_closure, boxes)
{
    ASSERT_TRUE(closure(box()) == Closure::Closed);
    ASSERT_TRUE(closure(turned_over(box())) == Closure::InsideOut);

    Mesh lidless = box();
    lidless.triangles.resize(lidless.triangles.size() - 6);
    ASSERT_TRUE(closure(lidless) == Closure::Open);
}

TEST(prep_closure, holes_count_by_size_at_every_tessellation)
{
    for (const uint32_t steps : { 1U, 4U, 64U })
    {
        ASSERT_TRUE(closure(sheet(steps)) == Closure::Open);
    }
    for (const uint32_t steps : { 4U, 48U })
    {
        ASSERT_TRUE(closure(sphere(steps, 1.0f)) == Closure::Closed);
        ASSERT_TRUE(closure(sphere(steps, 0.95f)) == Closure::Closed);
        ASSERT_TRUE(closure(sphere(steps, 0.5f)) == Closure::Open);
    }
    // One triangle's corner off the others' leaves a crack.
    Mesh cracked = sphere(48, 1.0f);
    uint32_t &corner = cracked.triangles[cracked.triangles.size() / 2];
    cracked.positions.push_back(cracked.positions[corner] * 1.01f);
    corner = static_cast<uint32_t>(cracked.positions.size() - 1);
    ASSERT_TRUE(closure(cracked) == Closure::Closed);
}

TEST(prep_closure, tubes_stay_open)
{
    // The last column of a whole turn misses the first by float rounding.
    ASSERT_TRUE(closure(tube(1.0f)) == Closure::Open);
    ASSERT_TRUE(closure(tube(1.0f - 1e-6f)) == Closure::Open);
    // A slit joins the two rims into one border, whose halves run opposite ways.
    ASSERT_TRUE(closure(tube(0.999f)) == Closure::Open);
    ASSERT_TRUE(closure(tube(0.99f)) == Closure::Open);
}

TEST(prep_closure, seams_close_wherever_they_lie)
{
    // Seams missing by a little under the tolerance, at places that fall differently between the cells of
    // any grid.
    for (uint32_t i = 0; i < 64; ++i)
    {
        Mesh m = box();
        const float miss = 1.4e-5f;
        const auto around = static_cast<float>(i);
        for (size_t p = 0; p < 4; ++p)
        {
            m.positions[p] =
                m.positions[p] + (vec3{ std::sin(around), std::cos(around), std::sin(3.0f * around) } * (miss * 0.7f));
        }
        ASSERT_TRUE(closure(m) == Closure::Closed);
    }
}

TEST(prep_closure, sheets_stored_twice)
{
    // Back to back they enclose nothing, and either answer to which side is out is right.
    Mesh both = sheet(4);
    append(both, turned_over(sheet(4)));
    ASSERT_TRUE(closure(both) != Closure::Open);

    Mesh same = sheet(4);
    append(same, sheet(4));
    ASSERT_TRUE(closure(same) == Closure::Open);

    // Twice the surface with twice the hole answers as once.
    for (const float share : { 0.6f, 0.7f, 0.75f, 0.8f, 0.85f, 0.9f })
    {
        Mesh twice = sphere(24, share);
        append(twice, sphere(24, share));
        ASSERT_TRUE(closure(twice) == closure(sphere(24, share)));
    }
}

TEST(prep_closure, borders_finer_than_the_tolerance_stay_open)
{
    // The stray triangle makes the sheet's quads smaller than the reach of a seam.
    Mesh m = sheet(16);
    append(m, { { { 1e5f, 0, 0 }, { 1e5f, 1e-3f, 0 }, { 1e5f, 0, 1e-3f } }, { 0, 1, 2 } });
    ASSERT_TRUE(closure(m) == Closure::Open);
}

TEST(prep_closure, nothing_to_enclose)
{
    ASSERT_TRUE(closure({}) == Closure::Open);
    ASSERT_TRUE(closure({ { { 1, 2, 3 }, { 1, 2, 3 }, { 1, 2, 3 } }, { 0, 1, 2 } }) == Closure::Open);
}

TEST(prep_closure, primitives_that_transmit_diffuse_light)
{
    scene::Primitive p = primitive_of(box());
    p.material = 1;
    ASSERT_TRUE(prepare(p, prep::MAX_PRIMITIVE_ELEMENTS).at(0).closure == Closure::Closed);

    // The parts of a split primitive are open, but cast as the whole one.
    const std::vector<prep::PreparedPrimitive> parts = prepare(p, 5);
    ASSERT_EQ(parts.size(), size_t{ 3 });
    ASSERT_TRUE(
        std::ranges::all_of(parts, [](const prep::PreparedPrimitive &part) { return part.closure == Closure::Closed; })
    );

    p.material = 0;
    ASSERT_TRUE(prepare(p, prep::MAX_PRIMITIVE_ELEMENTS).at(0).closure == Closure::Open);

    p.variants = { { .material = 1, .variants = { 0 } } };
    ASSERT_TRUE(prepare(p, prep::MAX_PRIMITIVE_ELEMENTS).at(0).closure == Closure::Closed);
}
