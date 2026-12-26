#pragma once

// The scenes, references and checks of the shadow tests, which run alike on both backends
// (test_cpu_shadows.cpp and test_gpu_shadows.cpp): frames of boxes, spheres and a closed room whose
// lights have maps, and ray tests against the boxes that say which pixels are in shadow.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "tests/render/environments.h"
#include "tests/render/gpu_test.h"
#include "tests/render/render_test.h"
#include "tests/render/transmission_materials.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace shadow_cases
{
    using render_test::ambient;
    using render_test::bounds_of;
    using render_test::bytes_of;
    using render_test::mesh_of;
    using render_test::pixel_of;
    using render_test::upload;
    using Pixel = std::array<uint8_t, 4>;

    inline constexpr double PI = std::numbers::pi;
    inline constexpr float YFOV = 1.0f;
    inline constexpr float ZNEAR = 0.01f;

    // The largest channel difference between two pixels.
    inline int difference(const Pixel &a, const Pixel &b)
    {
        int worst = 0;
        for (size_t c = 0; c < 4; ++c)
        {
            worst = std::max(worst, std::abs(static_cast<int>(a.at(c)) - static_cast<int>(b.at(c))));
        }
        return worst;
    }

    inline vec3 to_float(const dvec3 &v)
    {
        return { static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z) };
    }

    // A camera at `eye` looking at `target`, with +Y up unless it looks along y.
    struct Shot
    {
        dvec3 eye;
        dvec3 target;
        uint32_t width = 160;
        uint32_t height = 120;

        [[nodiscard]] dvec3 forward() const { return normalize(target - eye); }
        [[nodiscard]] dvec3 right() const
        {
            const dvec3 f = forward();
            const dvec3 up = std::abs(f.y) > 0.99 ? dvec3{ 0.0, 0.0, -1.0 } : dvec3{ 0.0, 1.0, 0.0 };
            return normalize(cross(f, up));
        }
        [[nodiscard]] dvec3 up() const { return cross(right(), forward()); }

        // The world direction through the center of render pixel (x, y).
        [[nodiscard]] dvec3 ray(uint32_t x, uint32_t y) const
        {
            const double t = std::tan(static_cast<double>(YFOV) * 0.5);
            const double aspect = static_cast<double>(width) / height;
            const double dx = ((2.0 * (x + 0.5) / width) - 1.0) * t * aspect;
            const double dy = (1.0 - (2.0 * (y + 0.5) / height)) * t;
            return normalize((right() * dx) + (up() * dy) + forward());
        }
    };

    // The frame of `shot` over `bounds`: a black background, no tone mapping and no environment.
    inline frame::FrameDesc frame_of(const Shot &shot, const prep::WorldBounds &bounds)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        frame::View &v = f.view;
        const float aspect = static_cast<float>(shot.width) / static_cast<float>(shot.height);
        v.projection = perspective_reverse_z(YFOV, aspect, ZNEAR);
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        const std::array<dvec3, 3> rows = { shot.right(), shot.up(), -shot.forward() };
        v.view = mat4::identity();
        for (size_t r = 0; r < 3; ++r)
        {
            const vec3 row = to_float(rows.at(r));
            v.view.m[0][r] = row.x;
            v.view.m[1][r] = row.y;
            v.view.m[2][r] = row.z;
        }
        v.inverse_view = mat4::identity();
        for (size_t r = 0; r < 3; ++r)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                v.inverse_view.m[c][r] = v.view.m[r][c];
            }
        }
        v.eye = shot.eye;
        v.znear = ZNEAR;
        v.render_width = shot.width;
        v.render_height = shot.height;
        v.output_width = shot.width;
        v.output_height = shot.height;
        f.shadow_anchor = bounds.center;
        f.eye_from_anchor = to_float(shot.eye - bounds.center);
        return f;
    }

    // Draws mesh `mesh` with `material` moved to world position `at`.
    inline void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        const dvec3 &at,
        frame::DrawClass draw_class = frame::DrawClass::Opaque
    )
    {
        const vec3 t = to_float(at - f.view.eye);
        frame::InstanceTransform transform;
        transform.rows = { vec4{ 1.0f, 0.0f, 0.0f, t.x }, vec4{ 0.0f, 1.0f, 0.0f, t.y },
                           vec4{ 0.0f, 0.0f, 1.0f, t.z } };
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.draw_class = draw_class;
        f.draws.push_back(draw);
        f.instances.push_back(transform);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    inline frame::Light directional(const dvec3 &travel, float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        l.direction = to_float(normalize(travel));
        l.radiance = { radiance, radiance, radiance };
        l.range = std::numeric_limits<float>::infinity();
        return l;
    }

    inline frame::Light point(const frame::FrameDesc &f, const dvec3 &at, float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Point;
        l.position = to_float(at - f.view.eye);
        l.radiance = { radiance, radiance, radiance };
        l.range = std::numeric_limits<float>::infinity();
        return l;
    }

    inline frame::Light
    spot(const frame::FrameDesc &f, const dvec3 &at, const dvec3 &travel, float outer, float radiance)
    {
        frame::Light l = point(f, at, radiance);
        l.type = frame::LightType::Spot;
        l.direction = to_float(normalize(travel));
        l.outer_cone = outer;
        l.inner_cone = outer * 0.7f;
        return l;
    }

    // Gives light `light` its map, fitted to `bounds` as frame fits it. Call after adding the draws.
    inline void add_map(frame::FrameDesc &f, uint32_t light, const prep::WorldBounds &bounds)
    {
        frame::Light &l = f.lights.at(light);
        const dvec3 at = f.view.eye + to_dvec3(l.position) - bounds.center;
        const frame::ShadowLight placed{ l.type, at, normalize(to_dvec3(l.direction)),
                                         static_cast<double>(l.outer_cone) };
        const bool lifted = std::ranges::any_of(
            f.draws, [](const frame::Draw &draw) { return draw.casters != frame::CasterFaces::Both; }
        );
        frame::ShadowMap map = frame::fit_shadow_map(placed, bounds, lifted);
        map.light = light;
        l.shadow_map = static_cast<uint32_t>(f.shadow_maps.size());
        f.shadow_maps.push_back(map);
    }

    // An axis-aligned box of half extents `half` about the origin with face normals, wound
    // counterclockwise seen from outside, or from inside with inward normals.
    inline prep::PreparedPrimitive box(const dvec3 &half, bool inward = false)
    {
        // Per face its normal and two edges whose cross product is the normal.
        constexpr std::array<std::array<std::array<float, 3>, 3>, 6> faces = { {
            { { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } } },
            { { { -1, 0, 0 }, { 0, 0, 1 }, { 0, 1, 0 } } },
            { { { 0, 1, 0 }, { 0, 0, 1 }, { 1, 0, 0 } } },
            { { { 0, -1, 0 }, { 1, 0, 0 }, { 0, 0, 1 } } },
            { { { 0, 0, 1 }, { 1, 0, 0 }, { 0, 1, 0 } } },
            { { { 0, 0, -1 }, { 0, 1, 0 }, { 1, 0, 0 } } },
        } };
        const vec3 h = to_float(half);
        prep::PreparedPrimitive p;
        p.uvs.emplace_back();
        for (const auto &face : faces)
        {
            const vec3 n = { face[0][0], face[0][1], face[0][2] };
            const vec3 u = { face[1][0] * h.x, face[1][1] * h.y, face[1][2] * h.z };
            const vec3 v = { face[2][0] * h.x, face[2][1] * h.y, face[2][2] * h.z };
            const vec3 c = { n.x * h.x, n.y * h.y, n.z * h.z };
            const auto first = static_cast<uint32_t>(p.positions.size());
            p.positions.insert(p.positions.end(), { c - u - v, c + u - v, c + u + v, c - u + v });
            p.normals.insert(p.normals.end(), 4, inward ? n * -1.0f : n);
            p.uvs[0].insert(p.uvs[0].end(), { { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
            if (inward)
            {
                p.indices.insert(p.indices.end(), { first, first + 2, first + 1, first, first + 3, first + 2 });
            }
            else
            {
                p.indices.insert(p.indices.end(), { first, first + 1, first + 2, first, first + 2, first + 3 });
            }
        }
        return p;
    }

    // A square in the xz plane facing +Y, x and z in [-half, half], u along x and v along z.
    inline prep::PreparedPrimitive floor_quad(float half)
    {
        prep::PreparedPrimitive p;
        p.positions = { { -half, 0.0f, -half }, { -half, 0.0f, half }, { half, 0.0f, half }, { half, 0.0f, -half } };
        p.normals.assign(4, vec3{ 0.0f, 1.0f, 0.0f });
        p.uvs.emplace_back();
        for (const vec3 &q : p.positions)
        {
            const vec2 uv = { (q.x / (2.0f * half)) + 0.5f, (q.z / (2.0f * half)) + 0.5f };
            p.uvs[0].push_back(uv);
        }
        p.indices = { 0, 1, 2, 0, 2, 3 };
        return p;
    }

    // A unit sphere at the origin with outward normals, counterclockwise from outside.
    inline prep::PreparedPrimitive sphere(uint32_t rings, uint32_t segments)
    {
        prep::PreparedPrimitive p;
        for (uint32_t r = 0; r <= rings; ++r)
        {
            const double theta = PI * r / rings;
            for (uint32_t s = 0; s <= segments; ++s)
            {
                const double phi = 2.0 * PI * s / segments;
                const vec3 n = { static_cast<float>(std::sin(theta) * std::cos(phi)),
                                 static_cast<float>(std::cos(theta)),
                                 static_cast<float>(-std::sin(theta) * std::sin(phi)) };
                p.positions.push_back(n);
                p.normals.push_back(n);
            }
        }
        const uint32_t row = segments + 1;
        for (uint32_t r = 0; r < rings; ++r)
        {
            for (uint32_t s = 0; s < segments; ++s)
            {
                const uint32_t a = (r * row) + s;
                const uint32_t b = a + row;
                p.indices.insert(p.indices.end(), { a, b, b + 1, a, b + 1, a + 1 });
            }
        }
        return p;
    }

    inline prep::Material diffuse(float gray)
    {
        prep::Material m;
        m.base_color = { gray, gray, gray, 1.0f };
        m.metallic = 0.0f;
        m.roughness = 1.0f;
        return m;
    }

    // A material whose base color texture's alpha cuts a round hole of radius 0.25 in uv about
    // (0.5, 0.5), drawn masked.
    inline void add_holed_material(prep::PreparedScene &scene)
    {
        constexpr uint32_t size = 64;
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA8;
        image.srgb = true;
        image.linear = true;
        for (uint32_t s = size; s >= 1; s /= 2)
        {
            image.levels.push_back({ s, s, image.texels.size() });
            for (uint32_t y = 0; y < s; ++y)
            {
                for (uint32_t x = 0; x < s; ++x)
                {
                    const double u = (x + 0.5) / s;
                    const double v = (y + 0.5) / s;
                    const bool hole = std::hypot(u - 0.5, v - 0.5) < 0.25;
                    image.texels.insert(image.texels.end(), { 200, 200, 200, static_cast<uint8_t>(hole ? 0 : 255) });
                }
            }
        }
        image.texels.resize(image.texels.size() + prep::RGBA8_TAIL_BYTES);
        scene.images.push_back(std::move(image));
        scene.samplers.emplace_back();
        scene.textures.push_back({ static_cast<uint32_t>(scene.images.size() - 1),
                                   static_cast<uint32_t>(scene.samplers.size() - 1) });
        prep::Material m = diffuse(0.8f);
        m.base_color_texture.texture = static_cast<uint32_t>(scene.textures.size() - 1);
        m.opacity_source = prep::OpacitySource::ColorAlpha;
        m.alpha_class = prep::AlphaClass::Mask;
        scene.materials.push_back(m);
    }

    struct Box
    {
        dvec3 lo;
        dvec3 hi;

        [[nodiscard]] Box grown(double by) const { return { lo - dvec3{ by, by, by }, hi + dvec3{ by, by, by } }; }
    };

    inline Box box_at(const dvec3 &center, const dvec3 &half)
    {
        return { center - half, center + half };
    }

    // Where the segment from `a` along `d` for t in (t0, t1) enters `box`, by slabs.
    inline std::optional<double> enters(const dvec3 &a, const dvec3 &d, const Box &box, double t0, double t1)
    {
        const std::array<double, 3> origin = { a.x, a.y, a.z };
        const std::array<double, 3> dir = { d.x, d.y, d.z };
        const std::array<double, 3> lo = { box.lo.x, box.lo.y, box.lo.z };
        const std::array<double, 3> hi = { box.hi.x, box.hi.y, box.hi.z };
        double near = t0;
        double far = t1;
        for (size_t k = 0; k < 3; ++k)
        {
            if (std::abs(dir.at(k)) < 1e-12)
            {
                if (origin.at(k) < lo.at(k) || origin.at(k) > hi.at(k))
                {
                    return std::nullopt;
                }
                continue;
            }
            double ta = (lo.at(k) - origin.at(k)) / dir.at(k);
            double tb = (hi.at(k) - origin.at(k)) / dir.at(k);
            if (ta > tb)
            {
                std::swap(ta, tb);
            }
            near = std::max(near, ta);
            far = std::min(far, tb);
            if (near > far)
            {
                return std::nullopt;
            }
        }
        return near;
    }

    inline bool blocks(const dvec3 &from, const dvec3 &to, const Box &box)
    {
        return enters(from, to - from, box, 1e-9, 1.0 - 1e-9).has_value();
    }

    inline bool any_blocks(const dvec3 &from, const dvec3 &to, const std::vector<Box> &boxes, double grow)
    {
        return std::ranges::any_of(boxes, [&](const Box &b) { return blocks(from, to, b.grown(grow)); });
    }

    // The nearest of `boxes` along the ray, if any is nearer than `limit`.
    inline bool hits_first(const dvec3 &a, const dvec3 &d, const std::vector<Box> &boxes, double limit)
    {
        return std::ranges::any_of(boxes, [&](const Box &b) { return enters(a, d, b, 1e-9, limit).has_value(); });
    }

    inline bool rendered_maps(const render::Backend &backend)
    {
        return std::ranges::any_of(
            backend.stats().passes, [](const render::PassTime &p) { return std::string(p.pass) == "shadow maps"; }
        );
    }

    // The floor and box scene of the umbra, caching and ground tests: a floor 8 wide at y = 0 and
    // a unit box with its center at `box_center`.
    struct FloorBox
    {
        prep::PreparedScene scene;
        dvec3 box_center{ 0.0, 1.5, 0.0 };
        prep::WorldBounds bounds;

        explicit FloorBox(const dvec3 &center = { 0.0, 1.5, 0.0 }, bool with_floor = true) : box_center(center)
        {
            scene.meshes.push_back(mesh_of(floor_quad(4.0f)));
            scene.meshes.push_back(mesh_of(box({ 0.5, 0.5, 0.5 })));
            scene.materials = { diffuse(0.8f), diffuse(0.6f) };
            bounds = with_floor ? bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, center.y + 0.5, 4.0 })
                                : bounds_of(center - dvec3{ 0.5, 0.5, 0.5 }, center + dvec3{ 0.5, 0.5, 0.5 });
        }

        [[nodiscard]] frame::FrameDesc frame(const Shot &shot, bool with_floor = true) const
        {
            frame::FrameDesc f = frame_of(shot, bounds);
            if (with_floor)
            {
                add_draw(f, 0, 0, {});
            }
            add_draw(f, 1, 1, box_center);
            return f;
        }

        [[nodiscard]] Box caster() const { return box_at(box_center, { 0.5, 0.5, 0.5 }); }
    };

    // A box above a floor under a directional light straight down: two texels inside the shadow the
    // floor shows the ambient light alone, and four texels outside it shows exactly the image without
    // shadows.
    inline void umbra(render::Backend &backend)
    {
        const FloorBox world;
        const Shot shot{ { 0.0, 5.0, 4.0 }, { 0.0, 0.0, 0.0 } };
        upload(backend, world.scene);
        frame::FrameDesc f = world.frame(shot);
        f.lights.push_back(directional({ 0.0, -1.0, 0.0 }, 2.0f));
        f.lights.push_back(ambient(0.25f));
        const std::vector<uint8_t> unshadowed = bytes_of(backend.render(f));
        frame::FrameDesc ambient_only = f;
        ambient_only.lights.erase(ambient_only.lights.begin());
        const std::vector<uint8_t> dark = bytes_of(backend.render(ambient_only));
        f.look.shadows = true;
        add_map(f, 0, world.bounds);
        const std::vector<uint8_t> shadowed = bytes_of(backend.render(f));
        if (gpu_test::names_passes(backend))
        {
            ASSERT_TRUE(rendered_maps(backend));
        }

        const auto texel = static_cast<double>(f.shadow_maps[0].texel);
        size_t inside = 0;
        size_t outside = 0;
        for (uint32_t y = 0; y < shot.height; ++y)
        {
            for (uint32_t x = 0; x < shot.width; ++x)
            {
                const dvec3 d = shot.ray(x, y);
                if (d.y >= 0.0)
                {
                    continue;
                }
                const double t = -shot.eye.y / d.y;
                const dvec3 p = shot.eye + (d * t);
                if (std::max(std::abs(p.x), std::abs(p.z)) > 4.0 || hits_first(shot.eye, d, { world.caster() }, t))
                {
                    continue;
                }
                const double reach = std::max(std::abs(p.x), std::abs(p.z));
                const Pixel got = pixel_of(shadowed, shot.width, x, y);
                if (reach < 0.5 - (2.0 * texel))
                {
                    ++inside;
                    ASSERT_EQ(difference(got, pixel_of(dark, shot.width, x, y)), 0);
                }
                else if (reach > 0.5 + (4.0 * texel))
                {
                    ++outside;
                    ASSERT_EQ(difference(got, pixel_of(unshadowed, shot.width, x, y)), 0);
                }
            }
        }
        ASSERT_TRUE(inside > 200);
        ASSERT_TRUE(outside > 2000);
    }

    // A sphere lit by a directional light at 0, 30, 60 and 80 degrees from the view: every pixel whose
    // normal is at least 0.15 toward the light matches the image without shadows within a code.
    inline void acne(render::Backend &backend)
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(sphere(48, 96)));
        scene.materials = { diffuse(0.8f) };
        const prep::WorldBounds bounds = bounds_of({ -1.0, -1.0, -1.0 }, { 1.0, 1.0, 1.0 });
        const Shot shot{ { 0.0, 0.0, 3.5 }, { 0.0, 0.0, 0.0 }, 200, 200 };
        upload(backend, scene);
        double dirty = -1.0;
        for (const double degrees : { 0.0, 30.0, 60.0, 80.0 })
        {
            const double a = degrees * PI / 180.0;
            // Toward the viewer turned by `a` about +Y, a little from above.
            const dvec3 toward = normalize(dvec3{ std::sin(a), 0.3, std::cos(a) });
            frame::FrameDesc f = frame_of(shot, bounds);
            add_draw(f, 0, 0, {});
            f.lights.push_back(directional(-toward, 2.0f));
            const std::vector<uint8_t> plain = bytes_of(backend.render(f));
            f.look.shadows = true;
            add_map(f, 0, bounds);
            const std::vector<uint8_t> shadowed = bytes_of(backend.render(f));
            for (uint32_t y = 0; y < shot.height; ++y)
            {
                for (uint32_t x = 0; x < shot.width; ++x)
                {
                    const dvec3 d = shot.ray(x, y);
                    const double b = dot(shot.eye, d);
                    const double c = dot(shot.eye, shot.eye) - 1.0;
                    if ((b * b) - c < 1e-3)
                    {
                        continue;
                    }
                    const dvec3 n = shot.eye + (d * (-b - std::sqrt((b * b) - c)));
                    const double facing = dot(n, toward);
                    if (difference(pixel_of(shadowed, shot.width, x, y), pixel_of(plain, shot.width, x, y)) > 1)
                    {
                        dirty = std::max(dirty, facing);
                    }
                }
            }
        }
        std::printf("acne: smallest clean n.l %.3f\n", std::max(dirty, 0.0));
        ASSERT_TRUE(dirty < 0.15);
    }

    // A floor 20 times as long as wide with light along its length: the map's texels are far longer
    // than wide, and the floor still shades as without the map.
    inline void long_floor(render::Backend &backend)
    {
        prep::PreparedPrimitive strip = floor_quad(1.0f);
        for (vec3 &p : strip.positions)
        {
            p.z *= 20.0f;
        }
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(strip));
        scene.materials = { diffuse(0.8f) };
        const prep::WorldBounds bounds = bounds_of({ -1.0, 0.0, -20.0 }, { 1.0, 1.0, 20.0 });
        const Shot shot{ { 0.0, 3.0, 12.0 }, { 0.0, 0.0, 6.0 }, 320, 240 };
        upload(backend, scene);
        for (const double elevation : { 27.0, 45.0 })
        {
            frame::FrameDesc f = frame_of(shot, bounds);
            add_draw(f, 0, 0, {});
            const double a = elevation * PI / 180.0;
            f.lights.push_back(directional({ 0.0, -std::sin(a), -std::cos(a) }, 2.0f));
            const std::vector<uint8_t> plain = bytes_of(backend.render(f));
            f.look.shadows = true;
            add_map(f, 0, bounds);
            ASSERT_TRUE(bytes_of(backend.render(f)) == plain);
        }
    }

    // A closed room 8 by 4 by 4 about the origin, lit from inside.
    struct Room
    {
        prep::PreparedScene scene;
        prep::WorldBounds bounds = bounds_of({ -4.0, -2.0, -2.0 }, { 4.0, 2.0, 2.0 });
        std::vector<dvec3> occluders;
        static constexpr double HALF = 0.2; // of each occluder

        explicit Room(std::vector<dvec3> at) : occluders(std::move(at))
        {
            scene.meshes.push_back(mesh_of(box({ 4.0, 2.0, 2.0 }, true)));
            scene.meshes.push_back(mesh_of(box({ HALF, HALF, HALF })));
            scene.materials = { diffuse(0.8f), diffuse(0.5f) };
        }

        [[nodiscard]] frame::FrameDesc frame(const Shot &shot) const
        {
            frame::FrameDesc f = frame_of(shot, bounds);
            add_draw(f, 0, 0, {});
            for (const dvec3 &o : occluders)
            {
                add_draw(f, 1, 1, o);
            }
            return f;
        }

        [[nodiscard]] std::vector<Box> boxes() const
        {
            std::vector<Box> out;
            out.reserve(occluders.size());
            for (const dvec3 &o : occluders)
            {
                out.push_back(box_at(o, { HALF, HALF, HALF }));
            }
            return out;
        }

        // Within a few map texels of a second wall, the filter footprint reaches that wall, which is
        // nearer the light than the receiver's plane, and the corner darkens.
        [[nodiscard]] bool near_edge(const dvec3 &p) const
        {
            constexpr double margin = 0.1;
            const int walls = (std::abs(p.x) > bounds.max.x - margin ? 1 : 0) +
                              (std::abs(p.y) > bounds.max.y - margin ? 1 : 0) +
                              (std::abs(p.z) > bounds.max.z - margin ? 1 : 0);
            return walls > 1;
        }

        // Where the ray from `eye` along `d` leaves the room, with the wall's inward normal.
        [[nodiscard]] std::pair<dvec3, dvec3> wall_hit(const dvec3 &eye, const dvec3 &d) const
        {
            double best = std::numeric_limits<double>::infinity();
            dvec3 normal;
            const std::array<double, 3> e = { eye.x, eye.y, eye.z };
            const std::array<double, 3> dir = { d.x, d.y, d.z };
            const std::array<double, 3> hi = { bounds.max.x, bounds.max.y, bounds.max.z };
            for (size_t k = 0; k < 3; ++k)
            {
                if (std::abs(dir.at(k)) < 1e-12)
                {
                    continue;
                }
                const double wall = dir.at(k) > 0.0 ? hi.at(k) : -hi.at(k);
                const double t = (wall - e.at(k)) / dir.at(k);
                if (t > 0.0 && t < best)
                {
                    best = t;
                    std::array<double, 3> n{};
                    n.at(k) = dir.at(k) > 0.0 ? -1.0 : 1.0;
                    normal = { n[0], n[1], n[2] };
                }
            }
            return { eye + (d * best), normal };
        }
    };

    // The cube face, in +X -X +Y -Y +Z -Z order, that holds direction `d`.
    inline size_t face_of(const dvec3 &d)
    {
        const double ax = std::abs(d.x);
        const double ay = std::abs(d.y);
        const double az = std::abs(d.z);
        if (ax >= ay && ax >= az)
        {
            return d.x >= 0.0 ? 0 : 1;
        }
        if (ay >= az)
        {
            return d.y >= 0.0 ? 2 : 3;
        }
        return d.z >= 0.0 ? 4 : 5;
    }

    // Counts of the pixels a room check verified.
    struct RoomCounts
    {
        std::array<size_t, 6> shadow{}; // per cube face of the direction from the light
        size_t lit = 0;
        size_t lit_at_seams = 0; // lit pixels within a few degrees of a cube face boundary
    };

    // Renders the room from `shot` with light 0 at `light` and its map, and checks each wall pixel
    // whose path to the light passes well inside an occluder against the image with ambient light
    // alone, and each one whose path passes well clear of all and faces the light against the image
    // without shadows.
    inline void check_room(
        render::Backend &backend,
        const Room &room,
        const Shot &shot,
        const frame::Light &light,
        const dvec3 &at,
        RoomCounts &counts
    )
    {
        frame::FrameDesc f = room.frame(shot);
        frame::Light placed = light;
        placed.position = to_float(at - shot.eye);
        f.lights = { placed, ambient(0.1f) };
        const std::vector<uint8_t> plain = bytes_of(backend.render(f));
        frame::FrameDesc dark_frame = f;
        dark_frame.lights.erase(dark_frame.lights.begin());
        const std::vector<uint8_t> dark = bytes_of(backend.render(dark_frame));
        f.look.shadows = true;
        add_map(f, 0, room.bounds);
        const std::vector<uint8_t> shadowed = bytes_of(backend.render(f));
        const std::vector<Box> boxes = room.boxes();
        for (uint32_t y = 0; y < shot.height; ++y)
        {
            for (uint32_t x = 0; x < shot.width; ++x)
            {
                const dvec3 d = shot.ray(x, y);
                const auto [p, n] = room.wall_hit(shot.eye, d);
                if (hits_first(shot.eye, d, boxes, length(p - shot.eye)))
                {
                    continue;
                }
                const Pixel got = pixel_of(shadowed, shot.width, x, y);
                const dvec3 from_light = p - at;
                if (any_blocks(p, at, boxes, -0.06))
                {
                    ASSERT_EQ(difference(got, pixel_of(dark, shot.width, x, y)), 0);
                    ++counts.shadow.at(face_of(from_light));
                }
                else if (!any_blocks(p, at, boxes, 0.1) && dot(n, normalize(-from_light)) >= 0.3 && !room.near_edge(p))
                {
                    ASSERT_EQ(difference(got, pixel_of(plain, shot.width, x, y)), 0);
                    ++counts.lit;
                    const std::array<double, 3> a = { std::abs(from_light.x), std::abs(from_light.y),
                                                      std::abs(from_light.z) };
                    const double top = std::max({ a[0], a[1], a[2] });
                    const double second = a[0] + a[1] + a[2] - top - std::min({ a[0], a[1], a[2] });
                    counts.lit_at_seams += top - second < 0.05 * top ? 1U : 0U;
                }
            }
        }
    }

    // A point light in a closed room with a small occluder toward each face of its cube map, and a
    // spot of 45 degrees with a perspective map: every shadow lands where the occluders project, and
    // walls across cube face boundaries away from the occluders stay lit.
    inline void spot_and_point(render::Backend &backend)
    {
        const Room room({ { 1.5, 0.2, 0.1 },
                          { -1.5, -0.1, 0.2 },
                          { 0.2, 1.0, -0.1 },
                          { -0.2, -1.0, 0.2 },
                          { 0.1, -0.2, 1.0 },
                          { 0.3, 0.1, -1.0 } });
        upload(backend, room.scene);
        frame::Light light;
        light.radiance = { 4.0f, 4.0f, 4.0f };
        light.range = std::numeric_limits<float>::infinity();
        RoomCounts counts;
        const std::array<Shot, 6> shots = {
            Shot{ { -3.0, 0.8, 0.8 }, { 4.0, 0.0, 0.0 } },   Shot{ { 3.0, -0.8, -0.8 }, { -4.0, 0.0, 0.0 } },
            Shot{ { 2.5, -1.5, 1.5 }, { 0.4, 2.0, -0.2 } },  Shot{ { -2.5, 1.5, -1.5 }, { -0.4, -2.0, 0.4 } },
            Shot{ { -2.0, 1.2, -1.6 }, { 0.2, -0.4, 2.0 } }, Shot{ { 2.0, -1.2, 1.6 }, { 0.6, 0.2, -2.0 } }
        };
        for (const Shot &shot : shots)
        {
            check_room(backend, room, shot, light, {}, counts);
        }
        for (const size_t s : counts.shadow)
        {
            ASSERT_TRUE(s > 20);
        }
        ASSERT_TRUE(counts.lit > 5000);
        ASSERT_TRUE(counts.lit_at_seams > 50);

        const Room spot_room({ { 0.3, 0.6, 0.2 } });
        upload(backend, spot_room.scene);
        frame::Light cone = light;
        cone.type = frame::LightType::Spot;
        cone.direction = { 0.0f, -1.0f, 0.0f };
        cone.outer_cone = static_cast<float>(PI / 4.0);
        cone.inner_cone = 0.5f;
        RoomCounts spot_counts;
        check_room(
            backend, spot_room, Shot{ { -3.0, 1.0, 1.5 }, { 0.5, -2.0, 0.0 } }, cone, { 0.0, 1.8, 0.0 }, spot_counts
        );
        ASSERT_TRUE(spot_counts.shadow[3] > 100);
        ASSERT_TRUE(spot_counts.lit > 2000);
    }

    // Fails unless every pixel of `f` whose ray meets the floor square at y = 0 of half extent `half`,
    // or every pixel for no `half`, looks as if light 0 did not exist. `f` has light 0's map.
    inline void expect_dark(render::Backend &backend, const frame::FrameDesc &f, const Shot &shot, double half)
    {
        frame::FrameDesc unlit = f;
        unlit.lights[0].radiance = {};
        const std::vector<uint8_t> dark = bytes_of(backend.render(unlit));
        frame::FrameDesc open = f;
        open.lights[0].shadow_map = scene::NONE;
        const std::vector<uint8_t> plain = bytes_of(backend.render(open));
        const std::vector<uint8_t> shadowed = bytes_of(backend.render(f));
        size_t reached = 0;
        for (uint32_t y = 0; y < shot.height; ++y)
        {
            for (uint32_t x = 0; x < shot.width; ++x)
            {
                const dvec3 d = shot.ray(x, y);
                const dvec3 p = shot.eye + (d * (-shot.eye.y / d.y));
                if (half > 0.0 && (d.y >= 0.0 || std::max(std::abs(p.x), std::abs(p.z)) > half))
                {
                    continue;
                }
                const Pixel want = pixel_of(dark, shot.width, x, y);
                reached += difference(pixel_of(plain, shot.width, x, y), want) > 0 ? 1U : 0U;
                ASSERT_EQ(difference(pixel_of(shadowed, shot.width, x, y), want), 0);
            }
        }
        ASSERT_TRUE(reached > 2000);
    }

    // Lights whose every ray meets a blocker right in front of them light nothing, also where a map
    // ends: at the edges of a cube's faces, and at the rim of a spot's cone. The cones end hard,
    // since a soft rim is too dim to show a leak, and shine straight down and tilted.
    inline void full_shadow_has_no_lit_lines(render::Backend &backend)
    {
        const Room room({ {} });
        upload(backend, room.scene);
        for (const double outer : { 0.0, 80.0 })
        {
            for (const dvec3 &target : { dvec3{ 4.0, -0.5, -2.0 }, dvec3{ -4.0, 2.0, 2.0 }, dvec3{ 1.0, -2.0, -2.0 } })
            {
                const Shot shot{ -target * 0.45, target, 320, 240 };
                frame::FrameDesc f = room.frame(shot);
                f.lights = { outer > 0.0 ? spot(f, {}, target, static_cast<float>(outer * PI / 180.0), 20.0f)
                                         : point(f, {}, 20.0f) };
                f.look.shadows = true;
                add_map(f, 0, room.bounds);
                expect_dark(backend, f, shot, 0.0);
            }
        }

        // The cone touches the map's edge where the rim is farthest along an axis of the map, here
        // toward -Z. The normal offset carries receivers over the edge there, farther on a wide
        // cone and on a floor turned away from the light.
        constexpr double half = 16.0;
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(floor_quad(static_cast<float>(half))));
        scene.materials = { diffuse(0.8f) };
        const prep::WorldBounds bounds = bounds_of({ -half, 0.0, -half }, { half, 2.9, half });
        upload(backend, scene);
        for (const double outer : { 20.0, 45.0, 60.0 })
        {
            for (const double tilt : { 0.0, 15.0 })
            {
                const dvec3 rim{ 0.0, 0.0, -3.0 * std::tan((outer + tilt) * PI / 180.0) };
                const Shot shot{ rim + dvec3{ 0.0, 1.5, 1.0 }, rim, 320, 240 };
                frame::FrameDesc f = frame_of(shot, bounds);
                add_draw(f, 0, 0, {});
                add_draw(f, 0, 0, { 0.0, 2.9, 0.0 });
                const dvec3 travel{ 0.0, -std::cos(tilt * PI / 180.0), -std::sin(tilt * PI / 180.0) };
                f.lights = { spot(f, { 0.0, 3.0, 0.0 }, travel, static_cast<float>(outer * PI / 180.0), 100.0f) };
                f.lights[0].inner_cone = f.lights[0].outer_cone * 0.999f;
                f.look.shadows = true;
                add_map(f, 0, bounds);
                expect_dark(backend, f, shot, half);
            }
        }
    }

    // A masked square with a round hole over a floor under a light straight down: the square casts a
    // shadow and its hole a lit disc.
    inline void masked_caster(render::Backend &backend)
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(floor_quad(4.0f)));
        scene.meshes.push_back(mesh_of(floor_quad(1.0f)));
        scene.materials = { diffuse(0.8f) };
        add_holed_material(scene);
        const prep::WorldBounds bounds = bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, 2.5, 4.0 });
        // Low enough that the square hides none of its shadow.
        const Shot shot{ { 0.0, 3.0, 6.0 }, { 0.0, 0.0, -1.0 }, 200, 160 };
        upload(backend, scene);
        frame::FrameDesc f = frame_of(shot, bounds);
        add_draw(f, 0, 0, {});
        add_draw(f, 1, 1, { 0.0, 2.5, 0.0 }, frame::DrawClass::Mask);
        f.lights = { directional({ 0.0, -1.0, 0.0 }, 2.0f), ambient(0.2f) };
        const std::vector<uint8_t> plain = bytes_of(backend.render(f));
        frame::FrameDesc dark_frame = f;
        dark_frame.lights.erase(dark_frame.lights.begin());
        const std::vector<uint8_t> dark = bytes_of(backend.render(dark_frame));
        f.look.shadows = true;
        add_map(f, 0, bounds);
        const std::vector<uint8_t> shadowed = bytes_of(backend.render(f));
        size_t holes = 0;
        size_t shadows = 0;
        for (uint32_t y = 0; y < shot.height; ++y)
        {
            for (uint32_t x = 0; x < shot.width; ++x)
            {
                const dvec3 d = shot.ray(x, y);
                // Floor pixels the square hides are skipped: through the hole they are not.
                const double over = (2.5 - shot.eye.y) / d.y;
                const dvec3 q = shot.eye + (d * over);
                const double hole = std::hypot(q.x, q.z);
                if (std::max(std::abs(q.x), std::abs(q.z)) < 1.0 && hole > 0.45)
                {
                    continue;
                }
                const dvec3 p = shot.eye + (d * (-shot.eye.y / d.y));
                const double r = std::hypot(p.x, p.z);
                const Pixel got = pixel_of(shadowed, shot.width, x, y);
                if (r < 0.4)
                {
                    ++holes;
                    ASSERT_EQ(difference(got, pixel_of(plain, shot.width, x, y)), 0);
                }
                else if (r > 0.6 && std::max(std::abs(p.x), std::abs(p.z)) < 0.9)
                {
                    ++shadows;
                    ASSERT_EQ(difference(got, pixel_of(dark, shot.width, x, y)), 0);
                }
            }
        }
        ASSERT_TRUE(holes > 100);
        ASSERT_TRUE(shadows > 100);
    }

    // The derived environment light of a sky with a sun: outside the box's shadow the floor matches the
    // image without shadows within a code, and inside it the environment with its ambient part as the
    // whole diffuse term. `below` looks at the floor from under it, where a double-sided one is lit from
    // behind.
    inline void derived_light(render::Backend &backend, FloorBox world, bool below)
    {
        const prep::Environment &sun = render_test::sun_environment();
        ASSERT_TRUE(sun.light_color.y > 0.0f);
        prep::Environment ambient_part = sun;
        ambient_part.irradiance = sun.ambient;
        world.scene.environments = { sun, ambient_part };
        world.scene.brdf_table = prep::brdf_table(nullptr);
        const Shot shot{ { 0.0, below ? -5.0 : 5.0, 4.0 }, { 0.0, 0.0, 0.0 }, 320, 240 };
        upload(backend, world.scene);
        frame::FrameDesc f = world.frame(shot);
        f.look.environment = 0;
        const std::vector<uint8_t> plain = bytes_of(backend.render(f));
        frame::FrameDesc split = f;
        split.look.environment = 1;
        const std::vector<uint8_t> dark = bytes_of(backend.render(split));
        f.look.shadows = true;
        f.derived_light = true;
        const dvec3 toward = normalize(to_dvec3(sun.light_direction));
        f.shadow_maps.push_back(
            frame::fit_shadow_map(frame::ShadowLight{ frame::LightType::Directional, {}, -toward, 0.0 }, world.bounds)
        );
        const std::vector<uint8_t> shadowed = bytes_of(backend.render(f));
        size_t inside = 0;
        size_t outside = 0;
        for (uint32_t y = 0; y < shot.height; ++y)
        {
            for (uint32_t x = 0; x < shot.width; ++x)
            {
                const dvec3 d = shot.ray(x, y);
                const dvec3 p = shot.eye + (d * (-shot.eye.y / d.y));
                if ((d.y >= 0.0) != below || std::max(std::abs(p.x), std::abs(p.z)) > 4.0 ||
                    hits_first(shot.eye, d, { world.caster() }, length(p - shot.eye)))
                {
                    continue;
                }
                const Pixel got = pixel_of(shadowed, shot.width, x, y);
                const dvec3 far = p + (toward * 20.0);
                if (blocks(p, far, world.caster().grown(-0.08)))
                {
                    ++inside;
                    ASSERT_TRUE(difference(got, pixel_of(dark, shot.width, x, y)) <= 1);
                }
                else if (!blocks(p, far, world.caster().grown(0.08)))
                {
                    ++outside;
                    ASSERT_TRUE(difference(got, pixel_of(plain, shot.width, x, y)) <= 1);
                }
            }
        }
        ASSERT_TRUE(inside > 500);
        ASSERT_TRUE(outside > 20000);
    }

    // The same for a floor with a rough diffuse lobe and for one that light passes through, from both sides.
    inline void derived_light(render::Backend &backend)
    {
        derived_light(backend, FloorBox{}, false);
        FloorBox rough;
        render_test::add_layer(
            rough.scene.materials[0], prep::Layer::DiffuseRoughness, prep::DiffuseRoughnessParams{ .roughness = 1.0f },
            rough.scene
        );
        derived_light(backend, rough, false);
        FloorBox sheet;
        sheet.scene.materials[0].double_sided = true;
        render_test::add_layer(
            sheet.scene.materials[0], prep::Layer::DiffuseTransmission,
            prep::DiffuseTransmissionParams{ .factor = 0.7f }, sheet.scene
        );
        derived_light(backend, sheet, false);
        derived_light(backend, sheet, true);
    }

    // The ground under the box world.
    inline void put_ground(frame::FrameDesc &f, const prep::WorldBounds &bounds)
    {
        f.ground.on = true;
        f.ground.center = to_float(dvec3{ bounds.center.x, bounds.min.y, bounds.center.z } - f.view.eye);
        f.ground.half_extent = static_cast<float>(4.0 * bounds.radius);
    }

    // A box on the ground under a directional and an ambient light: in the umbra the catcher keeps the
    // ambient light's share of the background, far outside it shows exactly the background; from below
    // it is not drawn; with a transparent background its alpha is the shadow amount.
    inline void ground(render::Backend &backend)
    {
        const FloorBox world({ 0.0, 0.5, 0.0 }, false);
        const Shot shot{ { 0.0, 4.0, 5.0 }, { 0.0, 0.0, 0.0 }, 320, 240 };
        upload(backend, world.scene);
        const dvec3 travel = normalize(dvec3{ 0.5, -1.0, 0.3 });
        frame::FrameDesc f = world.frame(shot, false);
        f.look.background_colors = { vec3{ 0.6f, 0.5f, 0.4f }, vec3{ 0.6f, 0.5f, 0.4f } };
        f.lights = { directional(travel, 2.0f), ambient(0.2f) };
        f.look.shadows = true;
        add_map(f, 0, world.bounds);
        const std::vector<uint8_t> bare = bytes_of(backend.render(f));
        put_ground(f, world.bounds);
        const std::vector<uint8_t> grounded = bytes_of(backend.render(f));
        frame::FrameDesc clear = f;
        clear.look.transparent_background = true;
        const std::vector<uint8_t> transparent = bytes_of(backend.render(clear));

        // The plane's irradiance from the ambient light is PI times its radiance, from the directional
        // light its radiance times the cosine. The catcher scales the background in linear light.
        const double ambient_share = (PI * 0.2) / ((PI * 0.2) + (2.0 * -travel.y));
        const auto shaded = [&](uint8_t code)
        {
            const double c = code / 255.0;
            const double linear = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
            const double kept = ambient_share * linear;
            return 255.0 * (kept <= 0.0031308 ? kept * 12.92 : (1.055 * std::pow(kept, 1.0 / 2.4)) - 0.055);
        };
        size_t umbra = 0;
        size_t outside = 0;
        size_t partial = 0;
        for (uint32_t y = 0; y < shot.height; ++y)
        {
            for (uint32_t x = 0; x < shot.width; ++x)
            {
                const dvec3 d = shot.ray(x, y);
                const dvec3 p = shot.eye + (d * (-shot.eye.y / d.y));
                if (d.y >= 0.0 || hits_first(shot.eye, d, { world.caster() }, length(p - shot.eye)))
                {
                    continue;
                }
                const Pixel got = pixel_of(grounded, shot.width, x, y);
                const Pixel alpha = pixel_of(transparent, shot.width, x, y);
                const dvec3 far = p - (travel * 20.0);
                if (blocks(p, far, world.caster().grown(-0.06)))
                {
                    ++umbra;
                    const Pixel background = pixel_of(bare, shot.width, x, y);
                    for (size_t c = 0; c < 3; ++c)
                    {
                        ASSERT_NEAR(static_cast<double>(got.at(c)), shaded(background.at(c)), 1.5);
                    }
                    ASSERT_NEAR(static_cast<double>(alpha[3]), 255.0 * (1.0 - ambient_share), 1.0);
                }
                else if (!blocks(p, far, world.caster().grown(0.06)))
                {
                    ++outside;
                    ASSERT_EQ(difference(got, pixel_of(bare, shot.width, x, y)), 0);
                    ASSERT_EQ(alpha[3], uint8_t{ 0 });
                }
                else
                {
                    partial += alpha[3] > 0 && alpha[3] < 255 ? 1U : 0U;
                }
            }
        }
        ASSERT_TRUE(umbra > 200);
        ASSERT_TRUE(outside > 5000);
        ASSERT_TRUE(partial > 0);

        // From below the plane is culled.
        const Shot below{ { 0.0, -3.0, 4.0 }, { 0.0, 1.0, 0.0 } };
        frame::FrameDesc under = world.frame(below, false);
        under.lights = f.lights;
        under.look = f.look;
        add_map(under, 0, world.bounds);
        const std::vector<uint8_t> under_bare = bytes_of(backend.render(under));
        put_ground(under, world.bounds);
        ASSERT_TRUE(bytes_of(backend.render(under)) == under_bare);
    }

    // The environment background shows through the lit catcher as it does without it.
    inline void ground_over_the_environment(render::Backend &backend)
    {
        FloorBox world({ 0.0, 0.5, 0.0 }, false);
        world.scene.environments = { render_test::sun_environment() };
        world.scene.brdf_table = prep::brdf_table(nullptr);
        const Shot shot{ { 0.0, 4.0, 5.0 }, { 0.0, 0.0, 0.0 } };
        upload(backend, world.scene);
        frame::FrameDesc f = world.frame(shot, false);
        f.look.environment = 0;
        f.look.background = frame::Background::Environment;
        const std::vector<uint8_t> bare = bytes_of(backend.render(f));
        put_ground(f, world.bounds);
        // Without a shadowing light the catcher's s is 1 - ao = 0.
        ASSERT_TRUE(bytes_of(backend.render(f)) == bare);
    }

    // The queries treat the ground as background.
    inline void ground_pick(render::Backend &backend)
    {
        const FloorBox world({ 0.0, 0.5, 0.0 }, false);
        const Shot shot{ { 0.0, 4.0, 5.0 }, { 0.0, 0.0, 0.0 } };
        upload(backend, world.scene);
        frame::FrameDesc f = world.frame(shot, false);
        f.lights = { directional({ 0.5, -1.0, 0.3 }, 2.0f) };
        put_ground(f, world.bounds);
        static_cast<void>(backend.render(f));
        // The bottom row looks at the ground in front of the box, the middle at the box.
        const uint32_t x = shot.width / 2;
        ASSERT_FALSE(backend.id_at(x, shot.height - 1).has_value());
        ASSERT_TRUE(std::isinf(backend.depth_at(x, shot.height - 1)));
        ASSERT_TRUE(backend.id_at(x, shot.height / 2).has_value());
        ASSERT_TRUE(std::isfinite(backend.depth_at(x, shot.height / 2)));
    }

    // A floor, a box, a sphere and a masked square under a directional light, a point light and a
    // spot of 45 degrees, all with maps, and the ground.
    struct Busy
    {
        prep::PreparedScene scene;
        prep::WorldBounds bounds = bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, 3.0, 4.0 });

        Busy()
        {
            scene.meshes.push_back(mesh_of(floor_quad(4.0f)));
            scene.meshes.push_back(mesh_of(box({ 0.5, 0.5, 0.5 })));
            scene.meshes.push_back(mesh_of(sphere(24, 48)));
            scene.meshes.push_back(mesh_of(floor_quad(0.8f)));
            scene.materials = { diffuse(0.8f), diffuse(0.6f) };
            add_holed_material(scene);
        }

        [[nodiscard]] frame::FrameDesc frame(uint32_t width, uint32_t height) const
        {
            frame::FrameDesc f = frame_of(Shot{ { 1.0, 5.0, 6.0 }, { 0.0, 0.5, 0.0 }, width, height }, bounds);
            f.look.tone_mapper = frame::ToneMapper::KhronosNeutral;
            add_draw(f, 0, 0, {});
            add_draw(f, 1, 1, { -1.2, 0.5, 0.3 });
            add_draw(f, 2, 1, { 1.3, 1.0, -0.6 });
            add_draw(f, 3, 2, { 0.2, 1.6, 1.4 }, frame::DrawClass::Mask);
            f.lights = { directional({ 0.4, -1.0, -0.3 }, 1.5f), point(f, { 0.5, 2.6, 1.8 }, 3.0f),
                         spot(f, { -2.0, 2.8, -1.0 }, { 0.5, -1.0, 0.3 }, static_cast<float>(PI / 4.0), 4.0f),
                         ambient(0.1f) };
            f.look.shadows = true;
            for (uint32_t l = 0; l < 3; ++l)
            {
                add_map(f, l, bounds);
            }
            put_ground(f, bounds);
            return f;
        }
    };

    // A frame without maps frees them; a map of another kind or size replaces the storage. The memory
    // the maps hold is what the backend's target budget loses to them.
    inline void memory(render::Backend &backend)
    {
        const FloorBox world;
        render_test::upload(backend, world.scene);
        const Shot shot{ { 0.0, 5.0, 4.0 }, { 0.0, 0.0, 0.0 } };
        frame::FrameDesc f = world.frame(shot);
        f.lights.push_back(directional({ 0.0, -1.0, 0.0 }, 1.0f));
        f.lights.push_back(point(f, { 0.0, 3.0, 0.0 }, 1.0f));
        f.lights.push_back(spot(f, { 0.0, 3.0, 0.0 }, { 0.0, -1.0, 0.0 }, 0.6f, 1.0f));
        const auto with_map = [&](uint32_t light)
        {
            frame::FrameDesc g = f;
            g.look.shadows = true;
            add_map(g, light, world.bounds);
            return g;
        };
        const frame::FrameDesc orthographic = with_map(0);
        const frame::FrameDesc cube = with_map(1);
        const frame::FrameDesc perspective = with_map(2);
        const auto held = [&](const frame::FrameDesc &frame)
        {
            static_cast<void>(backend.render(frame));
            return backend.limits(frame.look).target_budget;
        };

        const uint64_t none = held(f);
        ASSERT_EQ(none - held(orthographic), uint64_t{ 2048 } * 2048 * 4);
        ASSERT_EQ(held(f), none);
        ASSERT_EQ(none - held(orthographic), uint64_t{ 2048 } * 2048 * 4);
        ASSERT_EQ(none - held(cube), uint64_t{ 6 } * 512 * 512 * 4);
        ASSERT_EQ(none - held(perspective), uint64_t{ 1024 } * 1024 * 4);
        ASSERT_EQ(held(f), none);
    }
} // namespace shadow_cases
