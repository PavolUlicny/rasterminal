#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/shadows.h"
#include "src/render/image.h"
#include "src/scene/image.h"
#include "src/scene/types.h"
#include "tests/render/gpu_test.h"

#include "rasterminal_tests_shaders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

// The host references are double and need IEEE results (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace
{
    using Pixel = std::array<uint8_t, 4>;

    constexpr double PI = std::numbers::pi;
    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;

    void upload(render::Backend &backend, const prep::PreparedScene &scene)
    {
        platform::Progress progress;
        backend.upload(scene, progress);
    }

    // Rows packed tightly, whatever the image's stride.
    std::vector<uint8_t> bytes_of(const render::Image &image)
    {
        std::vector<uint8_t> out(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            std::memcpy(out.data() + (size_t{ y } * image.width * 4), image.row(y), size_t{ image.width } * 4);
        }
        return out;
    }

    Pixel pixel_of(const std::vector<uint8_t> &image, uint32_t width, uint32_t x, uint32_t y)
    {
        const size_t at = ((size_t{ y } * width) + x) * 4;
        return { image[at], image[at + 1], image[at + 2], image[at + 3] };
    }

    // The largest channel difference between two pixels.
    int difference(const Pixel &a, const Pixel &b)
    {
        int worst = 0;
        for (size_t c = 0; c < 4; ++c)
        {
            worst = std::max(worst, std::abs(static_cast<int>(a.at(c)) - static_cast<int>(b.at(c))));
        }
        return worst;
    }

    vec3 to_float(const dvec3 &v)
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
    frame::FrameDesc frame_of(const Shot &shot, const prep::WorldBounds &bounds)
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
    void add_draw(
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

    frame::Light directional(const dvec3 &travel, float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        l.direction = to_float(normalize(travel));
        l.radiance = { radiance, radiance, radiance };
        l.range = std::numeric_limits<float>::infinity();
        return l;
    }

    frame::Light point(const frame::FrameDesc &f, const dvec3 &at, float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Point;
        l.position = to_float(at - f.view.eye);
        l.radiance = { radiance, radiance, radiance };
        l.range = std::numeric_limits<float>::infinity();
        return l;
    }

    frame::Light spot(const frame::FrameDesc &f, const dvec3 &at, const dvec3 &travel, float outer, float radiance)
    {
        frame::Light l = point(f, at, radiance);
        l.type = frame::LightType::Spot;
        l.direction = to_float(normalize(travel));
        l.outer_cone = outer;
        l.inner_cone = outer * 0.7f;
        return l;
    }

    frame::Light ambient(float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Ambient;
        l.radiance = { radiance, radiance, radiance };
        return l;
    }

    // Gives light `light` its map, fitted to `bounds` as frame fits it.
    void add_map(frame::FrameDesc &f, uint32_t light, const prep::WorldBounds &bounds)
    {
        frame::Light &l = f.lights.at(light);
        const dvec3 at = f.view.eye + to_dvec3(l.position) - bounds.center;
        const frame::ShadowLight placed{ l.type, at, normalize(to_dvec3(l.direction)),
                                         static_cast<double>(l.outer_cone) };
        frame::ShadowMap map = frame::fit_shadow_map(placed, bounds);
        map.light = light;
        l.shadow_map = static_cast<uint32_t>(f.shadow_maps.size());
        f.shadow_maps.push_back(map);
    }

    prep::WorldBounds bounds_of(const dvec3 &lo, const dvec3 &hi)
    {
        prep::WorldBounds b;
        b.min = lo;
        b.max = hi;
        b.center = (lo + hi) * 0.5;
        b.radius = length(hi - lo) * 0.5;
        return b;
    }

    prep::PreparedMesh mesh_of(prep::PreparedPrimitive primitive)
    {
        primitive.vertex_count = primitive.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // An axis-aligned box of half extents `half` about the origin with face normals, wound
    // counterclockwise seen from outside, or from inside with inward normals.
    prep::PreparedPrimitive box(const dvec3 &half, bool inward = false)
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
    prep::PreparedPrimitive floor_quad(float half)
    {
        prep::PreparedPrimitive p;
        p.positions = { { -half, 0.0f, -half }, { -half, 0.0f, half }, { half, 0.0f, half }, { half, 0.0f, -half } };
        p.normals.assign(4, vec3{ 0.0f, 1.0f, 0.0f });
        p.uvs.emplace_back();
        for (const vec3 &q : p.positions)
        {
            p.uvs[0].emplace_back((q.x / (2.0f * half)) + 0.5f, (q.z / (2.0f * half)) + 0.5f);
        }
        p.indices = { 0, 1, 2, 0, 2, 3 };
        return p;
    }

    // A unit sphere at the origin with outward normals, counterclockwise from outside.
    prep::PreparedPrimitive sphere(uint32_t rings, uint32_t segments)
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

    prep::Material diffuse(float gray)
    {
        prep::Material m;
        m.base_color = { gray, gray, gray, 1.0f };
        m.metallic = 0.0f;
        m.roughness = 1.0f;
        return m;
    }

    // A material whose base color texture's alpha cuts a round hole of radius 0.25 in uv about
    // (0.5, 0.5), drawn masked.
    void add_holed_material(prep::PreparedScene &scene)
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

    Box box_at(const dvec3 &center, const dvec3 &half)
    {
        return { center - half, center + half };
    }

    // Where the segment from `a` along `d` for t in (t0, t1) enters `box`, by slabs.
    std::optional<double> enters(const dvec3 &a, const dvec3 &d, const Box &box, double t0, double t1)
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

    bool blocks(const dvec3 &from, const dvec3 &to, const Box &box)
    {
        return enters(from, to - from, box, 1e-9, 1.0 - 1e-9).has_value();
    }

    bool any_blocks(const dvec3 &from, const dvec3 &to, const std::vector<Box> &boxes, double grow)
    {
        return std::ranges::any_of(boxes, [&](const Box &b) { return blocks(from, to, b.grown(grow)); });
    }

    // The nearest of `boxes` along the ray, if any is nearer than `limit`.
    bool hits_first(const dvec3 &a, const dvec3 &d, const std::vector<Box> &boxes, double limit)
    {
        return std::ranges::any_of(boxes, [&](const Box &b) { return enters(a, d, b, 1e-9, limit).has_value(); });
    }

    // The world width of one texel of map 0 (an orthographic one).
    double texel_of(const frame::ShadowMap &map)
    {
        const mat4 &m = map.view_projection[0];
        const double row =
            std::hypot(static_cast<double>(m.m[0][0]), static_cast<double>(m.m[1][0]), static_cast<double>(m.m[2][0]));
        return 2.0 / (map.size * row);
    }

    bool rendered_maps(const render::Backend &backend)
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
} // namespace

// A box above a floor under a directional light straight down: two texels inside the shadow the
// floor shows the ambient light alone, and four texels outside it shows exactly the image without
// shadows.
TEST(gpu_shadows, umbra)
{
    const FloorBox world;
    const Shot shot{ { 0.0, 5.0, 4.0 }, { 0.0, 0.0, 0.0 } };
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, world.scene);
    frame::FrameDesc f = world.frame(shot);
    f.lights.push_back(directional({ 0.0, -1.0, 0.0 }, 2.0f));
    f.lights.push_back(ambient(0.25f));
    const std::vector<uint8_t> unshadowed = bytes_of(gpu.render(f));
    frame::FrameDesc ambient_only = f;
    ambient_only.lights.erase(ambient_only.lights.begin());
    const std::vector<uint8_t> dark = bytes_of(gpu.render(ambient_only));
    f.look.shadows = true;
    add_map(f, 0, world.bounds);
    const std::vector<uint8_t> shadowed = bytes_of(gpu.render(f));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(rendered_maps(gpu));
    }

    const double texel = texel_of(f.shadow_maps[0]);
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
TEST(gpu_shadows, acne)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere(48, 96)));
    scene.materials = { diffuse(0.8f) };
    const prep::WorldBounds bounds = bounds_of({ -1.0, -1.0, -1.0 }, { 1.0, 1.0, 1.0 });
    const Shot shot{ { 0.0, 0.0, 3.5 }, { 0.0, 0.0, 0.0 }, 200, 200 };
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    double dirty = -1.0;
    for (const double degrees : { 0.0, 30.0, 60.0, 80.0 })
    {
        const double a = degrees * PI / 180.0;
        // Toward the viewer turned by `a` about +Y, a little from above.
        const dvec3 toward = normalize(dvec3{ std::sin(a), 0.3, std::cos(a) });
        frame::FrameDesc f = frame_of(shot, bounds);
        add_draw(f, 0, 0, {});
        f.lights.push_back(directional(-toward, 2.0f));
        const std::vector<uint8_t> plain = bytes_of(gpu.render(f));
        f.look.shadows = true;
        add_map(f, 0, bounds);
        const std::vector<uint8_t> shadowed = bytes_of(gpu.render(f));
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
    std::printf("gpu_shadows.acne: smallest clean n.l %.3f\n", std::max(dirty, 0.0));
    ASSERT_TRUE(dirty < 0.15);
}

// A frame that shades from cached maps matches the frame that rendered them. Where frames name
// their passes, the second render must be the one that reused the maps.
TEST(gpu_shadows, cached_maps_shade_alike)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere(48, 96)));
    scene.materials = { diffuse(0.8f) };
    const prep::WorldBounds bounds = bounds_of({ -1.0, -1.0, -1.0 }, { 1.0, 1.0, 1.0 });
    const Shot shot{ { 0.0, 0.0, 3.5 }, { 0.0, 0.0, 0.0 }, 200, 200 };
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    for (const double degrees : { 30.0, 60.0, 80.0 })
    {
        const double a = degrees * PI / 180.0;
        frame::FrameDesc f = frame_of(shot, bounds);
        add_draw(f, 0, 0, {});
        f.lights.push_back(directional(-normalize(dvec3{ std::sin(a), 0.3, std::cos(a) }), 2.0f));
        f.look.shadows = true;
        add_map(f, 0, bounds);
        const std::vector<uint8_t> rendering = bytes_of(gpu.render(f));
        const bool named = gpu_test::names_passes(gpu);
        ASSERT_TRUE(!named || rendered_maps(gpu));
        ASSERT_TRUE(bytes_of(gpu.render(f)) == rendering);
        ASSERT_TRUE(!named || !rendered_maps(gpu));
    }
}

namespace
{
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
    size_t face_of(const dvec3 &d)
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
    void check_room(
        render::Backend &gpu,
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
        const std::vector<uint8_t> plain = bytes_of(gpu.render(f));
        frame::FrameDesc dark_frame = f;
        dark_frame.lights.erase(dark_frame.lights.begin());
        const std::vector<uint8_t> dark = bytes_of(gpu.render(dark_frame));
        f.look.shadows = true;
        add_map(f, 0, room.bounds);
        const std::vector<uint8_t> shadowed = bytes_of(gpu.render(f));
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
} // namespace

// A point light in a closed room with a small occluder toward each face of its cube map, and a
// spot of 45 degrees with a perspective map: every shadow lands where the occluders project, and
// walls across cube face boundaries away from the occluders stay lit.
TEST(gpu_shadows, spot_and_point)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    const Room room({ { 1.5, 0.2, 0.1 },
                      { -1.5, -0.1, 0.2 },
                      { 0.2, 1.0, -0.1 },
                      { -0.2, -1.0, 0.2 },
                      { 0.1, -0.2, 1.0 },
                      { 0.3, 0.1, -1.0 } });
    upload(gpu, room.scene);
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
        check_room(gpu, room, shot, light, {}, counts);
    }
    for (const size_t s : counts.shadow)
    {
        ASSERT_TRUE(s > 20);
    }
    ASSERT_TRUE(counts.lit > 5000);
    ASSERT_TRUE(counts.lit_at_seams > 50);

    const Room spot_room({ { 0.3, 0.6, 0.2 } });
    upload(gpu, spot_room.scene);
    frame::Light cone = light;
    cone.type = frame::LightType::Spot;
    cone.direction = { 0.0f, -1.0f, 0.0f };
    cone.outer_cone = static_cast<float>(PI / 4.0);
    cone.inner_cone = 0.5f;
    RoomCounts spot_counts;
    check_room(gpu, spot_room, Shot{ { -3.0, 1.0, 1.5 }, { 0.5, -2.0, 0.0 } }, cone, { 0.0, 1.8, 0.0 }, spot_counts);
    ASSERT_TRUE(spot_counts.shadow[3] > 100);
    ASSERT_TRUE(spot_counts.lit > 2000);
}

// A receiver whose 4x4 footprint holds 16 distinct depths: its visibility is the filter of the 16
// comparisons in texel order, which a mix-up of the gathers' texel order breaks. Footprint texels
// past the map's edge compare lit.
TEST(gpu_shadows, gather_order)
{
    namespace gpu = render::gpu;
    const gpu_test::Gpu device;
    // The sampler the backend reads maps with, and a record buffer at the binding it uses.
    const gpu::Shadows shadows(*device);
    constexpr uint32_t size = 64;
    std::vector<float> depth(size_t{ size } * size, 1.0f);
    // The receiver compares at 0.01 (0 + 1.5) + 0.5 plus a bias of one texel of depth, 0.01.
    const std::array<float, 16> footprint = { 0.50f, 0.56f, 0.51f,  0.57f, 0.53f,  0.52f, 0.58f, 0.50f,
                                              0.59f, 0.54f, 0.505f, 0.60f, 0.515f, 0.61f, 0.62f, 0.518f };
    for (uint32_t j = 0; j < 4; ++j)
    {
        for (uint32_t i = 0; i < 4; ++i)
        {
            depth.at(((size_t{ 31 } + j) * size) + 30 + i) = footprint.at((size_t{ j } * 4) + i);
        }
    }
    const gpu::TextureHandle map = device->create_texture({ .kind = gpu::TextureKind::Array,
                                                            .format = gpu::Format::D32Float,
                                                            .width = size,
                                                            .height = size,
                                                            .layers = 1,
                                                            .usage = { .sampled = true, .depth_target = true },
                                                            .name = "map" });
    device->write_texture(map, 0, 0, gpu_test::bytes_of(depth));
    device->set_texture_slot(gpu::FIRST_SHADOW_MAP_SLOT, map, gpu::View::Default);

    // shade.slang's ShadowMapRecord: u = x + 32 and v = 32 - y in texels, z = 0.01 z + 0.5, one
    // world unit per texel.
    struct MapRecord
    {
        std::array<uint32_t, 4> info{};
        std::array<float, 4> light{};
        std::array<std::array<float, 4>, 24> rows{};
    };
    MapRecord record;
    record.info = { 0, size, gpu::FIRST_SHADOW_MAP_SLOT, scene::NONE };
    record.light = { 0.0f, 0.0f, -1.0f, 0.0f };
    record.rows[0] = { 1.0f / 32.0f, 0.0f, 0.0f, 0.0f };
    record.rows[1] = { 0.0f, 1.0f / 32.0f, 0.0f, 0.0f };
    record.rows[2] = { 0.0f, 0.0f, 0.01f, 0.5f };
    record.rows[3] = { 0.0f, 0.0f, 0.0f, 1.0f };
    const gpu::BufferHandle records = device->create_buffer({ .size = sizeof(record), .usage = { .storage = true } });
    device->write_buffer(records, 0, std::as_bytes(std::span(&record, 1)));
    device->bind_storage_buffer(gpu::SHADOW_MAPS_BINDING, records);

    // At u = 32.25 and v = 32.625 the footprint starts at texel (30, 31), fx = 0.75, fy = 0.125;
    // at u = 1.25 it starts at x = -1. Normals face the light.
    const std::array<float, 2> xs = { 0.25f, -30.75f };
    const std::array<int32_t, 2> starts = { 30, -1 };
    std::vector<std::array<float, 8>> receivers;
    receivers.reserve(xs.size());
    for (const float x : xs)
    {
        receivers.push_back({ x, -0.625f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f });
    }
    const uint64_t out_bytes = receivers.size() * sizeof(float);
    const gpu::BufferHandle inputs =
        device->create_buffer({ .size = receivers.size() * sizeof(receivers[0]), .usage = { .storage = true } });
    device->write_buffer(inputs, 0, gpu_test::bytes_of(receivers));
    const gpu::BufferHandle out =
        device->create_buffer({ .size = out_bytes, .usage = { .storage = true, .transfer_src = true } });
    const gpu::BufferHandle readback = device->create_buffer({ .size = out_bytes, .usage = { .readback = true } });
    device->bind_storage_buffer(20, inputs);
    device->bind_storage_buffer(21, out);
    const gpu::PipelineHandle probe =
        device->create_pipeline(gpu::ComputePipelineDesc{ .shader = test_shaders::shadow_probe });
    const auto count = static_cast<uint32_t>(receivers.size());
    const std::array passes = {
        gpu::Pass{ .name = "probe",
                   .accesses = { { .texture = map, .usage = gpu::Usage::Sampled },
                                 { .buffer = records, .usage = gpu::Usage::StorageRead },
                                 { .buffer = inputs, .usage = gpu::Usage::StorageRead },
                                 { .buffer = out, .usage = gpu::Usage::StorageWrite } },
                   .record =
                       [probe, count](gpu::Commands &c)
                   {
                       c.bind(probe);
                       c.dispatch(count, 1, 1);
                   } },
        gpu::Pass{ .name = "copy",
                   .accesses = { { .buffer = out, .usage = gpu::Usage::TransferSrc },
                                 { .buffer = readback, .usage = gpu::Usage::TransferDst } },
                   .record = [out, readback, out_bytes](gpu::Commands &c)
                   { c.copy_buffer(out, 0, readback, 0, out_bytes); } },
        gpu::Pass{ .name = "host read", .accesses = { { .buffer = readback, .usage = gpu::Usage::HostRead } } },
    };
    ASSERT_TRUE(device->execute(passes));
    std::array<float, 2> got{};
    std::memcpy(got.data(), device->mapped(readback).data(), sizeof(got));
    device.expect_clean();

    const double receiver = (0.01 * 1.5) + 0.5 + 0.01;
    for (size_t r = 0; r < xs.size(); ++r)
    {
        const double fx = 0.75;
        const double fy = 0.125;
        std::array<double, 4> rows{};
        for (uint32_t j = 0; j < 4; ++j)
        {
            std::array<double, 4> c{};
            for (uint32_t i = 0; i < 4; ++i)
            {
                const int32_t tx = starts.at(r) + static_cast<int32_t>(i);
                const float texel = tx < 0 ? 0.0f : depth.at(((size_t{ 31 } + j) * size) + static_cast<size_t>(tx));
                c.at(i) = receiver >= static_cast<double>(texel) ? 1.0 : 0.0;
            }
            rows.at(j) = ((1.0 - fx) * c[0]) + c[1] + c[2] + (fx * c[3]);
        }
        const double want = (((1.0 - fy) * rows[0]) + rows[1] + rows[2] + (fy * rows[3])) / 9.0;
        if (std::abs(static_cast<double>(got.at(r)) - want) > 1e-6)
        {
            ASSERT_FAIL(
                "receiver " + std::to_string(r) + ": " + std::to_string(got.at(r)) + " != " + std::to_string(want)
            );
        }
    }
    // The first receiver's footprint is neither all lit nor all shadowed.
    ASSERT_TRUE(got[0] > 0.1f && got[0] < 0.9f);
    for (const gpu::BufferHandle buffer : { records, inputs, out, readback })
    {
        device->destroy(buffer);
    }
    device->destroy(map);
}

// A masked square with a round hole over a floor under a light straight down: the square casts a
// shadow and its hole a lit disc.
TEST(gpu_shadows, masked_caster)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(floor_quad(4.0f)));
    scene.meshes.push_back(mesh_of(floor_quad(1.0f)));
    scene.materials = { diffuse(0.8f) };
    add_holed_material(scene);
    const prep::WorldBounds bounds = bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, 2.5, 4.0 });
    // Low enough that the square hides none of its shadow.
    const Shot shot{ { 0.0, 3.0, 6.0 }, { 0.0, 0.0, -1.0 }, 200, 160 };
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    frame::FrameDesc f = frame_of(shot, bounds);
    add_draw(f, 0, 0, {});
    add_draw(f, 1, 1, { 0.0, 2.5, 0.0 }, frame::DrawClass::Mask);
    f.lights = { directional({ 0.0, -1.0, 0.0 }, 2.0f), ambient(0.2f) };
    const std::vector<uint8_t> plain = bytes_of(gpu.render(f));
    frame::FrameDesc dark_frame = f;
    dark_frame.lights.erase(dark_frame.lights.begin());
    const std::vector<uint8_t> dark = bytes_of(gpu.render(dark_frame));
    f.look.shadows = true;
    add_map(f, 0, bounds);
    const std::vector<uint8_t> shadowed = bytes_of(gpu.render(f));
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

namespace
{
    // Sky light with a sun around `toward`.
    prep::Environment sun_environment(const dvec3 &toward)
    {
        constexpr uint32_t width = 128;
        constexpr uint32_t height = width / 2;
        scene::Image image;
        image.format = scene::PixelFormat::RGBA32F;
        scene::ImageLevel level;
        level.width = width;
        level.height = height;
        level.pixels.resize(size_t{ width } * height * 16);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const double theta = PI * (y + 0.5) / height;
                const double phi = 2.0 * PI * (((x + 0.5) / width) - 0.5);
                const dvec3 d = { std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) };
                const float sky = dot(d, toward) > 0.97 ? 60.0f : 0.3f + (0.1f * static_cast<float>(d.y));
                const std::array<float, 4> texel = { sky, sky * 0.95f, sky * 0.9f, 1.0f };
                std::memcpy(level.pixels.data() + (((size_t{ y } * width) + x) * 16), texel.data(), 16);
            }
        }
        image.levels.push_back(std::move(level));
        platform::ThreadPool pool(4);
        platform::Expected<prep::Environment, std::string> env = prep::prepare_environment(image, &pool, nullptr);
        if (!env)
        {
            ASSERT_FAIL("prepare_environment failed: " + env.error());
        }
        return std::move(*env);
    }
} // namespace

// The derived environment light of a sky with a sun: outside the box's shadow the floor matches the
// image without shadows within a code, and inside it the environment with its ambient part as the
// whole diffuse term.
TEST(gpu_shadows, derived_light)
{
    FloorBox world;
    const prep::Environment sun = sun_environment(normalize(dvec3{ 0.3, 1.0, -0.4 }));
    ASSERT_TRUE(sun.light_color.y > 0.0f);
    prep::Environment ambient_part = sun;
    ambient_part.irradiance = sun.ambient;
    world.scene.environments = { sun, ambient_part };
    world.scene.brdf_table = prep::brdf_table(nullptr);
    const Shot shot{ { 0.0, 5.0, 4.0 }, { 0.0, 0.0, 0.0 }, 320, 240 };
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, world.scene);
    frame::FrameDesc f = world.frame(shot);
    f.look.environment = 0;
    const std::vector<uint8_t> plain = bytes_of(gpu.render(f));
    frame::FrameDesc split = f;
    split.look.environment = 1;
    const std::vector<uint8_t> dark = bytes_of(gpu.render(split));
    f.look.shadows = true;
    f.derived_light = true;
    const dvec3 toward = normalize(to_dvec3(sun.light_direction));
    f.shadow_maps.push_back(
        frame::fit_shadow_map(frame::ShadowLight{ frame::LightType::Directional, {}, -toward, 0.0 }, world.bounds)
    );
    const std::vector<uint8_t> shadowed = bytes_of(gpu.render(f));
    size_t inside = 0;
    size_t outside = 0;
    for (uint32_t y = 0; y < shot.height; ++y)
    {
        for (uint32_t x = 0; x < shot.width; ++x)
        {
            const dvec3 d = shot.ray(x, y);
            const dvec3 p = shot.eye + (d * (-shot.eye.y / d.y));
            if (d.y >= 0.0 || std::max(std::abs(p.x), std::abs(p.z)) > 4.0 ||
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

// Maps render only when the casters, a map's description or the textures toggle change.
TEST(gpu_shadows, caching)
{
    const FloorBox world;
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, world.scene);
    const auto frame_at = [&](const dvec3 &eye)
    {
        frame::FrameDesc f = world.frame(Shot{ eye, { 0.0, 0.0, 0.0 } });
        f.lights.push_back(directional({ 0.2, -1.0, 0.1 }, 2.0f));
        f.look.shadows = true;
        add_map(f, 0, world.bounds);
        return f;
    };
    frame::FrameDesc f = frame_at({ 0.0, 5.0, 4.0 });
    const auto renders = [&](const frame::FrameDesc &frame)
    {
        static_cast<void>(gpu.render(frame));
        return rendered_maps(gpu);
    };
    const bool first = renders(f);
    if (!gpu_test::names_passes(gpu))
    {
        SKIP("the device has no timestamps, so frames name no passes");
    }
    ASSERT_TRUE(first);
    ASSERT_FALSE(renders(f));
    f = frame_at({ 1.0, 4.0, 4.5 });
    ASSERT_FALSE(renders(f));
    f.lights[0].radiance = { 0.5f, 1.0f, 2.0f };
    ASSERT_FALSE(renders(f));
    f.lights.push_back(point(f, { 0.0, 0.0, 0.0 }, 1.0f));
    ASSERT_FALSE(renders(f));
    f.ground.on = true;
    f.ground.center = to_float(dvec3{ 0.0, 0.0, 0.0 } - f.view.eye);
    f.ground.half_extent = 20.0f;
    ASSERT_FALSE(renders(f));

    f.dirty.transforms = true;
    ASSERT_TRUE(renders(f));
    f.dirty.transforms = false;
    ASSERT_FALSE(renders(f));
    f.dirty.materials = true;
    f.draws[1].material = 0;
    ASSERT_TRUE(renders(f));
    f.dirty.materials = false;
    ASSERT_FALSE(renders(f));
    f.look.textures = false;
    ASSERT_TRUE(renders(f));
    ASSERT_FALSE(renders(f));

    frame::FrameDesc off = f;
    off.look.shadows = false;
    off.shadow_maps.clear();
    off.lights[0].shadow_map = scene::NONE;
    ASSERT_FALSE(renders(off));
    ASSERT_TRUE(renders(f));
    ASSERT_FALSE(renders(f));
}

// A frame without maps frees them; a map of another kind or size replaces the storage. The memory
// the maps hold is what the backend's target budget loses to them.
TEST(gpu_shadows, memory)
{
    const FloorBox world;
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, world.scene);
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
        static_cast<void>(gpu.render(frame));
        return gpu.limits().target_budget;
    };

    const uint64_t none = held(f);
    ASSERT_EQ(none - held(orthographic), uint64_t{ 2048 } * 2048 * 4);
    ASSERT_EQ(held(f), none);
    ASSERT_EQ(none - held(orthographic), uint64_t{ 2048 } * 2048 * 4);
    ASSERT_EQ(none - held(cube), uint64_t{ 6 } * 512 * 512 * 4);
    ASSERT_EQ(none - held(perspective), uint64_t{ 1024 } * 1024 * 4);
    ASSERT_EQ(held(f), none);
}

namespace
{
    // The ground under the box world.
    void put_ground(frame::FrameDesc &f, const prep::WorldBounds &bounds)
    {
        f.ground.on = true;
        f.ground.center = to_float(dvec3{ bounds.center.x, bounds.min.y, bounds.center.z } - f.view.eye);
        f.ground.half_extent = static_cast<float>(4.0 * bounds.radius);
    }
} // namespace

// A box on the ground under a directional and an ambient light: in the umbra the catcher keeps the
// ambient light's share of the background, far outside it shows exactly the background; from below
// it is not drawn; with a transparent background its alpha is the shadow amount.
TEST(gpu_shadows, ground)
{
    const FloorBox world({ 0.0, 0.5, 0.0 }, false);
    const Shot shot{ { 0.0, 4.0, 5.0 }, { 0.0, 0.0, 0.0 }, 320, 240 };
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, world.scene);
    const dvec3 travel = normalize(dvec3{ 0.5, -1.0, 0.3 });
    frame::FrameDesc f = world.frame(shot, false);
    f.look.background_colors = { vec3{ 0.6f, 0.5f, 0.4f }, vec3{ 0.6f, 0.5f, 0.4f } };
    f.lights = { directional(travel, 2.0f), ambient(0.2f) };
    f.look.shadows = true;
    add_map(f, 0, world.bounds);
    const std::vector<uint8_t> bare = bytes_of(gpu.render(f));
    put_ground(f, world.bounds);
    const std::vector<uint8_t> grounded = bytes_of(gpu.render(f));
    frame::FrameDesc clear = f;
    clear.look.transparent_background = true;
    const std::vector<uint8_t> transparent = bytes_of(gpu.render(clear));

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
    const std::vector<uint8_t> under_bare = bytes_of(gpu.render(under));
    put_ground(under, world.bounds);
    ASSERT_TRUE(bytes_of(gpu.render(under)) == under_bare);
}

// The environment background shows through the lit catcher as it does without it.
TEST(gpu_shadows, ground_over_the_environment)
{
    FloorBox world({ 0.0, 0.5, 0.0 }, false);
    world.scene.environments = { sun_environment(normalize(dvec3{ 0.3, 1.0, 0.4 })) };
    world.scene.brdf_table = prep::brdf_table(nullptr);
    const Shot shot{ { 0.0, 4.0, 5.0 }, { 0.0, 0.0, 0.0 } };
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, world.scene);
    frame::FrameDesc f = world.frame(shot, false);
    f.look.environment = 0;
    f.look.background = frame::Background::Environment;
    const std::vector<uint8_t> bare = bytes_of(gpu.render(f));
    put_ground(f, world.bounds);
    // Without a shadowing light the catcher's s is 1 - ao = 0.
    ASSERT_TRUE(bytes_of(gpu.render(f)) == bare);
}

// The queries treat the ground as background.
TEST(gpu_shadows, ground_pick)
{
    const FloorBox world({ 0.0, 0.5, 0.0 }, false);
    const Shot shot{ { 0.0, 4.0, 5.0 }, { 0.0, 0.0, 0.0 } };
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, world.scene);
    frame::FrameDesc f = world.frame(shot, false);
    f.lights = { directional({ 0.5, -1.0, 0.3 }, 2.0f) };
    put_ground(f, world.bounds);
    static_cast<void>(gpu.render(f));
    // The bottom row looks at the ground in front of the box, the middle at the box.
    const uint32_t x = shot.width / 2;
    ASSERT_FALSE(gpu.id_at(x, shot.height - 1).has_value());
    ASSERT_TRUE(std::isinf(gpu.depth_at(x, shot.height - 1)));
    ASSERT_TRUE(gpu.id_at(x, shot.height / 2).has_value());
    ASSERT_TRUE(std::isfinite(gpu.depth_at(x, shot.height / 2)));
}

namespace
{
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
} // namespace

// The shading variant follows the frame's shadows and ground: on, off and on again on one backend
// gives the first image byte for byte, and off differs from on.
TEST(gpu_shadows, variants_follow_the_frame)
{
    const Busy busy;
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, busy.scene);
    const frame::FrameDesc on = busy.frame(211, 137);
    frame::FrameDesc off = on;
    off.look.shadows = false;
    off.look.ground = false;
    off.shadow_maps.clear();
    for (frame::Light &light : off.lights)
    {
        light.shadow_map = scene::NONE;
    }
    off.ground.on = false;
    const std::vector<uint8_t> first = bytes_of(gpu.render(on));
    const std::vector<uint8_t> plain = bytes_of(gpu.render(off));
    ASSERT_TRUE(bytes_of(gpu.render(on)) == first);
    ASSERT_TRUE(plain != first);
}
