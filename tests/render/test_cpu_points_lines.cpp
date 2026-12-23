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
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/cpu/data/front.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/render/cpu/shared_math_cases.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    namespace ref = shared_math_cases::reference;
    using DVec = std::array<double, 3>;
    using Pixel = std::array<uint8_t, 4>;

    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;

    std::unique_ptr<render::Backend> cpu_backend(platform::ThreadPool &pool, render::CpuIsa isa = render::CpuIsa::Best)
    {
        platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
            render::create_cpu_backend(pool, render::CpuOptions{ .isa = isa });
        if (!made)
        {
            ASSERT_FAIL(made.error());
        }
        return std::move(*made);
    }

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

    bool black(const Pixel &p)
    {
        return p[0] == 0 && p[1] == 0 && p[2] == 0;
    }

    // The 8-bit code of a linear display value (shared/background.slang encode_unorm8).
    int code_of(double display)
    {
        return static_cast<int>(std::floor((ref::srgb_encode(std::clamp(display, 0.0, 1.0)) * 255.0) + 0.5));
    }

    // Each color channel within `tolerance` codes of the display value `want`.
    void expect_display(const Pixel &got, const DVec &want, int tolerance, const std::string &where)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            const int expected = code_of(want.at(c));
            if (std::abs(static_cast<int>(got.at(c)) - expected) > tolerance)
            {
                ASSERT_FAIL(
                    where + " channel " + std::to_string(c) + ": " + std::to_string(got.at(c)) +
                    " != " + std::to_string(expected)
                );
            }
        }
    }

    std::string at_pixel(uint32_t x, uint32_t y)
    {
        return "(" + std::to_string(x) + ", " + std::to_string(y) + ")";
    }

    // The eye at the origin looking down -Z, a black background, no tone mapping, exposure 0, no
    // lights and no environment, at an output of `width` x `height` and supersample `factor`. An
    // orthographic view shows one unit above and below the axis.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, bool orthographic = true, uint32_t factor = 1)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        frame::View &v = f.view;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        v.projection = orthographic ? orthographic_reverse_z(1.0f, aspect, ZNEAR, 100.0f)
                                    : perspective_reverse_z(YFOV, aspect, ZNEAR);
        v.projection_kind = orthographic ? scene::Projection::Orthographic : scene::Projection::Perspective;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.supersample = factor;
        v.render_width = width * factor;
        v.render_height = height * factor;
        v.output_width = width;
        v.output_height = height;
        return f;
    }

    // World x and y of render pixel coordinates (x, y) in a square orthographic frame of `size`
    // render pixels: pixel p's center is at p + 0.5.
    float world_x(float x, float size)
    {
        return ((2.0f * x) / size) - 1.0f;
    }

    float world_y(float y, float size)
    {
        return 1.0f - ((2.0f * y) / size);
    }

    frame::InstanceTransform rows_of(const std::array<vec4, 3> &rows)
    {
        frame::InstanceTransform t;
        t.rows = rows;
        return t;
    }

    frame::InstanceTransform moved(float x, float y, float z)
    {
        return rows_of({ vec4{ 1.0f, 0.0f, 0.0f, x }, vec4{ 0.0f, 1.0f, 0.0f, y }, vec4{ 0.0f, 0.0f, 1.0f, z } });
    }

    void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        const frame::InstanceTransform &instance,
        frame::DrawClass draw_class = frame::DrawClass::Opaque,
        float size = 1.0f,
        frame::PointShape shape = frame::PointShape::Circle
    )
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.draw_class = draw_class;
        draw.size = size;
        draw.point_shape = shape;
        f.draws.push_back(draw);
        f.instances.push_back(instance);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    prep::PreparedMesh mesh_of(prep::PreparedPrimitive primitive)
    {
        primitive.vertex_count = primitive.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    prep::PreparedPrimitive points(std::vector<vec3> positions)
    {
        prep::PreparedPrimitive p;
        p.topology = scene::Topology::Points;
        p.positions = std::move(positions);
        return p;
    }

    prep::PreparedPrimitive lines(std::vector<vec3> positions, std::vector<uint32_t> indices)
    {
        prep::PreparedPrimitive p;
        p.topology = scene::Topology::Lines;
        p.positions = std::move(positions);
        p.indices = std::move(indices);
        return p;
    }

    // The edge masks of triangles that come in pairs (a, b, c), (a, c, d) from quads: the outline
    // edges, each drawn in the Wireframe style by the corner it starts at; the a-c diagonal is
    // neither.
    void quad_masks(prep::PreparedPrimitive &p)
    {
        p.edge_masks.clear();
        for (size_t t = 0; t < p.indices.size() / 3; ++t)
        {
            p.edge_masks.push_back(t % 2 == 0 ? 0b011011 : 0b110110);
        }
    }

    // A rectangle facing +Z at depth z, x in [x0, x1] and y in [y0, y1], as one polygon of two
    // triangles.
    prep::PreparedPrimitive rect(float x0, float y0, float x1, float y1, float z = 0.0f)
    {
        prep::PreparedPrimitive p;
        p.positions = { { x0, y0, z }, { x1, y0, z }, { x1, y1, z }, { x0, y1, z } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.indices = { 0, 1, 2, 0, 2, 3 };
        quad_masks(p);
        return p;
    }

    prep::PreparedPrimitive sphere(uint32_t rings, uint32_t segments)
    {
        constexpr double pi = std::numbers::pi;
        prep::PreparedPrimitive p;
        p.uvs.emplace_back();
        for (uint32_t r = 0; r <= rings; ++r)
        {
            const double theta = pi * r / rings;
            for (uint32_t s = 0; s <= segments; ++s)
            {
                const double phi = 2.0 * pi * s / segments;
                const vec3 n = { static_cast<float>(std::sin(theta) * std::cos(phi)),
                                 static_cast<float>(std::cos(theta)),
                                 static_cast<float>(-std::sin(theta) * std::sin(phi)) };
                p.positions.push_back(n);
                p.normals.push_back(n);
                p.uvs[0].emplace_back(
                    static_cast<float>(s) / static_cast<float>(segments),
                    1.0f - (static_cast<float>(r) / static_cast<float>(rings))
                );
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
        quad_masks(p);
        return p;
    }

    prep::Material unlit(vec3 base, float opacity = 1.0f)
    {
        prep::Material m;
        m.base_color = { base.x, base.y, base.z, opacity };
        m.unlit = true;
        return m;
    }

    prep::Material lit(vec3 base)
    {
        prep::Material m;
        m.base_color = { base.x, base.y, base.z, 1.0f };
        m.metallic = 0.0f;
        m.roughness = 0.5f;
        return m;
    }

    frame::Light directional(vec3 travel, float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        l.direction = travel;
        l.radiance = { radiance, radiance, radiance };
        l.range = std::numeric_limits<float>::infinity();
        return l;
    }

    // Gives light `light` of `f` a map over `bounds`, as frame fits it. The eye is at the world
    // origin.
    void add_map(frame::FrameDesc &f, uint32_t light, const prep::WorldBounds &bounds)
    {
        frame::Light &l = f.lights.at(light);
        const frame::ShadowLight placed{ l.type,
                                         {},
                                         normalize(dvec3{ static_cast<double>(l.direction.x),
                                                          static_cast<double>(l.direction.y),
                                                          static_cast<double>(l.direction.z) }),
                                         0.0 };
        frame::ShadowMap map = frame::fit_shadow_map(placed, bounds);
        map.light = light;
        l.shadow_map = static_cast<uint32_t>(f.shadow_maps.size());
        f.shadow_maps.push_back(map);
        f.look.shadows = true;
        f.shadow_anchor = bounds.center;
        f.eye_from_anchor = { static_cast<float>(-bounds.center.x), static_cast<float>(-bounds.center.y),
                              static_cast<float>(-bounds.center.z) };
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

    bool has_pass(const render::Backend &backend, const std::string &name)
    {
        return std::ranges::any_of(
            backend.stats().passes, [&](const render::PassTime &p) { return std::string(p.pass) == name; }
        );
    }

    frame::FrameDesc wire_frame(uint32_t size, float width, uint32_t factor = 1)
    {
        frame::FrameDesc f = frame_of(size, size, true, factor);
        f.look.style = frame::Style::Wireframe;
        f.look.wire_color = { 1.0f, 1.0f, 1.0f };
        f.look.line_width = width;
        return f;
    }
} // namespace

// A circle point of size 5 centered on pixel (32, 32)'s center covers the pixels whose centers lie
// in the square of side 5 around it and within 2.5 pixels of its center: the 5 x 5 block without
// its corners.
TEST(cpu_points_lines, point_coverage)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(points({ { world_x(32.5f, 64.0f), world_y(32.5f, 64.0f), 0.0f } })));
    scene.materials = { unlit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f), frame::DrawClass::Points, 5.0f);
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    for (uint32_t y = 0; y < 64; ++y)
    {
        for (uint32_t x = 0; x < 64; ++x)
        {
            const int dx = static_cast<int>(x) - 32;
            const int dy = static_cast<int>(y) - 32;
            const bool inside = std::abs(dx) <= 2 && std::abs(dy) <= 2 && (dx * dx) + (dy * dy) <= 6;
            const Pixel p = pixel_of(image, 64, x, y);
            if (inside ? p[0] != 255 : !black(p))
            {
                ASSERT_FAIL("pixel " + at_pixel(x, y) + " is " + std::to_string(p[0]));
            }
        }
    }
}

// A point's square edge through pixel centers covers its left and top columns and rows, not its
// right and bottom ones, as the two triangles' top-left rule does.
TEST(cpu_points_lines, point_edges_through_centers)
{
    prep::PreparedScene scene;
    // Size 4 around (32.5, 32.5): the square spans [30.5, 34.5) and the circle reaches 2 pixels.
    scene.meshes.push_back(mesh_of(points({ { world_x(32.5f, 64.0f), world_y(32.5f, 64.0f), 0.0f } })));
    scene.materials = { unlit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f), frame::DrawClass::Points, 4.0f);
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    ASSERT_EQ(pixel_of(image, 64, 30, 32)[0], uint8_t{ 255 });
    ASSERT_EQ(pixel_of(image, 64, 32, 30)[0], uint8_t{ 255 });
    ASSERT_TRUE(black(pixel_of(image, 64, 34, 32)));
    ASSERT_TRUE(black(pixel_of(image, 64, 32, 34)));
    ASSERT_EQ(pixel_of(image, 64, 33, 33)[0], uint8_t{ 255 });
}

// Size 3 at supersample 1 and 2 reaches the same output pixels and fills the center one.
TEST(cpu_points_lines, points_and_supersampling)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(points({ { world_x(32.5f, 64.0f), world_y(32.5f, 64.0f), 0.0f } })));
    scene.materials = { unlit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    std::array<std::vector<uint8_t>, 2> images;
    for (uint32_t factor = 1; factor <= 2; ++factor)
    {
        frame::FrameDesc f = frame_of(64, 64, true, factor);
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f), frame::DrawClass::Points, 3.0f);
        images.at(factor - 1) = bytes_of(cpu->render(f));
    }
    for (uint32_t y = 0; y < 64; ++y)
    {
        for (uint32_t x = 0; x < 64; ++x)
        {
            const bool reached = x >= 31 && x <= 33 && y >= 31 && y <= 33;
            for (const std::vector<uint8_t> &image : images)
            {
                if (black(pixel_of(image, 64, x, y)) == reached)
                {
                    ASSERT_FAIL("pixel " + at_pixel(x, y));
                }
            }
        }
    }
    ASSERT_EQ(pixel_of(images[0], 64, 32, 32)[0], uint8_t{ 255 });
    ASSERT_EQ(pixel_of(images[1], 64, 32, 32)[0], uint8_t{ 255 });
}

// A sphere point of radius r = 0.5 in front of a plane r / 2 nearer than its center: the front
// of the sphere lies in front of the plane where |rho| < sqrt(3) / 2, so the point shows within
// 13.86 pixels of its center and the plane in the ring out to 16. depth_at reads the front.
TEST(cpu_points_lines, sphere_depth)
{
    const float cx = world_x(32.5f, 64.0f);
    const float cy = world_y(32.5f, 64.0f);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(points({ { cx, cy, 0.0f } })));
    scene.meshes.push_back(mesh_of(rect(-0.9f, -0.9f, 0.9f, 0.9f)));
    scene.materials = { unlit({ 1.0f, 0.0f, 0.0f }), unlit({ 0.0f, 0.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    // 32 render pixels is one world unit at this view's scale.
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -2.0f), frame::DrawClass::Points, 32.0f, frame::PointShape::Sphere);
    add_draw(f, 1, 1, moved(0.0f, 0.0f, -1.75f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    for (uint32_t y = 0; y < 64; ++y)
    {
        for (uint32_t x = 0; x < 64; ++x)
        {
            const double d = std::hypot(static_cast<double>(x) - 32.0, static_cast<double>(y) - 32.0);
            const Pixel p = pixel_of(image, 64, x, y);
            if (d < 13.0 && p[0] != 255)
            {
                ASSERT_FAIL("the sphere at " + at_pixel(x, y));
            }
            if (d > 14.5 && d < 27.0 && p[2] != 255)
            {
                ASSERT_FAIL("the plane at " + at_pixel(x, y));
            }
        }
    }
    ASSERT_NEAR(cpu->depth_at(32, 32), 1.5f, 1e-3f);
    // Pixel 40's center lies 8 pixels from the center: rho = 0.5.
    ASSERT_NEAR(cpu->depth_at(40, 32), 2.0f - (0.5f * std::sqrt(0.75f)), 1e-3f);
}

// Points behind the eye, nearer than the near plane and past the far plane draw and pick nothing.
TEST(cpu_points_lines, dropped_points)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(points({ { 0.01f, 0.01f, 0.0f } })));
    scene.materials = { unlit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    struct Case
    {
        bool orthographic;
        float z;
        const char *name;
    };
    for (const Case c : { Case{ false, 1.0f, "behind the eye" }, Case{ false, -0.5f * ZNEAR, "before the near plane" },
                          Case{ true, -150.0f, "past the far plane" } })
    {
        frame::FrameDesc f = frame_of(64, 64, c.orthographic);
        add_draw(f, 0, 0, moved(0.0f, 0.0f, c.z), frame::DrawClass::Points, 9.0f);
        const std::vector<uint8_t> image = bytes_of(cpu->render(f));
        for (uint32_t y = 0; y < 64; ++y)
        {
            for (uint32_t x = 0; x < 64; ++x)
            {
                if (!black(pixel_of(image, 64, x, y)) || cpu->id_at(x, y).has_value())
                {
                    ASSERT_FAIL(std::string(c.name) + " at " + at_pixel(x, y));
                }
            }
        }
    }
}

// A point with a clip w of 0 projects to no finite place. It is dropped before any of its coordinates
// becomes an integer, which has no result every CPU agrees on. Builds with every level stop there.
TEST(cpu_points, in_the_eye_plane)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(points({ { 0.01f, 0.01f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { -3.0f, 0.5f, 0.0f } })));
    scene.materials = { unlit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(1);
    for (const render::cpu::Kernels *level : render::cpu::available_kernels())
    {
        const std::string_view name = render::cpu::level_name(*level);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool, render::CpuIsa{ name });
        upload(*cpu, scene);
        for (const frame::PointShape shape : { frame::PointShape::Circle, frame::PointShape::Sphere })
        {
            frame::FrameDesc f = frame_of(64, 64, false);
            add_draw(f, 0, 0, moved(0.0f, 0.0f, 0.0f), frame::DrawClass::Points, 9.0f, shape);
            const std::vector<uint8_t> image = bytes_of(cpu->render(f));
            for (uint32_t y = 0; y < 64; ++y)
            {
                for (uint32_t x = 0; x < 64; ++x)
                {
                    if (!black(pixel_of(image, 64, x, y)) || cpu->id_at(x, y).has_value())
                    {
                        ASSERT_FAIL(std::string(name) + " at " + at_pixel(x, y));
                    }
                }
            }
        }
    }
}

// A horizontal segment of width 3 from render x 16 to 48 centered on row 32: rows 31 to 33 and
// columns 16 to 47, with flat ends.
TEST(cpu_points_lines, line_coverage_and_flat_ends)
{
    const float y = world_y(32.5f, 64.0f);
    prep::PreparedScene scene;
    scene.meshes.push_back(
        mesh_of(lines({ { world_x(16.0f, 64.0f), y, 0.0f }, { world_x(48.0f, 64.0f), y, 0.0f } }, { 0, 1 }))
    );
    scene.materials = { unlit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f), frame::DrawClass::Lines, 3.0f);
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    for (uint32_t py = 0; py < 64; ++py)
    {
        for (uint32_t px = 0; px < 64; ++px)
        {
            const bool inside = py >= 31 && py <= 33 && px >= 16 && px <= 47;
            const Pixel p = pixel_of(image, 64, px, py);
            if (inside ? p[0] != 255 : !black(p))
            {
                ASSERT_FAIL("pixel " + at_pixel(px, py) + " is " + std::to_string(p[0]));
            }
        }
    }
}

// A segment from in front of the eye to behind it is drawn up to the near plane, off the right
// edge, and never wraps around to the left.
TEST(cpu_points_lines, line_near_clip)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(lines({ { 0.2f, 0.0f, -1.0f }, { 0.2f, 0.0f, 1.0f } }, { 0, 1 })));
    scene.materials = { unlit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64, false);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, 0.0f), frame::DrawClass::Lines, 3.0f);
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    // The near end projects to x = (0.2 / tan(0.5) + 1) * 32 = 43.7.
    for (uint32_t x = 46; x < 64; ++x)
    {
        ASSERT_EQ(pixel_of(image, 64, x, 31)[0], uint8_t{ 255 });
    }
    for (uint32_t y = 0; y < 64; ++y)
    {
        for (uint32_t x = 0; x < 42; ++x)
        {
            if (!black(pixel_of(image, 64, x, y)))
            {
                ASSERT_FAIL("wrapped to " + at_pixel(x, y));
            }
        }
    }
}

// A red to blue segment receding in perspective: each pixel shows the mix at its center's
// projection onto the segment, perspective-correct, within 1 code.
TEST(cpu_points_lines, line_attributes)
{
    prep::PreparedPrimitive segment = lines({ { -0.5f, 0.0f, -1.0f }, { 0.5f, 0.0f, -3.0f } }, { 0, 1 });
    segment.colors = { { 65535, 0, 0, 65535 }, { 0, 0, 65535, 65535 } };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(segment));
    scene.materials = { lit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64, false);
    f.look.style = frame::Style::Unlit;
    add_draw(f, 0, 0, moved(0.0f, 0.0f, 0.0f), frame::DrawClass::Lines, 3.0f);
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    const double scale = 1.0 / std::tan(0.5);
    const double ax = ((-0.5 * scale / 1.0) + 1.0) * 32.0;
    const double bx = ((0.5 * scale / 3.0) + 1.0) * 32.0;
    for (auto x = static_cast<uint32_t>(std::ceil(ax)); x + 1 < static_cast<uint32_t>(bx); ++x)
    {
        const double u = (x + 0.5 - ax) / (bx - ax);
        // w is 1 at the first end and 3 at the second.
        const double t = (u / 3.0) / (((1.0 - u) / 1.0) + (u / 3.0));
        expect_display(pixel_of(image, 64, x, 31), { 1.0 - t, 0.0, t }, 1, at_pixel(x, 31));
    }
}

// A large sphere point under the normals view, seen along (-1, -1, -1): the center shows the
// view's backward axis, pixels 12 to the left and right of it (rho = -+0.6) the right axis turned
// toward the eye.
TEST(cpu_points_lines, impostor_normals)
{
    const vec3 back = normalize(vec3{ 1.0f, 1.0f, 1.0f });
    const vec3 right = normalize(vec3{ 1.0f, 0.0f, -1.0f });
    const vec3 up = cross(back, right);
    // Half a render pixel right and down of the axis, onto pixel (32, 32)'s center.
    const vec3 center = (back * -4.0f) + (right * (1.0f / 64.0f)) - (up * (1.0f / 64.0f));
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(points({ center })));
    scene.materials = { lit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    f.look.inspect = frame::Inspect::Normals;
    mat4 view = mat4::identity();
    const std::array<vec3, 3> rows = { right, up, back };
    for (size_t r = 0; r < 3; ++r)
    {
        view.m[0][r] = rows.at(r).x;
        view.m[1][r] = rows.at(r).y;
        view.m[2][r] = rows.at(r).z;
    }
    f.view.view = view;
    mat4 inverse_view = mat4::identity();
    for (size_t r = 0; r < 3; ++r)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            inverse_view.m[c][r] = view.m[r][c];
        }
    }
    f.view.inverse_view = inverse_view;
    add_draw(f, 0, 0, moved(0.0f, 0.0f, 0.0f), frame::DrawClass::Points, 40.0f, frame::PointShape::Sphere);
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    const auto view_color = [](const vec3 &n)
    {
        DVec want{};
        const std::array<float, 3> c = { n.x, n.y, n.z };
        for (size_t i = 0; i < 3; ++i)
        {
            want.at(i) = ref::srgb_decode((0.5 * static_cast<double>(c.at(i))) + 0.5);
        }
        return want;
    };
    expect_display(pixel_of(image, 64, 32, 32), view_color(back), 1, "center");
    expect_display(pixel_of(image, 64, 44, 32), view_color((right * 0.6f) + (back * 0.8f)), 1, "right");
    expect_display(pixel_of(image, 64, 20, 32), view_color((right * -0.6f) + (back * 0.8f)), 1, "left");
    expect_display(pixel_of(image, 64, 32, 20), view_color((up * 0.6f) + (back * 0.8f)), 1, "up");
}

namespace
{
    // A circle point, a sphere point and a segment of a lit material.
    prep::PreparedScene element_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(points({ { -0.5f, 0.5f, 0.0f } })));
        scene.meshes.push_back(mesh_of(points({ { 0.5f, 0.5f, 0.0f } })));
        scene.meshes.push_back(mesh_of(lines({ { -0.6f, -0.5f, 0.0f }, { 0.6f, -0.4f, 0.0f } }, { 0, 1 })));
        scene.materials = { lit({ 0.8f, 0.5f, 0.3f }) };
        return scene;
    }

    frame::FrameDesc element_frame(uint32_t factor = 1)
    {
        frame::FrameDesc f = frame_of(64, 64, true, factor);
        f.lights.push_back(directional({ -0.3f, -0.4f, -1.0f }, 3.0f));
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f), frame::DrawClass::Points, 9.0f);
        add_draw(f, 1, 0, moved(0.0f, 0.0f, -1.5f), frame::DrawClass::Points, 15.0f, frame::PointShape::Sphere);
        add_draw(f, 2, 0, moved(0.0f, 0.0f, -1.2f), frame::DrawClass::Lines, 3.0f);
        return f;
    }
} // namespace

// Circle points, sphere points and lines under every style and view draw over the background, and
// a circle point under Unlit is one color.
TEST(cpu_points_lines, points_in_every_style)
{
    const prep::PreparedScene scene = element_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    struct Case
    {
        frame::Style style;
        frame::SolidLighting lighting;
        frame::Inspect view;
    };
    const std::array<Case, 7> cases = {
        Case{ frame::Style::Pbr, frame::SolidLighting::Studio, frame::Inspect::None },
        Case{ frame::Style::Solid, frame::SolidLighting::Studio, frame::Inspect::None },
        Case{ frame::Style::Solid, frame::SolidLighting::Matcap, frame::Inspect::None },
        Case{ frame::Style::Unlit, frame::SolidLighting::Studio, frame::Inspect::None },
        Case{ frame::Style::Pbr, frame::SolidLighting::Studio, frame::Inspect::BaseColor },
        Case{ frame::Style::Pbr, frame::SolidLighting::Studio, frame::Inspect::Normals },
        Case{ frame::Style::Pbr, frame::SolidLighting::Studio, frame::Inspect::UvChecker },
    };
    for (const Case &c : cases)
    {
        frame::FrameDesc f = element_frame();
        f.look.style = c.style;
        f.look.solid_lighting = c.lighting;
        f.look.inspect = c.view;
        const std::vector<uint8_t> image = bytes_of(cpu->render(f));
        const std::string name = std::to_string(static_cast<int>(c.style)) + "/" +
                                 std::to_string(static_cast<int>(c.lighting)) + "/" +
                                 std::to_string(static_cast<int>(c.view));
        // The circle's, the sphere's and the segment's centers.
        for (const auto &[x, y] : { std::pair{ 16u, 16u }, std::pair{ 48u, 16u }, std::pair{ 32u, 46u } })
        {
            if (black(pixel_of(image, 64, x, y)))
            {
                ASSERT_FAIL(name + " left " + at_pixel(x, y) + " black");
            }
        }
        if (c.style == frame::Style::Unlit)
        {
            const Pixel center = pixel_of(image, 64, 16, 16);
            for (uint32_t y = 13; y <= 19; ++y)
            {
                for (uint32_t x = 13; x <= 19; ++x)
                {
                    const Pixel p = pixel_of(image, 64, x, y);
                    if (!black(p) && p != center)
                    {
                        ASSERT_FAIL("unlit circle at " + at_pixel(x, y));
                    }
                }
            }
        }
    }
}

// Flat shading, edges and the back-face highlight leave points and lines as they are.
TEST(cpu_points_lines, points_and_toggles)
{
    const prep::PreparedScene scene = element_scene();
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (const frame::Style style : { frame::Style::Pbr, frame::Style::Solid })
    {
        frame::FrameDesc f = element_frame();
        f.look.style = style;
        const std::vector<uint8_t> off = bytes_of(cpu->render(f));
        f.look.flat_shading = true;
        f.look.edges = true;
        f.look.edge_color = { 1.0f, 1.0f, 0.0f };
        f.look.back_faces = frame::BackFaces::Highlighted;
        ASSERT_TRUE(bytes_of(cpu->render(f)) == off);
    }
}

// id_at names the draw-instance and the point or segment; depth_at reads the written depth.
TEST(cpu_points_lines, picking_points_and_lines)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(points({ { -0.5f, 0.5f, 0.0f }, { 0.0f, 0.5f, 0.0f }, { 0.5f, 0.5f, 0.0f } })));
    scene.meshes.push_back(mesh_of(lines(
        { { -0.6f, -0.2f, 0.0f }, { 0.6f, -0.2f, 0.0f }, { -0.6f, -0.6f, 0.0f }, { 0.6f, -0.6f, -1.0f } },
        { 0, 1, 2, 3 }
    )));
    scene.materials = { unlit({ 1.0f, 1.0f, 1.0f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = frame_of(64, 64);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -2.0f), frame::DrawClass::Points, 5.0f);
    add_draw(f, 1, 0, moved(0.0f, 0.0f, -1.0f), frame::DrawClass::Lines, 3.0f);
    static_cast<void>(cpu->render(f));
    const std::optional<render::Hit> point = cpu->id_at(48, 16);
    ASSERT_TRUE(point.has_value());
    ASSERT_EQ(point->draw, 0u);
    ASSERT_EQ(point->instance, 0u);
    ASSERT_EQ(point->primitive, 2u);
    ASSERT_NEAR(cpu->depth_at(48, 16), 2.0f, 1e-4f);
    // The second segment at render x 32.5 (u = 32.5 / 38.4 of the way from x 12.8 to 51.2).
    const std::optional<render::Hit> segment = cpu->id_at(32, 51);
    ASSERT_TRUE(segment.has_value());
    ASSERT_EQ(segment->draw, 1u);
    ASSERT_EQ(segment->instance, 1u);
    ASSERT_EQ(segment->primitive, 1u);
    const float u = (32.5f - 12.8f) / 38.4f;
    ASSERT_NEAR(cpu->depth_at(32, 51), 1.0f + u, 2e-3f);
}

// Points between a shadow-casting light and a plane leave it unshadowed, where a square in their
// place shadows it.
TEST(cpu_points_lines, points_cast_no_shadows)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(-0.9f, -0.9f, 0.9f, 0.9f)));
    scene.meshes.push_back(mesh_of(points({ { -0.4f, 0.0f, 0.0f } })));
    scene.meshes.push_back(mesh_of(rect(-0.6f, -0.2f, -0.2f, 0.2f)));
    scene.materials = { lit({ 0.8f, 0.8f, 0.8f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const auto frame_with = [](bool point, bool square)
    {
        frame::FrameDesc f = frame_of(64, 64);
        // Travelling +X as it goes down -Z: a caster at z -2 shadows the plane at z -3 one unit
        // to its right.
        f.lights.push_back(directional({ 1.0f, 0.0f, -1.0f }, 3.0f));
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -3.0f));
        if (point)
        {
            add_draw(f, 1, 0, moved(0.0f, 0.0f, -2.0f), frame::DrawClass::Points, 12.0f, frame::PointShape::Sphere);
        }
        if (square)
        {
            add_draw(f, 2, 0, moved(0.0f, 0.0f, -2.0f));
        }
        add_map(f, 0, bounds_of({ -1.0, -1.0, -3.0 }, { 1.0, 1.0, -2.0 }));
        // The casters differ between frames of one backend, which would otherwise keep the first
        // frame's map.
        f.dirty.geometry = true;
        return f;
    };
    const std::vector<uint8_t> bare = bytes_of(cpu->render(frame_with(false, false)));
    const std::vector<uint8_t> dotted = bytes_of(cpu->render(frame_with(true, false)));
    const std::vector<uint8_t> blocked = bytes_of(cpu->render(frame_with(false, true)));
    // The plane one unit right of the casters, at world x 0.6.
    ASSERT_TRUE(pixel_of(dotted, 64, 51, 32) == pixel_of(bare, 64, 51, 32));
    ASSERT_TRUE(pixel_of(blocked, 64, 51, 32)[0] + 20 < pixel_of(bare, 64, 51, 32)[0]);
}

// The Wireframe style draws a polygon's outline, not its diagonal, and the interior shows the
// background.
TEST(cpu_points_lines, wireframe_outline)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(
        mesh_of(rect(world_x(8.25f, 64.0f), world_y(55.75f, 64.0f), world_x(55.75f, 64.0f), world_y(8.25f, 64.0f)))
    );
    scene.materials = { lit({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = wire_frame(64, 1.0f);
    f.lights.push_back(directional({ 0.0f, 0.0f, -1.0f }, 3.0f));
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    for (uint32_t i = 16; i < 48; ++i)
    {
        ASSERT_TRUE(pixel_of(image, 64, 8, i)[0] > 100);
        ASSERT_TRUE(pixel_of(image, 64, 55, i)[0] > 100);
        ASSERT_TRUE(pixel_of(image, 64, i, 8)[0] > 100);
        ASSERT_TRUE(pixel_of(image, 64, i, 55)[0] > 100);
        // The diagonal from the bottom-left corner to the top right.
        ASSERT_TRUE(black(pixel_of(image, 64, i, 63 - i)));
        ASSERT_TRUE(black(pixel_of(image, 64, i, 32)));
    }
}

// Two triangles share an edge that only one of them draws: pixels beside it take one segment's
// coverage, not two composited.
TEST(cpu_points_lines, wireframe_shared_edge)
{
    const float xs = world_x(32.25f, 64.0f);
    prep::PreparedPrimitive p;
    p.positions = { { xs, -0.75f, 0.0f }, { xs, 0.75f, 0.0f }, { -0.75f, 0.0f, 0.0f }, { 0.75f, 0.0f, 0.0f } };
    p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
    // The left triangle winds clockwise and the right one counterclockwise, which the lines do not
    // see. Corner 0 of the first draws the shared edge; the second draws only its other two.
    p.indices = { 0, 1, 2, 1, 0, 3 };
    p.edge_masks = { 0b111111, 0b110111 };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(p));
    scene.materials = { lit({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = wire_frame(64, 1.0f);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    // Centers 0.25 and 0.75 pixels from the edge.
    expect_display(pixel_of(image, 64, 32, 28), { 0.75, 0.75, 0.75 }, 1, "right of the edge");
    expect_display(pixel_of(image, 64, 31, 28), { 0.25, 0.25, 0.25 }, 1, "left of the edge");
}

// Widths 1 and 3 at supersample 1 and 2: output pixels near a vertical edge at output x 8.25 take
// the mean of line_coverage over their render samples, and keep the output width.
TEST(cpu_points_lines, wireframe_coverage)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(world_x(8.25f, 64.0f), -0.8f, world_x(55.75f, 64.0f), 0.8f)));
    scene.materials = { lit({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    for (const float width : { 1.0f, 3.0f })
    {
        for (uint32_t factor = 1; factor <= 2; ++factor)
        {
            frame::FrameDesc f = wire_frame(64, width, factor);
            add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
            const std::vector<uint8_t> image = bytes_of(cpu->render(f));
            const double half = 0.5 * static_cast<double>(width) * factor;
            const double edge = 8.25 * factor;
            for (uint32_t x = 4; x < 14; ++x)
            {
                double sum = 0.0;
                for (uint32_t s = 0; s < factor; ++s)
                {
                    const double distance = std::abs((x * factor) + s + 0.5 - edge);
                    sum += std::clamp(half + 0.5 - distance, 0.0, 1.0);
                }
                const double e = sum / factor;
                expect_display(
                    pixel_of(image, 64, x, 32), { e, e, e }, 1,
                    "width " + std::to_string(width) + " factor " + std::to_string(factor) + at_pixel(x, 32)
                );
            }
        }
    }
}

// A quad behind another: the Wireframe draws both outlines, with no depth test.
TEST(cpu_points_lines, wireframe_without_depth)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(-0.5f, -0.5f, 0.5f, 0.5f)));
    scene.materials = { lit({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = wire_frame(64, 1.0f);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
    add_draw(f, 0, 0, moved(0.3f, 0.2f, -2.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    // The back quad's left edge at world x -0.2 (render 25.6) runs inside the front quad.
    for (uint32_t y = 22; y < 40; ++y)
    {
        ASSERT_TRUE(pixel_of(image, 64, 25, y)[0] > 100);
    }
}

// Opaque, masked and blend draws all draw their lines, and a masked cut-out hides none.
TEST(cpu_points_lines, wireframe_classes)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(-0.25f, -0.25f, 0.25f, 0.25f)));
    prep::Material cut = lit({ 0.5f, 0.5f, 0.5f });
    cut.base_color.w = 0.0f;
    cut.alpha_class = prep::AlphaClass::Mask;
    prep::Material glass = lit({ 0.5f, 0.5f, 0.5f });
    glass.base_color.w = 0.4f;
    glass.alpha_class = prep::AlphaClass::Blend;
    scene.materials = { lit({ 0.5f, 0.5f, 0.5f }), cut, glass };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = wire_frame(64, 1.0f);
    add_draw(f, 0, 0, moved(-0.6f, 0.0f, -1.0f));
    add_draw(f, 0, 1, moved(0.0f, 0.0f, -1.0f), frame::DrawClass::Mask);
    add_draw(f, 0, 2, moved(0.6f, 0.0f, -1.0f), frame::DrawClass::Blend);
    // A masked square in front of the opaque one's left edge.
    add_draw(f, 0, 1, moved(-0.8f, 0.0f, -0.5f), frame::DrawClass::Mask);
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    ASSERT_FALSE(has_pass(*cpu, "transparency"));
    // Each square's left edge at world x -0.85, -0.25 and 0.35: render 4.8, 24 and 43.2.
    for (const uint32_t x : { 4u, 23u, 43u })
    {
        ASSERT_TRUE(pixel_of(image, 64, x, 32)[0] > 60);
    }
}

// A Wireframe frame with shadows, AO and the ground on runs no shadow, AO or transparency pass and
// draws no ground; its points still raster, shaded as Unlit shades them.
TEST(cpu_points_lines, wireframe_passes)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(-0.5f, -0.5f, 0.5f, 0.5f)));
    scene.meshes.push_back(mesh_of(points({ { 0.01f, 0.01f, 0.0f } })));
    prep::Material glass = lit({ 0.5f, 0.5f, 0.5f });
    glass.base_color.w = 0.4f;
    glass.alpha_class = prep::AlphaClass::Blend;
    scene.materials = { lit({ 0.8f, 0.4f, 0.2f }), glass };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = wire_frame(64, 1.0f);
    f.view.projection = perspective_reverse_z(YFOV, 1.0f, ZNEAR);
    f.view.projection_kind = scene::Projection::Perspective;
    const std::optional<mat4> inverse_projection = inverse(f.view.projection);
    ASSERT_TRUE(inverse_projection.has_value());
    f.view.inverse_projection = *inverse_projection;
    f.lights.push_back(directional({ 0.3f, -0.5f, -1.0f }, 3.0f));
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -3.0f));
    add_draw(f, 0, 1, moved(0.2f, 0.1f, -2.5f), frame::DrawClass::Blend);
    add_draw(f, 1, 0, moved(0.0f, 0.0f, -2.0f), frame::DrawClass::Points, 9.0f);
    add_map(f, 0, bounds_of({ -1.0, -1.0, -3.0 }, { 1.0, 1.0, -2.0 }));
    f.look.ao = true;
    f.ao_radius = 0.5f;
    f.look.ground = true;
    f.ground.on = true;
    f.ground.center = { 0.0f, -0.6f, -3.0f };
    f.ground.half_extent = 5.0f;
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    ASSERT_FALSE(has_pass(*cpu, "shadow maps"));
    ASSERT_FALSE(has_pass(*cpu, "ao"));
    ASSERT_FALSE(has_pass(*cpu, "ao prepass"));
    ASSERT_FALSE(has_pass(*cpu, "transparency"));
    // The point's unlit base color, whatever the light.
    expect_display(pixel_of(image, 64, 32, 31), { 0.8, 0.4, 0.2 }, 1, "point");
}

// A morphed mesh's lines follow its deformed positions.
TEST(cpu_points_lines, wireframe_deformed)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(rect(-0.5f, -0.5f, 0.5f, 0.5f)));
    scene.materials = { lit({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = wire_frame(64, 1.0f);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
    frame::Deformed deformed;
    for (const vec3 &p : scene.meshes[0].primitives[0].positions)
    {
        deformed.positions.push_back(p + vec3{ 0.25f, 0.0f, 0.0f });
    }
    deformed.normals = scene.meshes[0].primitives[0].normals;
    f.deformed.push_back(deformed);
    f.draws[0].deformed = 0;
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    // The left edge moves from world x -0.5 (render 16) to -0.25 (render 24).
    ASSERT_TRUE(pixel_of(image, 64, 24, 32)[0] > 100);
    ASSERT_TRUE(black(pixel_of(image, 64, 16, 32)));
}

// A triangle crossing the near plane draws its lines up to it and never wraps around.
TEST(cpu_points_lines, wireframe_near_clip)
{
    prep::PreparedPrimitive p;
    p.positions = { { 0.2f, -0.1f, -1.0f }, { 0.2f, 0.1f, -1.0f }, { 0.2f, 0.0f, 1.0f } };
    p.normals.assign(3, vec3{ 1.0f, 0.0f, 0.0f });
    p.indices = { 0, 1, 2 };
    p.edge_masks = { 0b111111 };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(p));
    scene.materials = { lit({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = wire_frame(64, 1.0f);
    f.view.projection = perspective_reverse_z(YFOV, 1.0f, ZNEAR);
    f.view.projection_kind = scene::Projection::Perspective;
    const std::optional<mat4> inverse_projection = inverse(f.view.projection);
    ASSERT_TRUE(inverse_projection.has_value());
    f.view.inverse_projection = *inverse_projection;
    add_draw(f, 0, 0, moved(0.0f, 0.0f, 0.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    // The near edge projects to x = (0.2 / tan(0.5) + 1) * 32 = 43.7; the other two run right.
    bool right = false;
    for (uint32_t y = 0; y < 64; ++y)
    {
        for (uint32_t x = 50; x < 64; ++x)
        {
            right = right || pixel_of(image, 64, x, y)[0] > 60;
        }
    }
    ASSERT_TRUE(right);
    for (uint32_t y = 0; y < 64; ++y)
    {
        for (uint32_t x = 0; x < 42; ++x)
        {
            if (!black(pixel_of(image, 64, x, y)))
            {
                ASSERT_FAIL("wrapped to " + at_pixel(x, y));
            }
        }
    }
}

namespace
{
    // A segment in render pixels.
    struct PixelSegment
    {
        double ax = 0.0;
        double ay = 0.0;
        double bx = 0.0;
        double by = 0.0;
    };

    PixelSegment pixel_segment(float ax, float ay, float bx, float by)
    {
        return { static_cast<double>(ax), static_cast<double>(ay), static_cast<double>(bx), static_cast<double>(by) };
    }

    // The distance in render pixels from (x, y) to the segment's line, or infinity where (x, y)
    // projects past either end.
    double segment_distance(const PixelSegment &s, double x, double y)
    {
        const double dx = s.bx - s.ax;
        const double dy = s.by - s.ay;
        const double along = (((x - s.ax) * dx) + ((y - s.ay) * dy)) / ((dx * dx) + (dy * dy));
        if (along < 0.0 || along > 1.0)
        {
            return std::numeric_limits<double>::infinity();
        }
        return std::abs(((x - s.ax) * dy) - ((y - s.ay) * dx)) / std::hypot(dx, dy);
    }

    // A triangle of render-pixel corners in a square orthographic frame of `size` pixels at depth
    // -1 once drawn at moved(0, 0, -1), with the Wireframe edge mask `mask`.
    void add_pixel_triangle(prep::PreparedPrimitive &p, const std::array<float, 6> &corners, float size, uint8_t mask)
    {
        const auto first = static_cast<uint32_t>(p.positions.size());
        for (size_t k = 0; k < 3; ++k)
        {
            p.positions.emplace_back(world_x(corners.at(2 * k), size), world_y(corners.at((2 * k) + 1), size), 0.0f);
            p.normals.emplace_back(0.0f, 0.0f, 1.0f);
            p.indices.push_back(first + static_cast<uint32_t>(k));
        }
        p.edge_masks.push_back(mask);
    }

    // Every pixel in a 5 x 5 block around each sample of each segment that lies within a pixel of
    // that segment alone shows line_coverage of its distance at width 1 within 1 code.
    void expect_segments(
        const std::vector<uint8_t> &image,
        uint32_t size,
        const std::vector<PixelSegment> &segments,
        const std::vector<std::array<double, 2>> &samples,
        const std::string &what
    )
    {
        size_t checked = 0;
        for (const auto &[x, y] : samples)
        {
            for (int dy = -2; dy <= 2; ++dy)
            {
                for (int dx = -2; dx <= 2; ++dx)
                {
                    const auto px = static_cast<uint32_t>(std::floor(x) + dx);
                    const auto py = static_cast<uint32_t>(std::floor(y) + dy);
                    double nearest = std::numeric_limits<double>::infinity();
                    size_t near_count = 0;
                    for (const PixelSegment &s : segments)
                    {
                        const double d = segment_distance(s, px + 0.5, py + 0.5);
                        nearest = std::min(nearest, d);
                        near_count += d < 1.5 ? 1 : 0;
                    }
                    if (near_count != 1)
                    {
                        continue;
                    }
                    const double e = std::clamp(1.0 - nearest, 0.0, 1.0);
                    expect_display(pixel_of(image, size, px, py), { e, e, e }, 1, what + at_pixel(px, py));
                    ++checked;
                }
            }
        }
        ASSERT_TRUE(checked > 5 * samples.size());
    }
} // namespace

// Segments far longer than a tile, one clipped to the guard band at both ends, keep their
// coverage in tiles far from their ends.
TEST(cpu_points_lines, wireframe_long_segments)
{
    constexpr uint32_t size = 512;
    const std::array<float, 6> corners = { 20.25f, 30.5f, 490.75f, 300.25f, 60.5f, 480.5f };
    const std::array<float, 6> clipped = { -30000.0f, 100.5f, 30000.0f, 140.5f, 256.0f, -30000.0f };
    prep::PreparedPrimitive p;
    add_pixel_triangle(p, corners, static_cast<float>(size), 0b111000);
    add_pixel_triangle(p, clipped, static_cast<float>(size), 0b001000);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(p));
    scene.materials = { lit({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = wire_frame(size, 1.0f);
    add_draw(f, 0, 0, moved(0.0f, 0.0f, -1.0f));
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    std::vector<PixelSegment> segments;
    std::vector<std::array<double, 2>> samples;
    for (size_t k = 0; k < 3; ++k)
    {
        const size_t to = (k + 1) % 3;
        const PixelSegment s =
            pixel_segment(corners.at(2 * k), corners.at((2 * k) + 1), corners.at(2 * to), corners.at((2 * to) + 1));
        segments.push_back(s);
        for (const double t : { 0.2, 0.5, 0.8 })
        {
            samples.push_back({ s.ax + ((s.bx - s.ax) * t), s.ay + ((s.by - s.ay) * t) });
        }
    }
    const PixelSegment far = pixel_segment(clipped[0], clipped[1], clipped[2], clipped[3]);
    segments.push_back(far);
    for (const double x : { 40.0, 300.0, 470.0 })
    {
        samples.push_back({ x, far.ay + ((far.by - far.ay) * (x - far.ax) / (far.bx - far.ax)) });
    }
    expect_segments(image, size, segments, samples, "long segments");
}

// Elements wholly outside the frame but inside the guard band, past each side, reach no tile.
// The kernel once gave those past the right or bottom side a tile code off the grid and counted
// it past the end of the tile counts.
TEST(cpu_points_lines, elements_outside_the_frame_reach_nothing)
{
    constexpr uint32_t size = 64;
    constexpr uint32_t tiles_x = size / render::cpu::TILE_SIZE;
    constexpr size_t tiles = size_t{ tiles_x } * tiles_x;
    constexpr size_t spare = 64;
    const render::cpu::FrontFrame frame{ .width = size,
                                         .height = size,
                                         .tiles_x = tiles_x,
                                         .guard_x = 1.0f + ((2.0f * render::cpu::GUARD_PIXELS) / size),
                                         .guard_y = 1.0f + ((2.0f * render::cpu::GUARD_PIXELS) / size) };
    // Local x and y are NDC at clip w 1 and depth 0.5: 1.5 is 16 pixels past a side.
    std::array<float, 16> clip_from_local{};
    clip_from_local[0] = 1.0f;
    clip_from_local[5] = 1.0f;
    clip_from_local[14] = 0.5f;
    clip_from_local[15] = 1.0f;
    // A point near pixel (8, 8), then one past the right, bottom, left and top sides.
    const std::vector<vec3> points = { { -0.734f, 0.734f, 0.0f },
                                       { 1.5f, 0.0f, 0.0f },
                                       { 0.0f, -1.5f, 0.0f },
                                       { -1.5f, 0.0f, 0.0f },
                                       { 0.0f, 1.5f, 0.0f } };
    // Short segments from each point to a neighbor 0.01 to its right.
    std::vector<vec3> ends;
    std::vector<uint32_t> pairs;
    for (const vec3 &p : points)
    {
        pairs.push_back(static_cast<uint32_t>(ends.size()));
        ends.push_back(p);
        pairs.push_back(static_cast<uint32_t>(ends.size()));
        ends.emplace_back(p.x + 0.01f, p.y, p.z);
    }
    // One triangle per point, its three edges drawn.
    std::vector<vec3> corners;
    std::vector<uint32_t> triangles;
    for (const vec3 &p : points)
    {
        for (const vec3 &d : { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.01f, 0.0f, 0.0f }, vec3{ 0.0f, 0.01f, 0.0f } })
        {
            triangles.push_back(static_cast<uint32_t>(corners.size()));
            corners.emplace_back(p.x + d.x, p.y + d.y, p.z);
        }
    }
    const std::vector<uint8_t> masks(points.size(), 0b111000);
    struct Case
    {
        const char *name;
        render::cpu::ElementKind kind;
        const std::vector<vec3> *positions;
        const uint32_t *indices;
        size_t elements;
        size_t per_point; // elements of each point
    };
    const std::array<Case, 3> cases = {
        Case{ "points", render::cpu::ElementKind::CirclePoints, &points, nullptr, points.size(), 1 },
        Case{ "lines", render::cpu::ElementKind::Lines, &ends, pairs.data(), points.size(), 1 },
        Case{ "wireframe", render::cpu::ElementKind::Wire, &corners, triangles.data(), 3 * points.size(), 3 }
    };
    for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
    {
        for (const Case &c : cases)
        {
            const std::string name = std::string(render::cpu::level_name(*kernels)) + " " + c.name;
            std::vector<uint32_t> counts(tiles + 1 + spare, 0);
            std::vector<uint32_t> reached(c.elements, 0);
            const render::cpu::ElementJob job{ .kind = c.kind,
                                               .positions = c.positions->data(),
                                               .indices = c.indices,
                                               .edge_masks = masks.data(),
                                               .clip_from_local = clip_from_local,
                                               .first = 0,
                                               .end = c.elements,
                                               .reach = 1.5f,
                                               .tile_counts = counts.data(),
                                               .reached = reached.data() };
            kernels->bin_elements(frame, job);
            for (size_t e = 0; e < c.elements; ++e)
            {
                const bool inside = e < c.per_point;
                if (inside ? reached[e] != 0 : reached[e] != render::cpu::REACH_NONE)
                {
                    ASSERT_FAIL(name + ": element " + std::to_string(e) + " reached " + std::to_string(reached[e]));
                }
            }
            ASSERT_EQ(counts[1], c.per_point);
            ASSERT_TRUE(std::all_of(counts.begin() + 2, counts.end(), [](uint32_t n) { return n == 0; }));
        }
    }
}

// Short and long edges of two instances alternate in one tile, so its runs of entries mix both
// and end where the instance changes.
TEST(cpu_points_lines, wireframe_mixed_tile)
{
    constexpr uint32_t size = 256;
    constexpr float shift = 15.0f;
    prep::PreparedPrimitive p;
    std::vector<PixelSegment> segments;
    std::vector<std::array<double, 2>> samples;
    for (uint32_t k = 0; k < 6; ++k)
    {
        const float y = 33.25f + (2.5f * static_cast<float>(k));
        const float x0 = k % 2 == 0 ? 36.25f : 5.5f;
        const float x1 = k % 2 == 0 ? 41.75f : 250.5f;
        add_pixel_triangle(p, { x0, y, x1, y, x0, y + 100.0f }, static_cast<float>(size), 0b001000);
        for (const float moved_by : { 0.0f, shift })
        {
            segments.push_back(pixel_segment(x0, y + moved_by, x1, y + moved_by));
            samples.push_back({ 38.5, static_cast<double>(y + moved_by) });
        }
    }
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(p));
    scene.materials = { lit({ 0.5f, 0.5f, 0.5f }) };
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    frame::FrameDesc f = wire_frame(size, 1.0f);
    frame::Draw draw;
    draw.instance_count = 2;
    f.draws.push_back(draw);
    f.instances = { moved(0.0f, 0.0f, -1.0f), moved(0.0f, -2.0f * shift / static_cast<float>(size), -1.0f) };
    f.instance_nodes = { 0, 1 };
    const std::vector<uint8_t> image = bytes_of(cpu->render(f));
    expect_segments(image, size, segments, samples, "mixed tile");
}

namespace
{
    // Points enough for several front-end chunks, of both shapes and two sizes, segments, and a
    // sphere and a square, all crossing tile edges in a perspective view.
    prep::PreparedScene busy_scene()
    {
        prep::PreparedScene scene;
        std::vector<vec3> cloud;
        std::vector<vec3> ends;
        std::vector<uint32_t> pairs;
        uint32_t state = 12345;
        const auto next = [&state]()
        {
            state = (state * 1664525u) + 1013904223u;
            return (static_cast<float>(state >> 8U) / static_cast<float>(1U << 24U)) - 0.5f;
        };
        cloud.reserve(9000);
        for (uint32_t i = 0; i < 9000; ++i)
        {
            cloud.emplace_back(next() * 3.0f, next() * 2.0f, next() * 2.0f);
        }
        for (uint32_t i = 0; i < 600; ++i)
        {
            const vec3 a = { next() * 3.0f, next() * 2.0f, next() * 2.0f };
            ends.push_back(a);
            ends.push_back(a + vec3{ next(), next(), next() * 4.0f });
            pairs.push_back(2 * i);
            pairs.push_back((2 * i) + 1);
        }
        prep::PreparedPrimitive colored = points(cloud);
        for (size_t i = 0; i < cloud.size(); ++i)
        {
            colored.colors.push_back({ static_cast<uint16_t>(i * 977U), static_cast<uint16_t>(i * 331U), 40000, 65535 }
            );
        }
        scene.meshes.push_back(mesh_of(colored));
        scene.meshes.push_back(mesh_of(lines(ends, pairs)));
        scene.meshes.push_back(mesh_of(sphere(16, 32)));
        scene.meshes.push_back(mesh_of(rect(-0.6f, -0.6f, 0.6f, 0.6f)));
        scene.materials = { lit({ 0.9f, 0.8f, 0.7f }), lit({ 0.4f, 0.7f, 0.3f }) };
        return scene;
    }

    frame::FrameDesc busy_frame(uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = frame_of(width, height, false);
        f.look.tone_mapper = frame::ToneMapper::KhronosNeutral;
        f.lights.push_back(directional({ -0.3f, -0.8f, -0.5f }, 3.0f));
        add_draw(f, 0, 0, moved(0.0f, 0.0f, -4.0f), frame::DrawClass::Points, 3.0f);
        add_draw(f, 0, 1, moved(0.2f, 0.1f, -5.0f), frame::DrawClass::Points, 7.0f, frame::PointShape::Sphere);
        add_draw(f, 1, 0, moved(0.0f, 0.0f, -4.0f), frame::DrawClass::Lines, 2.0f);
        add_draw(f, 2, 0, moved(-1.0f, 0.2f, -4.0f));
        add_draw(f, 3, 1, moved(1.0f, -0.4f, -3.5f), frame::DrawClass::Blend);
        return f;
    }

    // `f` over busy_scene at 1, 3 and 16 threads, and at the baseline level within the last bits
    // of the shared math.
    void expect_threads_and_levels(const frame::FrameDesc &f, const std::string &name)
    {
        const prep::PreparedScene scene = busy_scene();
        std::vector<uint8_t> reference;
        for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
        {
            platform::ThreadPool pool(threads);
            const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
            upload(*cpu, scene);
            const std::vector<uint8_t> image = bytes_of(cpu->render(f));
            if (reference.empty())
            {
                reference = image;
            }
            if (image != reference || bytes_of(cpu->render(f)) != reference)
            {
                ASSERT_FAIL(name + " at " + std::to_string(threads) + " threads");
            }
        }
        platform::ThreadPool pool(4);
        const std::unique_ptr<render::Backend> baseline = cpu_backend(pool, render::CpuIsa::Baseline);
        upload(*baseline, scene);
        const std::vector<uint8_t> low = bytes_of(baseline->render(f));
        int worst = 0;
        for (size_t i = 0; i < low.size(); ++i)
        {
            worst = std::max(worst, std::abs(static_cast<int>(low[i]) - static_cast<int>(reference[i])));
        }
        if (worst > 1)
        {
            ASSERT_FAIL(name + " at the baseline level: " + std::to_string(worst) + " codes");
        }
    }
} // namespace

// Points, lines and the Wireframe are identical at every thread count, and the baseline level
// differs from the best one only in the last bits of the shared math.
TEST(cpu_points_lines, threads_and_levels)
{
    const frame::FrameDesc base = busy_frame(211, 137);
    expect_threads_and_levels(base, "pbr");
    frame::FrameDesc f = base;
    f.look.inspect = frame::Inspect::Normals;
    expect_threads_and_levels(f, "normals view");
    f = base;
    f.look.style = frame::Style::Wireframe;
    f.look.wire_color = { 0.9f, 0.9f, 0.2f };
    f.look.line_width = 2.0f;
    expect_threads_and_levels(f, "wireframe");
    f.view.supersample = 3;
    f.view.render_width *= 3;
    f.view.render_height *= 3;
    expect_threads_and_levels(f, "wireframe at supersample 3");
}
