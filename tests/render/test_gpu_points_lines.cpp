#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"
#include "tests/render/render_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    using render_test::bounds_of;
    using render_test::mesh_of;
    using render_test::upload;

    namespace ref = shared_math_cases::reference;
    using D3 = std::array<double, 3>;
    using Pixel = std::array<uint8_t, 4>;

    constexpr float ZNEAR = 0.01f;
    // Orthographic frames are WIDTH by HEIGHT pixels of one unit each, centered on the -Z axis, so
    // world x is the pixel x minus 32 and world y is 24 minus the pixel y.
    constexpr uint32_t WIDTH = 64;
    constexpr uint32_t HEIGHT = 48;
    // The outlined square's half extent: its left edge falls at pixel x 21.25, so the centers of
    // columns 19 to 23 lie 1.75 and 0.75 pixels outside it and 0.25, 1.25 and 2.25 inside.
    constexpr double HALF = 10.75;
    constexpr uint32_t ROW = 24;
    constexpr std::array<uint32_t, 5> NEAR_EDGE = { 19, 20, 21, 22, 23 };
    constexpr std::array<double, 5> EDGE_DISTANCE = { 1.75, 0.75, 0.25, 1.25, 2.25 };

    constexpr D3 WHITE = { 1.0, 1.0, 1.0 };
    constexpr D3 WIRE = { 0.9, 0.3, 0.05 };

    // The eye at the origin looking down -Z over a black background, without tone mapping, so a
    // pixel shows its radiance clamped to 1. Orthographic views are `half` units tall each way.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, std::optional<float> half, uint32_t supersample = 1)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        f.look.wire_color = { static_cast<float>(WIRE[0]), static_cast<float>(WIRE[1]), static_cast<float>(WIRE[2]) };
        frame::View &v = f.view;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        v.projection =
            half ? orthographic_reverse_z(*half, aspect, ZNEAR, 100.0f) : perspective_reverse_z(1.0f, aspect, ZNEAR);
        v.projection_kind = half ? scene::Projection::Orthographic : scene::Projection::Perspective;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.supersample = supersample;
        v.render_width = width * supersample;
        v.render_height = height * supersample;
        v.output_width = width;
        v.output_height = height;
        return f;
    }

    frame::FrameDesc ortho_frame(uint32_t supersample = 1)
    {
        return frame_of(WIDTH, HEIGHT, static_cast<float>(HEIGHT) / 2.0f, supersample);
    }

    frame::FrameDesc perspective_frame()
    {
        return frame_of(WIDTH, HEIGHT, std::nullopt);
    }

    // Draws mesh `mesh` with `material` as one instance moved by `offset`. Points and lines are
    // `size` output pixels.
    void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        frame::DrawClass draw_class = frame::DrawClass::Opaque,
        float size = 1.0f,
        frame::PointShape shape = frame::PointShape::Circle,
        const vec3 &offset = {}
    )
    {
        frame::InstanceTransform t;
        t.rows = { vec4{ 1.0f, 0.0f, 0.0f, offset.x }, vec4{ 0.0f, 1.0f, 0.0f, offset.y },
                   vec4{ 0.0f, 0.0f, 1.0f, offset.z } };
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.draw_class = draw_class;
        draw.point_shape = shape;
        draw.size = size;
        f.draws.push_back(draw);
        f.instances.push_back(t);
        f.instance_nodes.push_back(0);
    }

    void add_points(frame::FrameDesc &f, uint32_t mesh, uint32_t material, float size, frame::PointShape shape)
    {
        add_draw(f, mesh, material, frame::DrawClass::Points, size, shape);
    }

    void add_lines(frame::FrameDesc &f, uint32_t mesh, uint32_t material, float width)
    {
        add_draw(f, mesh, material, frame::DrawClass::Lines, width);
    }

    // The image without row padding.
    struct Pixels
    {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> rgba;

        [[nodiscard]] Pixel at(uint32_t x, uint32_t y) const
        {
            const size_t i = ((size_t{ y } * width) + x) * 4;
            return { rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3] };
        }

        [[nodiscard]] bool black(uint32_t x, uint32_t y) const
        {
            const Pixel p = at(x, y);
            return p[0] == 0 && p[1] == 0 && p[2] == 0;
        }
    };

    Pixels pixels_of(const render::Image &image)
    {
        Pixels p{ image.width, image.height, {} };
        p.rgba.reserve(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            const uint8_t *row = image.row(y);
            p.rgba.insert(p.rgba.end(), row, row + (size_t{ image.width } * 4));
        }
        return p;
    }

    int code_of(double linear)
    {
        return static_cast<int>(std::floor((ref::srgb_encode(ref::clamp01(linear)) * 255.0) + 0.5));
    }

    // Fails unless every channel's code is within `tolerance` of the linear value's code.
    void expect_codes(const Pixel &p, const D3 &linear, int tolerance, std::string_view what)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            const int want = code_of(linear.at(c));
            if (std::abs(static_cast<int>(p.at(c)) - want) > tolerance)
            {
                ASSERT_FAIL(
                    std::string(what) + ": channel " + std::to_string(c) + " is " + std::to_string(p.at(c)) +
                    ", want " + std::to_string(want) + " (" + std::to_string(linear.at(c)) + ")"
                );
            }
        }
    }

    bool ran(const render::Backend &backend, std::string_view pass)
    {
        return std::ranges::any_of(
            backend.stats().passes, [pass](const render::PassTime &p) { return std::string_view(p.pass) == pass; }
        );
    }

    bool ran_transparent(const render::Backend &backend)
    {
        return std::ranges::any_of(
            backend.stats().passes, [](const render::PassTime &p)
            { return std::string_view(p.pass).find("transparent") != std::string_view::npos; }
        );
    }

    D3 scaled(const D3 &a, double t)
    {
        return { a[0] * t, a[1] * t, a[2] * t };
    }

    D3 mix(const D3 &a, const D3 &b, double t)
    {
        return { a[0] + ((b[0] - a[0]) * t), a[1] + ((b[1] - a[1]) * t), a[2] + ((b[2] - a[2]) * t) };
    }

    vec3 narrow(const D3 &v)
    {
        return { static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]) };
    }

    // The coverage of a line `width` pixels wide at `distance` pixels from its axis
    // (shared/styles.slang's line_coverage).
    double coverage(double distance, double width)
    {
        return ref::clamp01((width / 2.0) + 0.5 - distance);
    }

    prep::PreparedMesh points(const std::vector<D3> &at)
    {
        prep::PreparedPrimitive primitive;
        primitive.topology = scene::Topology::Points;
        for (const D3 &p : at)
        {
            primitive.positions.push_back(narrow(p));
        }
        return mesh_of(std::move(primitive));
    }

    // Segments between consecutive pairs of `at`.
    prep::PreparedMesh lines(const std::vector<D3> &at)
    {
        prep::PreparedPrimitive primitive;
        primitive.topology = scene::Topology::Lines;
        for (const D3 &p : at)
        {
            primitive.indices.push_back(static_cast<uint32_t>(primitive.positions.size()));
            primitive.positions.push_back(narrow(p));
        }
        return mesh_of(std::move(primitive));
    }

    // Triangles facing +Z with `masks` as their edge masks.
    prep::PreparedMesh triangles(const std::vector<D3> &at, std::vector<uint32_t> indices, std::vector<uint8_t> masks)
    {
        prep::PreparedPrimitive primitive;
        for (const D3 &p : at)
        {
            primitive.positions.push_back(narrow(p));
        }
        primitive.normals.assign(at.size(), vec3{ 0.0f, 0.0f, 1.0f });
        primitive.indices = std::move(indices);
        primitive.edge_masks = std::move(masks);
        return mesh_of(std::move(primitive));
    }

    // A square in the plane z = `z` facing +Z, `half` wide each way around (cx, cy), as two triangles
    // whose edge masks draw its outline in the Wireframe style and not the diagonal.
    prep::PreparedMesh square(double z, double half, double cx = 0.0, double cy = 0.0)
    {
        return triangles(
            { D3{ cx - half, cy - half, z }, D3{ cx + half, cy - half, z }, D3{ cx + half, cy + half, z },
              D3{ cx - half, cy + half, z } },
            { 0, 1, 2, 0, 2, 3 }, { 0b011011, 0b110110 }
        );
    }

    prep::Material unlit(const D3 &color, double alpha = 1.0)
    {
        prep::Material m;
        m.unlit = true;
        m.base_color = { static_cast<float>(color[0]), static_cast<float>(color[1]), static_cast<float>(color[2]),
                         static_cast<float>(alpha) };
        return m;
    }

    prep::Material lit_material(const D3 &base_color)
    {
        prep::Material m;
        m.base_color = { static_cast<float>(base_color[0]), static_cast<float>(base_color[1]),
                         static_cast<float>(base_color[2]), 1.0f };
        m.metallic = 0.0f;
        m.roughness = 0.5f;
        return m;
    }

    frame::Light directional(const D3 &travel, double radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        const double norm = std::sqrt((travel[0] * travel[0]) + (travel[1] * travel[1]) + (travel[2] * travel[2]));
        l.direction = narrow({ travel[0] / norm, travel[1] / norm, travel[2] / norm });
        const auto r = static_cast<float>(radiance);
        l.radiance = { r, r, r };
        l.range = std::numeric_limits<float>::infinity();
        return l;
    }

    // Gives directional light `light` its map over `bounds`, whose center is the shadow anchor. The
    // world is the camera space of frame_of, so the eye is at the origin.
    void add_map(frame::FrameDesc &f, uint32_t light, const prep::WorldBounds &bounds)
    {
        frame::Light &l = f.lights.at(light);
        const dvec3 travel = { static_cast<double>(l.direction.x), static_cast<double>(l.direction.y),
                               static_cast<double>(l.direction.z) };
        frame::ShadowMap map = frame::fit_shadow_map({ frame::LightType::Directional, {}, travel, 0.0 }, bounds);
        map.light = light;
        l.shadow_map = static_cast<uint32_t>(f.shadow_maps.size());
        f.shadow_maps.push_back(map);
        f.shadow_anchor = bounds.center;
        const dvec3 offset = -bounds.center;
        f.eye_from_anchor = { static_cast<float>(offset.x), static_cast<float>(offset.y),
                              static_cast<float>(offset.z) };
    }

    // Camera-space point `p` through the frame's projection: x and y in render pixels, then clip w.
    std::array<double, 3> project(const frame::FrameDesc &f, const D3 &p)
    {
        const mat4 &m = f.view.projection;
        std::array<double, 4> clip{};
        for (size_t r = 0; r < 4; ++r)
        {
            clip.at(r) = (static_cast<double>(m.m[0][r]) * p[0]) + (static_cast<double>(m.m[1][r]) * p[1]) +
                         (static_cast<double>(m.m[2][r]) * p[2]) + static_cast<double>(m.m[3][r]);
        }
        return { ((clip[0] / clip[3]) + 1.0) * 0.5 * f.view.render_width,
                 (1.0 - (clip[1] / clip[3])) * 0.5 * f.view.render_height, clip[3] };
    }

    // The output pixels some opaque surface covers, of every `step`th column and row.
    std::vector<std::array<uint32_t, 2>> covered(const render::Backend &backend, uint32_t step = 1)
    {
        std::vector<std::array<uint32_t, 2>> out;
        for (uint32_t y = 0; y < HEIGHT; y += step)
        {
            for (uint32_t x = 0; x < WIDTH; x += step)
            {
                if (backend.id_at(x, y))
                {
                    out.push_back({ x, y });
                }
            }
        }
        return out;
    }

    // Fails unless the pixels within `distance` of the center of pixel (cx, cy) are WHITE and the
    // rest black: the coverage a circle point of side 2 `distance` there gives.
    void expect_disc(const Pixels &image, uint32_t cx, uint32_t cy, double distance, std::string_view what)
    {
        for (uint32_t y = 0; y < image.height; ++y)
        {
            for (uint32_t x = 0; x < image.width; ++x)
            {
                const double dx = static_cast<double>(x) - static_cast<double>(cx);
                const double dy = static_cast<double>(y) - static_cast<double>(cy);
                const bool inside = (dx * dx) + (dy * dy) <= distance * distance;
                const Pixel p = image.at(x, y);
                const bool white = p[0] == 255 && p[1] == 255 && p[2] == 255;
                if (inside ? !white : !image.black(x, y))
                {
                    ASSERT_FAIL(std::string(what) + ": pixel " + std::to_string(x) + ", " + std::to_string(y));
                }
            }
        }
    }

    frame::FrameDesc wire_frame(float width, uint32_t supersample = 1)
    {
        frame::FrameDesc f = ortho_frame(supersample);
        f.look.style = frame::Style::Wireframe;
        f.look.line_width = width;
        return f;
    }

    // The outlined square in front of the eye.
    prep::PreparedScene square_scene()
    {
        prep::PreparedScene scene;
        scene.meshes = { square(-3.0, HALF) };
        scene.materials = { unlit(WHITE) };
        return scene;
    }

    void expect_wire(const Pixels &image, uint32_t x, uint32_t y, double c, std::string_view what)
    {
        expect_codes(image.at(x, y), scaled(WIRE, c), 1, what);
    }

    // A mesh whose last two triangles are the outlined square, after `junk` triangles off to the left
    // with every edge marked: the square's segments come after several build blocks and draw chunks.
    prep::PreparedMesh junk_then_square(uint32_t junk)
    {
        std::vector<D3> at;
        std::vector<uint32_t> indices;
        std::vector<uint8_t> masks;
        for (uint32_t t = 0; t < junk; ++t)
        {
            const double y = -20.0 + (0.01 * t);
            for (const D3 &p : { D3{ -1000.0, y, -3.0 }, D3{ -999.0, y, -3.0 }, D3{ -1000.0, y + 1.0, -3.0 } })
            {
                indices.push_back(static_cast<uint32_t>(at.size()));
                at.push_back(p);
            }
            masks.push_back(0b111111);
        }
        const auto first = static_cast<uint32_t>(at.size());
        for (const D3 &p :
             { D3{ -HALF, -HALF, -3.0 }, D3{ HALF, -HALF, -3.0 }, D3{ HALF, HALF, -3.0 }, D3{ -HALF, HALF, -3.0 } })
        {
            at.push_back(p);
        }
        for (const uint32_t i : { 0U, 1U, 2U, 0U, 2U, 3U })
        {
            indices.push_back(first + i);
        }
        masks.push_back(0b011011);
        masks.push_back(0b110110);
        return triangles(at, std::move(indices), std::move(masks));
    }
} // namespace

// A circle point of side 5 on a pixel center covers the pixel centers within 2.5 pixels of it, and
// a sphere point the same ones.
TEST(gpu_points_lines, point_coverage)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { points({ { 0.5, 0.5, -3.0 } }) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    for (const frame::PointShape shape : { frame::PointShape::Circle, frame::PointShape::Sphere })
    {
        frame::FrameDesc f = ortho_frame();
        add_points(f, 0, 0, 5.0f, shape);
        expect_disc(pixels_of(gpu.render(f)), 32, 23, 2.5, shape == frame::PointShape::Circle ? "circle" : "sphere");
    }
}

// Point sizes are output pixels: at supersample 2 the point covers the same output pixels as at
// supersample 1, where a side of 3 render pixels would cover only the middle one fully.
TEST(gpu_points_lines, points_and_supersampling)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { points({ { 0.5, 0.5, -3.0 } }) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    std::array<std::vector<std::array<uint32_t, 2>>, 2> footprints;
    for (uint32_t s = 1; s <= 2; ++s)
    {
        frame::FrameDesc f = ortho_frame(s);
        add_points(f, 0, 0, 3.0f, frame::PointShape::Circle);
        const Pixels image = pixels_of(gpu.render(f));
        for (uint32_t y = 0; y < HEIGHT; ++y)
        {
            for (uint32_t x = 0; x < WIDTH; ++x)
            {
                if (!image.black(x, y))
                {
                    footprints.at(s - 1).push_back({ x, y });
                }
            }
        }
    }
    ASSERT_EQ(footprints[0].size(), size_t{ 9 });
    ASSERT_TRUE(footprints[0] == footprints[1]);
}

// A sphere point's front is the center moved toward the eye by r sqrt(1 - |rho|^2), r the world
// radius of half its side at the center's depth. A plane half a radius in front of the center hides
// the sphere where |rho|^2 > 0.75 and nowhere else.
TEST(gpu_points_lines, sphere_depth)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr double D = 5.0;
    constexpr double SIDE = 21.0;
    frame::FrameDesc f = perspective_frame();
    const double r = (SIDE * D) / (static_cast<double>(f.view.projection.m[0][0]) * WIDTH);
    constexpr D3 RED = { 1.0, 0.0, 0.0 };
    constexpr D3 BLUE = { 0.0, 0.0, 1.0 };
    prep::PreparedScene scene;
    scene.meshes = { points({ { 0.0, 0.0, -D } }), square(-(D - (0.5 * r)), 3.0) };
    scene.materials = { unlit(RED), unlit(BLUE) };
    upload(gpu, scene);
    add_points(f, 0, 0, static_cast<float>(SIDE), frame::PointShape::Sphere);
    add_draw(f, 1, 1);
    const Pixels image = pixels_of(gpu.render(f));
    uint32_t front = 0;
    uint32_t behind = 0;
    for (uint32_t y = 12; y < 36; ++y)
    {
        for (uint32_t x = 20; x < 44; ++x)
        {
            const double rx = (x + 0.5 - 32.0) / (SIDE / 2.0);
            const double ry = (24.0 - (y + 0.5)) / (SIDE / 2.0);
            const double r2 = (rx * rx) + (ry * ry);
            if (r2 < 0.7)
            {
                expect_codes(image.at(x, y), RED, 0, "sphere in front");
                ++front;
            }
            else if (r2 > 0.8)
            {
                expect_codes(image.at(x, y), BLUE, 0, "plane in front");
                ++behind;
            }
        }
    }
    ASSERT_TRUE(front > 100 && behind > 100);

    // The center pixel's distance along its ray.
    const double rx = 0.5 / (SIDE / 2.0);
    const double lift = r * std::sqrt(1.0 - (2.0 * rx * rx));
    const double nx = (32.5 / 32.0) - 1.0;
    const double ny = 1.0 - (24.5 / 24.0);
    const double ray = std::sqrt(
        1.0 + std::pow(nx / static_cast<double>(f.view.projection.m[0][0]), 2.0) +
        std::pow(ny / static_cast<double>(f.view.projection.m[1][1]), 2.0)
    );
    ASSERT_NEAR(static_cast<double>(gpu.depth_at(32, 24)), (D - lift) * ray, 2e-3);
}

// Every pixel a round point covers holds that point's ids, also beside the pixels it discards.
TEST(gpu_points_lines, round_points_keep_their_ids_at_the_edge)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr double SIDE = 21.0;
    prep::PreparedScene scene;
    // Only the last point is in front of the eye, so its index is not 0.
    scene.meshes = { points({ { 0.0, 0.0, 5.0 }, { 0.0, 0.0, 5.0 }, { 0.0, 0.0, 5.0 }, { 0.0, 0.0, -5.0 } }) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    for (const frame::PointShape shape : { frame::PointShape::Circle, frame::PointShape::Sphere })
    {
        frame::FrameDesc f = perspective_frame();
        // The first draw's point is too small to cover a pixel, and the second draw is not instance 0.
        add_points(f, 0, 0, 0.0f, shape);
        add_points(f, 0, 0, static_cast<float>(SIDE), shape);
        (void)gpu.render(f);
        uint32_t wrong = 0;
        for (uint32_t y = 12; y < 36; ++y)
        {
            for (uint32_t x = 20; x < 44; ++x)
            {
                const double rx = (x + 0.5 - 32.0) / (SIDE / 2.0);
                const double ry = (y + 0.5 - 24.0) / (SIDE / 2.0);
                const std::optional<render::Hit> hit = gpu.id_at(x, y);
                const bool inside = (rx * rx) + (ry * ry) <= 1.0;
                const bool right = hit ? inside && hit->draw == 1 && hit->primitive == 3 : !inside;
                wrong += right ? 0 : 1;
            }
        }
        ASSERT_EQ(wrong, 0U);
    }
}

// Points behind the eye, before the near plane or past the far plane of an orthographic view draw
// nothing and leave nothing to pick. Perspective views have no far plane.
TEST(gpu_points_lines, dropped_points)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { points({ { 0.5, 0.5, 3.0 }, { 0.5, 0.5, -0.005 }, { 0.5, 0.5, -150.0 } }),
                     points({ { 0.5, 0.5, 3.0 }, { 0.5, 0.5, -0.005 } }) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    for (const bool perspective : { false, true })
    {
        frame::FrameDesc f = perspective ? perspective_frame() : ortho_frame();
        const uint32_t mesh = perspective ? 1 : 0;
        for (const frame::PointShape shape : { frame::PointShape::Circle, frame::PointShape::Sphere })
        {
            f.draws.clear();
            f.instances.clear();
            f.instance_nodes.clear();
            add_points(f, mesh, 0, 9.0f, shape);
            const Pixels image = pixels_of(gpu.render(f));
            for (uint32_t y = 0; y < HEIGHT; ++y)
            {
                for (uint32_t x = 0; x < WIDTH; ++x)
                {
                    ASSERT_TRUE(image.black(x, y));
                }
            }
            // A point 9 pixels wide would cover a pixel of every third column and row.
            ASSERT_TRUE(covered(gpu, 3).empty());
        }
    }
}

// A segment 3 pixels wide along row 20.5 from x 15 to 45 covers rows 19 to 21 and columns 15 to 44:
// its ends are flat and stop at the end points.
TEST(gpu_points_lines, line_coverage_and_flat_ends)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { lines({ { -17.0, 3.5, -3.0 }, { 13.0, 3.5, -3.0 } }) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    frame::FrameDesc f = ortho_frame();
    add_lines(f, 0, 0, 3.0f);
    const Pixels image = pixels_of(gpu.render(f));
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            const bool inside = y >= 19 && y <= 21 && x >= 15 && x <= 44;
            const Pixel p = image.at(x, y);
            ASSERT_TRUE(inside ? (p[0] == 255 && p[1] == 255 && p[2] == 255) : image.black(x, y));
        }
    }
}

// Lines draw in the opaque pass whatever their material, so the pass's features cover blend
// materials too: here the scene's only unlit material is a blend one, and without its feature the
// line would shade lit, black with no lights.
TEST(gpu_points_lines, lines_shade_blend_materials)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { lines({ { -17.0, 3.5, -3.0 }, { 13.0, 3.5, -3.0 } }) };
    prep::Material material = unlit(WHITE);
    material.alpha_class = prep::AlphaClass::Blend;
    scene.materials = { material };
    upload(gpu, scene);
    frame::FrameDesc f = ortho_frame();
    add_lines(f, 0, 0, 3.0f);
    const Pixel p = pixels_of(gpu.render(f)).at(30, 20);
    ASSERT_TRUE(p[0] == 255 && p[1] == 255 && p[2] == 255);
}

// A segment from in front of the eye to behind it is clipped at the near plane: it runs from its
// front end down off the screen and nothing wraps to the top half.
TEST(gpu_points_lines, line_near_clip)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr D3 FRONT = { 0.0, -0.2, -2.0 };
    prep::PreparedScene scene;
    scene.meshes = { lines({ FRONT, { 0.0, -0.2, 2.0 } }) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    frame::FrameDesc f = perspective_frame();
    add_lines(f, 0, 0, 2.0f);
    const Pixels image = pixels_of(gpu.render(f));
    const auto top = static_cast<uint32_t>(project(f, FRONT)[1]);
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            if (y + 1 < top || (y > top + 1 && x != 31 && x != 32))
            {
                ASSERT_TRUE(image.black(x, y));
            }
            else if (y > top + 1)
            {
                ASSERT_TRUE(!image.black(x, y));
                ASSERT_TRUE(gpu.id_at(x, y).has_value());
            }
        }
    }
}

// Vertex colors along a segment in perspective mix at the point of the segment each pixel center
// projects onto, not at its screen fraction.
TEST(gpu_points_lines, line_attributes)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr D3 A = { -1.0, 0.0, -2.0 };
    constexpr D3 B = { 1.5, 0.0, -6.0 };
    constexpr D3 RED = { 1.0, 0.0, 0.0 };
    constexpr D3 BLUE = { 0.0, 0.0, 1.0 };
    prep::PreparedScene scene;
    scene.meshes = { lines({ A, B }) };
    scene.meshes[0].primitives[0].colors = { prep::Color16{ 65535, 0, 0, 65535 }, prep::Color16{ 0, 0, 65535, 65535 } };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    frame::FrameDesc f = perspective_frame();
    f.look.style = frame::Style::Unlit;
    add_lines(f, 0, 0, 2.0f);
    const Pixels image = pixels_of(gpu.render(f));
    const std::array<double, 3> a = project(f, A);
    const std::array<double, 3> b = project(f, B);
    const double half_width = f.view.render_width * 0.5;
    uint32_t checked = 0;
    for (auto x = static_cast<uint32_t>(a[0]) + 2; x + 2 < static_cast<uint32_t>(b[0]); ++x)
    {
        // The pixel center's x in clip space over w, solved for the segment parameter.
        const double ndc = ((x + 0.5) / half_width) - 1.0;
        const auto p00 = static_cast<double>(f.view.projection.m[0][0]);
        const double s = ((-ndc * A[2]) - (p00 * A[0])) / ((p00 * (B[0] - A[0])) + (ndc * (B[2] - A[2])));
        for (const uint32_t y : { 23U, 24U })
        {
            expect_codes(image.at(x, y), mix(RED, BLUE, s), 1, "column " + std::to_string(x));
        }
        ++checked;
    }
    ASSERT_TRUE(checked > 20);
}

// A sphere point's pixels show the impostor normal rho.x right + rho.y up + sqrt(1 - |rho|^2)
// toward the eye in the normals view; a circle's show the toward-eye normal.
TEST(gpu_points_lines, impostor_normals)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { points({ { 0.5, 0.5, -3.0 } }) };
    scene.materials = { lit_material({ 0.5, 0.5, 0.5 }) };
    upload(gpu, scene);
    constexpr double SIDE = 31.0;
    const auto normal_codes = [](const D3 &n)
    {
        return D3{ ref::srgb_decode((0.5 * n[0]) + 0.5), ref::srgb_decode((0.5 * n[1]) + 0.5),
                   ref::srgb_decode((0.5 * n[2]) + 0.5) };
    };
    for (const frame::PointShape shape : { frame::PointShape::Circle, frame::PointShape::Sphere })
    {
        frame::FrameDesc f = ortho_frame();
        f.look.inspect = frame::Inspect::Normals;
        add_points(f, 0, 0, static_cast<float>(SIDE), shape);
        const Pixels image = pixels_of(gpu.render(f));
        for (uint32_t y = 8; y < 40; ++y)
        {
            for (uint32_t x = 17; x < 48; ++x)
            {
                const double rx = (static_cast<double>(x) - 32.0) / (SIDE / 2.0);
                const double ry = (23.0 - static_cast<double>(y)) / (SIDE / 2.0);
                const double r2 = (rx * rx) + (ry * ry);
                if (r2 > 0.95)
                {
                    continue;
                }
                const D3 n =
                    shape == frame::PointShape::Sphere ? D3{ rx, ry, std::sqrt(1.0 - r2) } : D3{ 0.0, 0.0, 1.0 };
                expect_codes(
                    image.at(x, y), normal_codes(n), 1, "normal at " + std::to_string(x) + ", " + std::to_string(y)
                );
            }
        }
    }
}

// Every style and view shades points and lines: their pixels are not the black background, and an
// Unlit circle is one color.
TEST(gpu_points_lines, points_in_every_style)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { points({ { -9.5, 0.5, -3.0 } }), lines({ { 5.0, -10.0, -3.0 }, { 15.0, 10.0, -3.0 } }) };
    scene.materials = { lit_material({ 0.5, 0.5, 0.5 }) };
    upload(gpu, scene);
    struct Case
    {
        frame::Style style;
        frame::Inspect inspect;
    };
    constexpr std::array<Case, 6> cases = { {
        { frame::Style::Pbr, frame::Inspect::None },
        { frame::Style::Solid, frame::Inspect::None },
        { frame::Style::Unlit, frame::Inspect::None },
        { frame::Style::Pbr, frame::Inspect::BaseColor },
        { frame::Style::Pbr, frame::Inspect::Normals },
        { frame::Style::Pbr, frame::Inspect::UvChecker },
    } };
    for (const frame::PointShape shape : { frame::PointShape::Circle, frame::PointShape::Sphere })
    {
        std::vector<std::array<uint32_t, 2>> hit;
        for (size_t k = 0; k < cases.size(); ++k)
        {
            frame::FrameDesc f = ortho_frame();
            f.look.style = cases.at(k).style;
            f.look.inspect = cases.at(k).inspect;
            f.lights = { directional({ 0.0, 0.0, -1.0 }, 3.0) };
            add_points(f, 0, 0, 9.0f, shape);
            add_lines(f, 1, 0, 3.0f);
            const Pixels image = pixels_of(gpu.render(f));
            // None of these looks changes the coverage, and each query is a readback.
            if (k == 0)
            {
                hit = covered(gpu);
                ASSERT_TRUE(hit.size() > 60);
            }
            for (const auto &[x, y] : hit)
            {
                if (image.black(x, y))
                {
                    ASSERT_FAIL(
                        "case " + std::to_string(k) + ": pixel " + std::to_string(x) + ", " + std::to_string(y) +
                        " is black"
                    );
                }
                if (cases.at(k).style == frame::Style::Unlit && shape == frame::PointShape::Circle && x < 32)
                {
                    ASSERT_TRUE(image.at(x, y) == image.at(22, 23));
                }
            }
        }
    }
}

// Wireframe ignores the inspection views.
TEST(gpu_points_lines, wireframe_has_no_views)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { points({ { -9.5, 0.5, -3.0 } }), lines({ { 5.0, -10.0, -3.0 }, { 15.0, 10.0, -3.0 } }) };
    scene.materials = { lit_material({ 0.5, 0.5, 0.5 }) };
    upload(gpu, scene);
    frame::FrameDesc f = ortho_frame();
    f.look.style = frame::Style::Wireframe;
    add_points(f, 0, 0, 9.0f, frame::PointShape::Sphere);
    add_lines(f, 1, 0, 3.0f);
    const Pixels plain = pixels_of(gpu.render(f));
    ASSERT_FALSE(plain.black(22, 23));
    for (const frame::Inspect view : { frame::Inspect::BaseColor, frame::Inspect::Normals, frame::Inspect::UvChecker })
    {
        f.look.inspect = view;
        ASSERT_TRUE(pixels_of(gpu.render(f)).rgba == plain.rgba);
    }
}

// Flat shading, edges and the back-face highlight are triangle features: points and lines draw the
// same bytes with them on.
TEST(gpu_points_lines, points_and_toggles)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { points({ { -9.5, 0.5, -3.0 }, { 0.5, 10.5, -3.0 } }),
                     lines({ { 5.0, -10.0, -3.0 }, { 15.0, 10.0, -3.0 } }) };
    scene.materials = { lit_material({ 0.5, 0.5, 0.5 }) };
    upload(gpu, scene);
    for (const frame::PointShape shape : { frame::PointShape::Circle, frame::PointShape::Sphere })
    {
        const auto frame_with = [&](bool on)
        {
            frame::FrameDesc f = ortho_frame();
            f.lights = { directional({ 0.2, -0.3, -1.0 }, 3.0) };
            f.look.flat_shading = on;
            f.look.edges = on;
            f.look.line_width = 3.0f;
            f.look.back_faces = on ? frame::BackFaces::Highlighted : frame::BackFaces::Culled;
            add_points(f, 0, 0, 9.0f, shape);
            add_lines(f, 1, 0, 3.0f);
            return f;
        };
        const Pixels off = pixels_of(gpu.render(frame_with(false)));
        const Pixels on = pixels_of(gpu.render(frame_with(true)));
        ASSERT_TRUE(off.rgba == on.rgba);
    }
}

// id_at names the point or segment within its primitive, and depth_at gives the depth it wrote: the
// center's for circles and segments, the sphere's front for spheres.
TEST(gpu_points_lines, picking)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { points({ { -19.5, 0.5, -3.0 }, { -9.5, 0.5, -3.0 }, { 0.5, 0.5, -10.0 } }),
                     lines({ { 10.0, 15.5, -4.0 }, { 20.0, 15.5, -4.0 }, { 10.0, -9.5, -4.0 }, { 20.0, -9.5, -4.0 } }
                     ) };
    scene.materials = { unlit(WHITE), unlit(WHITE) };
    upload(gpu, scene);
    frame::FrameDesc f = ortho_frame();
    add_points(f, 0, 0, 9.0f, frame::PointShape::Circle);
    add_lines(f, 1, 1, 3.0f);
    add_points(f, 0, 0, 9.0f, frame::PointShape::Sphere);
    f.draws[2].instance_count = 0;
    static_cast<void>(gpu.render(f));

    const std::optional<render::Hit> point = gpu.id_at(22, 23);
    ASSERT_TRUE(point.has_value());
    ASSERT_EQ(point->draw, 0U);
    ASSERT_EQ(point->instance, 0U);
    ASSERT_EQ(point->primitive, 1U);
    ASSERT_NEAR(static_cast<double>(gpu.depth_at(22, 23)), 3.0, 1e-4);

    const std::optional<render::Hit> segment = gpu.id_at(47, 33);
    ASSERT_TRUE(segment.has_value());
    ASSERT_EQ(segment->draw, 1U);
    ASSERT_EQ(segment->instance, 1U);
    ASSERT_EQ(segment->primitive, 1U);
    ASSERT_EQ(segment->material, 1U);
    ASSERT_NEAR(static_cast<double>(gpu.depth_at(47, 33)), 4.0, 1e-4);

    // In orthographic views a pixel is one world unit, so the sphere's radius is 4.5 and its front
    // at the center pixel is 4.5 in front of the center.
    f.draws[0].instance_count = 0;
    f.draws[2].instance_count = 1;
    static_cast<void>(gpu.render(f));
    const std::optional<render::Hit> sphere = gpu.id_at(32, 23);
    ASSERT_TRUE(sphere.has_value());
    ASSERT_EQ(sphere->draw, 2U);
    ASSERT_EQ(sphere->primitive, 2U);
    ASSERT_NEAR(static_cast<double>(gpu.depth_at(32, 23)), 10.0 - 4.5, 1e-3);
}

// The ground's command follows the point and line commands in their buffer: with the ground on,
// every point of a draw of several and every segment show as they do without it.
TEST(gpu_points_lines, points_and_lines_beside_the_ground)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { points({ { -1.0, 0.5, -3.0 }, { 0.0, 0.5, -3.0 }, { 1.0, 0.5, -3.0 } }),
                     lines({ { -1.0, -0.5, -3.0 }, { 1.0, -0.5, -3.0 }, { -1.0, 1.0, -3.0 }, { 1.0, 1.0, -3.0 } }) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    const auto render = [&](bool ground)
    {
        frame::FrameDesc f = perspective_frame();
        add_points(f, 0, 0, 5.0f, frame::PointShape::Circle);
        add_lines(f, 1, 0, 2.0f);
        f.ground.on = ground;
        f.ground.center = { 0.0f, -2.0f, 0.0f };
        f.ground.half_extent = 50.0f;
        return pixels_of(gpu.render(f));
    };
    const Pixels without = render(false);
    const Pixels with = render(true);
    size_t drawn = 0;
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            if (!without.black(x, y))
            {
                ++drawn;
                ASSERT_TRUE(with.at(x, y) == without.at(x, y));
            }
        }
    }
    ASSERT_TRUE(drawn > 0);
}

// A point between a directional light and a lit plane leaves the plane lit where a square of the
// same size shadows it.
TEST(gpu_points_lines, points_cast_no_shadows)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-5.0, 20.0), points({ { 0.5, 0.5, -2.0 } }), square(-2.0, 4.5, 0.5, 0.5) };
    scene.materials = { lit_material({ 0.8, 0.8, 0.8 }) };
    upload(gpu, scene);
    const auto frame_with = [&](bool point)
    {
        frame::FrameDesc f = ortho_frame();
        f.look.shadows = true;
        // The two frames draw different casters into the same map.
        f.dirty.geometry = true;
        // Travelling +X as far as -Z, so shadows land 3 pixels right of casters 3 units in front.
        f.lights = { directional({ 1.0, 0.0, -1.0 }, 3.0) };
        add_map(f, 0, bounds_of({ -20.0, -20.0, -5.0 }, { 20.0, 20.0, -2.0 }));
        add_draw(f, 0, 0);
        if (point)
        {
            add_points(f, 1, 0, 9.0f, frame::PointShape::Circle);
        }
        else
        {
            add_draw(f, 2, 0);
        }
        return f;
    };
    const Pixels with_point = pixels_of(gpu.render(frame_with(true)));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran(gpu, "shadow maps"));
    }
    const Pixel lit = with_point.at(14, 40);
    ASSERT_TRUE(with_point.at(38, 23) == lit);
    const Pixels with_square = pixels_of(gpu.render(frame_with(false)));
    ASSERT_TRUE(with_square.at(14, 40) == lit);
    ASSERT_TRUE(with_square.at(38, 23)[0] + 20 < lit[0]);
}

// Two triangles share an edge that only one of them draws: its pixels take coverage 0.5, not the
// 0.75 two blended draws would give.
TEST(gpu_points_lines, wireframe_shared_edge)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    // The shared edge runs along x = 0, screen x 32: corner 0 of the first triangle draws it, and
    // corner 2 of the second, whose bit is clear, does not.
    scene.meshes = { triangles(
        { D3{ 0.0, -16.0, -3.0 }, D3{ 0.0, 16.0, -3.0 }, D3{ -20.0, 0.0, -3.0 }, D3{ 20.0, 0.0, -3.0 } },
        { 0, 1, 2, 0, 3, 1 }, { 0b111111, 0b011111 }
    ) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    frame::FrameDesc f = wire_frame(1.0f);
    add_draw(f, 0, 0);
    const Pixels image = pixels_of(gpu.render(f));
    for (uint32_t y = 14; y < 20; ++y)
    {
        expect_wire(image, 31, y, 0.5, "left of the shared edge");
        expect_wire(image, 32, y, 0.5, "right of the shared edge");
    }
}

// Pixel centers 0.25 to 2.25 pixels from a line take line_coverage's value, and at supersample 2
// the average of their samples' values for a line twice as many render pixels wide.
TEST(gpu_points_lines, wireframe_coverage)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, square_scene());
    for (const double width : { 1.0, 3.0 })
    {
        for (uint32_t s = 1; s <= 2; ++s)
        {
            frame::FrameDesc f = wire_frame(static_cast<float>(width), s);
            add_draw(f, 0, 0);
            const Pixels image = pixels_of(gpu.render(f));
            for (size_t k = 0; k < NEAR_EDGE.size(); ++k)
            {
                const double d = EDGE_DISTANCE.at(k);
                const double want =
                    s == 1 ? coverage(d, width)
                           : (coverage(2.0 * std::abs(d - 0.25), 2.0 * width) + coverage(2.0 * (d + 0.25), 2.0 * width)
                             ) / 2.0;
                expect_wire(
                    image, NEAR_EDGE.at(k), ROW, want,
                    "width " + std::to_string(width) + " supersample " + std::to_string(s) + " distance " +
                        std::to_string(d)
                );
            }
        }
    }
}

// Lines have no depth test: a square in front hides none of the outline behind it.
TEST(gpu_points_lines, wireframe_without_depth)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene = square_scene();
    scene.meshes.push_back(square(-2.0, 8.0, -10.0));
    upload(gpu, scene);
    frame::FrameDesc f = wire_frame(1.0f);
    add_draw(f, 0, 0);
    add_draw(f, 1, 0);
    const Pixels image = pixels_of(gpu.render(f));
    expect_wire(image, 21, ROW, 0.75, "edge behind a face");
    ASSERT_TRUE(image.black(24, ROW));
}

// Opaque, fully cut-out masked and blended draws all draw their lines, and no transparent pass runs.
TEST(gpu_points_lines, wireframe_classes)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene = square_scene();
    prep::Material cut = unlit(WHITE, 0.0);
    cut.alpha_class = prep::AlphaClass::Mask;
    prep::Material glass = unlit(WHITE, 0.3);
    glass.alpha_class = prep::AlphaClass::Blend;
    glass.blend_mode = prep::BlendMode::Blend;
    scene.materials = { unlit(WHITE), cut, glass };
    upload(gpu, scene);
    constexpr std::array<frame::DrawClass, 3> classes = { frame::DrawClass::Opaque, frame::DrawClass::Mask,
                                                          frame::DrawClass::Blend };
    for (uint32_t k = 0; k < classes.size(); ++k)
    {
        frame::FrameDesc f = wire_frame(1.0f);
        add_draw(f, 0, k, classes.at(k));
        const Pixels image = pixels_of(gpu.render(f));
        expect_wire(image, 21, ROW, 0.75, "class " + std::to_string(k));
        ASSERT_TRUE(image.black(26, ROW));
        ASSERT_FALSE(ran_transparent(gpu));
    }
}

// A Wireframe frame of triangles runs no shading, shadow, AO or transparent pass; with points it
// shades them as Unlit and still skips the rest.
TEST(gpu_points_lines, wireframe_passes)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr D3 BASE = { 0.8, 0.4, 0.2 };
    prep::PreparedScene scene;
    scene.meshes = { square(-3.0, HALF), points({ { 0.5, 0.5, -2.0 } }) };
    prep::Material glass = unlit(WHITE, 0.3);
    glass.alpha_class = prep::AlphaClass::Blend;
    glass.blend_mode = prep::BlendMode::Blend;
    scene.materials = { lit_material(BASE), glass };
    upload(gpu, scene);
    for (const bool with_points : { false, true })
    {
        frame::FrameDesc f = wire_frame(1.0f);
        f.look.shadows = true;
        f.look.ao = true;
        f.ao_radius = 0.2f;
        f.lights = { directional({ 0.3, -0.2, -1.0 }, 2.0) };
        add_map(f, 0, bounds_of({ -11.0, -11.0, -3.0 }, { 11.0, 11.0, -2.0 }));
        f.ground = { .on = true, .center = { 0.0f, -12.0f, -4.0f }, .half_extent = 30.0f };
        add_draw(f, 0, 0);
        // Off to the right, so its outline does not cross the first's.
        add_draw(f, 0, 1, frame::DrawClass::Blend, 1.0f, frame::PointShape::Circle, { 30.0f, 0.0f, 0.0f });
        if (with_points)
        {
            add_points(f, 1, 0, 5.0f, frame::PointShape::Sphere);
        }
        const Pixels image = pixels_of(gpu.render(f));
        if (gpu_test::names_passes(gpu))
        {
            ASSERT_TRUE(ran(gpu, "wire lines"));
            ASSERT_EQ(ran(gpu, "shade"), with_points);
        }
        ASSERT_FALSE(ran(gpu, "shadow maps"));
        ASSERT_FALSE(ran(gpu, "ao main"));
        ASSERT_FALSE(ran_transparent(gpu));
        expect_wire(image, 21, ROW, 0.75, "outline");
        if (with_points)
        {
            expect_codes(image.at(32, 23), BASE, 1, "Unlit point");
            ASSERT_TRUE(gpu.id_at(32, 23).has_value());
            ASSERT_FALSE(gpu.id_at(26, ROW).has_value());
        }
        else
        {
            ASSERT_TRUE(image.black(32, 23));
            ASSERT_FALSE(gpu.id_at(32, 23).has_value());
        }
    }
}

// A deformed draw's lines follow its deformed positions, which the device keeps between frames, written again only when
// an entry is new or changed, so each step here would draw a stale outline if the skip trusted the wrong frame.
TEST(gpu_points_lines, wireframe_deformed_frames)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    const prep::PreparedScene scene = square_scene();
    upload(gpu, scene);
    // The square's left edge moved right by `dx` pixels, at pixel x 21.25 + dx.
    const auto shifted = [&](float dx, bool changed)
    {
        frame::Deformed d;
        for (const vec3 &p : scene.meshes[0].primitives[0].positions)
        {
            d.positions.emplace_back(p.x + dx, p.y, p.z);
        }
        d.normals.assign(d.positions.size(), vec3{ 0.0f, 0.0f, 1.0f });
        d.changed = changed;
        return d;
    };
    const auto draw = [&](std::vector<frame::Deformed> deformed, std::initializer_list<uint32_t> entries,
                          frame::Style style = frame::Style::Wireframe)
    {
        frame::FrameDesc f = wire_frame(1.0f);
        f.look.style = style;
        f.deformed = std::move(deformed);
        for (const uint32_t entry : entries)
        {
            add_draw(f, 0, 0);
            f.draws.back().deformed = entry;
        }
        return pixels_of(gpu.render(f));
    };

    Pixels image = draw({ shifted(5.0f, true) }, { 0 });
    expect_wire(image, 26, ROW, 0.75, "first positions");
    ASSERT_TRUE(image.black(21, ROW));
    const Pixels moved = draw({ shifted(3.0f, true) }, { 0 });
    expect_wire(moved, 24, ROW, 0.75, "changed positions");
    ASSERT_TRUE(moved.black(26, ROW));
    ASSERT_TRUE(draw({ shifted(3.0f, false) }, { 0 }).rgba == moved.rgba);
    // A frame without lines leaves the positions in place.
    (void)draw({ shifted(3.0f, false) }, { 0 }, frame::Style::Pbr);
    ASSERT_TRUE(draw({ shifted(3.0f, false) }, { 0 }).rgba == moved.rgba);

    image = draw({ shifted(3.0f, false), shifted(5.0f, true) }, { 0, 1 });
    expect_wire(image, 24, ROW, 0.75, "first of two entries");
    expect_wire(image, 26, ROW, 0.75, "second of two entries");
    // Entry 1 alone, unchanged since the frame before placed it.
    image = draw({ shifted(3.0f, false), shifted(5.0f, false) }, { 1 });
    expect_wire(image, 26, ROW, 0.75, "entry moved in the buffer");
    ASSERT_TRUE(image.black(24, ROW));
}

// The Wireframe style draws the edges whose masks have their corner's bit, so a quad shows its
// outline and not the diagonal, and nothing fills the faces. Each instance and each draw counts its
// triangles from 0, so every copy reads its own edge masks:
// none takes the diagonals of the mesh placed after the square, whose masks draw every edge.
TEST(gpu_points_lines, wireframe_instances)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene = square_scene();
    scene.meshes.push_back(triangles(
        { D3{ -HALF, -HALF, -3.0 }, D3{ HALF, -HALF, -3.0 }, D3{ HALF, HALF, -3.0 }, D3{ -HALF, HALF, -3.0 } },
        { 0, 1, 2, 0, 2, 3 }, { 0b111111, 0b111111 }
    ));
    upload(gpu, scene);
    frame::FrameDesc f = wire_frame(1.0f);
    add_draw(f, 0, 0);
    f.instances.push_back(f.instances.back());
    f.instance_nodes.push_back(0);
    f.draws.back().instance_count = 2;
    add_draw(f, 0, 0);
    const Pixels image = pixels_of(gpu.render(f));
    expect_wire(image, 21, ROW, 1.0 - std::pow(0.25, 3.0), "three copies of the outline");
    for (const auto &[x, y] : std::array<std::array<uint32_t, 2>, 3>{ { { 32, 23 }, { 31, 24 }, { 26, 24 } } })
    {
        ASSERT_TRUE(image.black(x, y));
    }
}

// The segment list places a primitive's blocks one after another and splits its draw into chunks
// per instance; both instances of the square still draw its outline once each.
TEST(gpu_points_lines, wireframe_segment_blocks)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { junk_then_square(3000) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    frame::FrameDesc f = wire_frame(1.0f);
    add_draw(f, 0, 0);
    f.instances.push_back(f.instances.back());
    f.instance_nodes.push_back(0);
    f.draws.back().instance_count = 2;
    const Pixels image = pixels_of(gpu.render(f));
    expect_wire(image, 21, ROW, 1.0 - std::pow(0.25, 2.0), "two copies of the outline");
    for (const auto &[x, y] : std::array<std::array<uint32_t, 2>, 3>{ { { 32, 23 }, { 31, 24 }, { 26, 24 } } })
    {
        ASSERT_TRUE(image.black(x, y));
    }
}

// A primitive first drawn in a later frame joins the list after the earlier ones, which move to a
// larger buffer, and the earlier ones keep drawing what they drew.
TEST(gpu_points_lines, wireframe_segments_appended)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    // The small square's left edge falls at pixel x 50.75.
    scene.meshes = { junk_then_square(3000), square(-3.0, 3.25, 22.0) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    frame::FrameDesc small = wire_frame(1.0f);
    add_draw(small, 1, 0);
    const Pixels first = pixels_of(gpu.render(small));
    expect_wire(first, 50, ROW, 0.75, "small square alone");
    ASSERT_TRUE(first.black(21, ROW));

    frame::FrameDesc both = wire_frame(1.0f);
    add_draw(both, 0, 0);
    add_draw(both, 1, 0);
    const Pixels image = pixels_of(gpu.render(both));
    expect_wire(image, 21, ROW, 0.75, "square drawn second");
    expect_wire(image, 50, ROW, 0.75, "small square after the move");
    ASSERT_TRUE(pixels_of(gpu.render(small)).rgba == first.rgba);
}

// A primitive without marked corners adds no segment: alone it leaves an empty frame, and the
// list built after it still draws the square.
TEST(gpu_points_lines, wireframe_unmarked)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene = square_scene();
    scene.meshes.push_back(triangles(
        { D3{ -HALF, -HALF, -3.0 }, D3{ HALF, -HALF, -3.0 }, D3{ HALF, HALF, -3.0 }, D3{ -HALF, HALF, -3.0 } },
        { 0, 1, 2, 0, 2, 3 }, { 0b000111, 0b000111 }
    ));
    upload(gpu, scene);
    frame::FrameDesc unmarked = wire_frame(1.0f);
    add_draw(unmarked, 1, 0);
    const Pixels empty = pixels_of(gpu.render(unmarked));
    ASSERT_TRUE(std::ranges::all_of(empty.rgba, [](uint8_t c) { return c == 0 || c == 255; }));
    ASSERT_TRUE(empty.black(21, ROW));
    frame::FrameDesc f = wire_frame(1.0f);
    add_draw(f, 1, 0);
    add_draw(f, 0, 0);
    expect_wire(pixels_of(gpu.render(f)), 21, ROW, 0.75, "square after an unmarked one");
}

// A new scene starts a new segment list: the same mesh index with other edge masks draws its own.
TEST(gpu_points_lines, wireframe_new_scene)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, square_scene());
    frame::FrameDesc f = wire_frame(1.0f);
    add_draw(f, 0, 0);
    ASSERT_TRUE(pixels_of(gpu.render(f)).black(32, 23));
    prep::PreparedScene scene;
    scene.meshes = { triangles(
        { D3{ -HALF, -HALF, -3.0 }, D3{ HALF, -HALF, -3.0 }, D3{ HALF, HALF, -3.0 }, D3{ -HALF, HALF, -3.0 } },
        { 0, 1, 2, 0, 2, 3 }, { 0b111111, 0b111111 }
    ) };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    // Pixel (32, 23)'s center lies on the diagonal, which both triangles now draw.
    expect_wire(pixels_of(gpu.render(f)), 32, 23, 1.0, "diagonal of the new scene");
}

// Edges from in front of the eye to behind it are clipped at the near plane: the triangle below
// the eye draws nothing in the top half.
TEST(gpu_points_lines, wireframe_near_clip)
{
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = {
        triangles({ D3{ -1.0, -1.0, -2.0 }, D3{ 1.0, -1.0, -2.0 }, D3{ 0.0, -1.0, 2.0 } }, { 0, 1, 2 }, { 0b111111 })
    };
    scene.materials = { unlit(WHITE) };
    upload(gpu, scene);
    frame::FrameDesc f = perspective_frame();
    f.look.style = frame::Style::Wireframe;
    f.look.line_width = 2.0f;
    add_draw(f, 0, 0);
    const Pixels image = pixels_of(gpu.render(f));
    uint32_t drawn = 0;
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            if (y < HEIGHT / 2)
            {
                ASSERT_TRUE(image.black(x, y));
            }
            else if (!image.black(x, y))
            {
                ++drawn;
            }
        }
    }
    ASSERT_TRUE(drawn > 40);
}
