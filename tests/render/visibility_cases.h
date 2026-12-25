#pragma once

// What the visibility tests of both backends share (test_cpu_visibility.cpp and
// test_gpu_visibility.cpp): frames and draws, the reference coverage of a triangle, and a textured
// square whose alpha cuts out a disc.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace visibility_cases
{
    inline constexpr float YFOV = 1.0f;
    inline constexpr float ZNEAR = 0.01f;
    // Linear 0.5 through the sRGB encode: the color of covered pixels, whose materials emit 0.5 and
    // reflect nothing, under the frames' identity tone mapper.
    inline constexpr std::array<uint8_t, 4> STAND_IN = { 188, 188, 188, 255 };
    // A pixel center this close to an edge, in pixels, may go either way.
    inline constexpr double EDGE_MARGIN = 0.01;

    using Pixel = std::array<uint8_t, 4>;
    using Triangle = std::array<vec3, 3>;

    inline prep::PreparedPrimitive primitive_of(std::vector<vec3> positions, std::vector<uint32_t> indices)
    {
        prep::PreparedPrimitive p;
        p.positions = std::move(positions);
        p.indices = std::move(indices);
        return p;
    }

    inline prep::PreparedMesh mesh_of(std::vector<prep::PreparedPrimitive> primitives, scene::dvec3 origin = {})
    {
        prep::PreparedMesh mesh;
        mesh.primitives = std::move(primitives);
        mesh.origin = origin;
        return mesh;
    }

    inline frame::InstanceTransform place(vec3 t, float scale_x = 1.0f)
    {
        frame::InstanceTransform transform;
        transform.rows = { vec4{ scale_x, 0.0f, 0.0f, t.x }, vec4{ 0.0f, 1.0f, 0.0f, t.y },
                           vec4{ 0.0f, 0.0f, 1.0f, t.z } };
        return transform;
    }

    inline frame::FrameDesc frame_with(uint32_t width, uint32_t height, const mat4 &projection, bool orthographic)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.background_colors = { vec3{ 0.2f, 0.4f, 0.8f }, vec3{ 0.0f, 0.0f, 0.0f } };
        frame::View &v = f.view;
        v.projection = projection;
        v.projection_kind = orthographic ? scene::Projection::Orthographic : scene::Projection::Perspective;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.render_width = width;
        v.render_height = height;
        v.output_width = width;
        v.output_height = height;
        return f;
    }

    // The eye at the origin looking down -Z, with a solid blue background.
    inline frame::FrameDesc frame_of(uint32_t width, uint32_t height, bool orthographic = false)
    {
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        return frame_with(
            width, height,
            orthographic ? orthographic_reverse_z(2.0f, aspect, ZNEAR, 100.0f)
                         : perspective_reverse_z(YFOV, aspect, ZNEAR),
            orthographic
        );
    }

    // An orthographic view of PIXEL_FRAME square pixels where world x and y are pixel coordinates
    // centered on the frame (pixel_point), so vertices land exactly where a test puts them.
    inline constexpr uint32_t PIXEL_FRAME = 64;
    inline frame::FrameDesc pixel_frame()
    {
        constexpr float half = PIXEL_FRAME / 2.0f;
        return frame_with(PIXEL_FRAME, PIXEL_FRAME, orthographic_reverse_z(half, 1.0f, ZNEAR, 100.0f), true);
    }

    // Camera space for pixel coordinates (x right, y down) in pixel_frame().
    inline vec3 pixel_point(float x, float y, float distance = 1.0f)
    {
        constexpr float half = PIXEL_FRAME / 2.0f;
        return { x - half, half - y, -distance };
    }

    struct DrawSpec
    {
        uint32_t mesh = 0;
        uint32_t primitive = 0;
        uint32_t material = 0;
        std::vector<frame::InstanceTransform> instances;
        std::vector<uint32_t> nodes;
        bool cull_back = false;
        bool flip_winding = false;
        frame::DrawClass draw_class = frame::DrawClass::Opaque;
    };

    inline void add_draw(frame::FrameDesc &f, const DrawSpec &spec)
    {
        frame::Draw draw;
        draw.mesh = spec.mesh;
        draw.primitive = spec.primitive;
        draw.material = spec.material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = static_cast<uint32_t>(spec.instances.size());
        draw.cull_back = spec.cull_back;
        draw.flip_winding = spec.flip_winding;
        draw.draw_class = spec.draw_class;
        f.draws.push_back(draw);
        f.instances.insert(f.instances.end(), spec.instances.begin(), spec.instances.end());
        f.instance_nodes.insert(f.instance_nodes.end(), spec.nodes.begin(), spec.nodes.end());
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
    };

    inline Pixels pixels_of(const render::Image &image)
    {
        Pixels p{ image.width, image.height, {} };
        p.rgba.reserve(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            const uint8_t *row = image.pixels + (y * image.stride);
            p.rgba.insert(p.rgba.end(), row, row + (size_t{ image.width } * 4));
        }
        return p;
    }

    // Render pixel coordinates of a camera-space point, x right and y down.
    inline std::array<double, 2> to_pixel(const frame::View &view, const vec3 &p)
    {
        const vec4 clip = view.projection * vec4{ p.x, p.y, p.z, 1.0f };
        const double x = static_cast<double>(clip.x) / static_cast<double>(clip.w);
        const double y = static_cast<double>(clip.y) / static_cast<double>(clip.w);
        return { (x + 1.0) * 0.5 * view.render_width, (1.0 - y) * 0.5 * view.render_height };
    }

    // Signed distance in pixels of each pixel center from the triangle's edges: positive inside
    // whichever way it winds on screen.
    inline double inside_by(const frame::View &view, const Triangle &camera, double px, double py)
    {
        std::array<std::array<double, 2>, 3> s{};
        for (size_t i = 0; i < 3; ++i)
        {
            s.at(i) = to_pixel(view, camera.at(i));
        }
        const double area = ((s[1][0] - s[0][0]) * (s[2][1] - s[0][1])) - ((s[2][0] - s[0][0]) * (s[1][1] - s[0][1]));
        const double sign = area < 0.0 ? -1.0 : 1.0;
        double least = 1e30;
        for (size_t i = 0; i < 3; ++i)
        {
            const std::array<double, 2> &a = s.at(i);
            const std::array<double, 2> &b = s.at((i + 1) % 3);
            const double ex = b[0] - a[0];
            const double ey = b[1] - a[1];
            const double cross = (ex * (py - a[1])) - (ey * (px - a[0]));
            least = std::min(least, sign * cross / std::hypot(ex, ey));
        }
        return least;
    }

    // Every pixel clearly inside `camera` shows the stand-in, every pixel clearly outside
    // `background`. Returns how many pixels were inside.
    inline size_t
    expect_coverage(const Pixels &image, const frame::View &view, const Triangle &camera, const Pixel &background)
    {
        size_t inside = 0;
        for (uint32_t y = 0; y < image.height; ++y)
        {
            for (uint32_t x = 0; x < image.width; ++x)
            {
                const double d = inside_by(view, camera, x + 0.5, y + 0.5);
                if (std::abs(d) < EDGE_MARGIN)
                {
                    continue;
                }
                const Pixel expected = d > 0.0 ? STAND_IN : background;
                if (image.at(x, y) != expected)
                {
                    ASSERT_FAIL(
                        "pixel " + std::to_string(x) + "," + std::to_string(y) +
                        (d > 0.0 ? " should be covered" : " should be background")
                    );
                }
                inside += d > 0.0 ? 1 : 0;
            }
        }
        return inside;
    }

    // The background color of frame_of() as the backend draws it with nothing in front.
    inline Pixel background_pixel(render::Backend &backend, uint32_t width, uint32_t height)
    {
        return pixels_of(backend.render(frame_of(width, height))).at(0, 0);
    }

    // A triangle facing the camera (counterclockwise on screen) at distance `d`, with its
    // centroid at the view axis.
    inline Triangle facing(float d, float size = 1.0f)
    {
        return { vec3{ -size, -size, -d }, vec3{ size, -size, -d }, vec3{ 0.0f, size, -d } };
    }

    inline void expect_hit(const std::optional<render::Hit> &hit, const render::Hit &expected)
    {
        ASSERT_TRUE(hit.has_value());
        ASSERT_EQ(hit->draw, expected.draw);
        ASSERT_EQ(hit->instance, expected.instance);
        ASSERT_EQ(hit->primitive, expected.primitive);
        ASSERT_EQ(hit->node, expected.node);
        ASSERT_EQ(hit->material, expected.material);
    }

    inline constexpr double DISC_RADIUS = 0.35; // in texture coordinates, around (0.5, 0.5)

    // How far texture coordinates (u, v) lie inside the disc's edge, in texture coordinates.
    inline double disc_inside_by(double u, double v)
    {
        return DISC_RADIUS - std::hypot(u - 0.5, v - 0.5);
    }

    // The fraction of a `size` square image's texels whose centers lie inside the disc: the area
    // its alpha encodes.
    inline double disc_fraction(uint32_t size)
    {
        size_t inside = 0;
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                inside += disc_inside_by((x + 0.5) / size, (y + 0.5) / size) >= 0.0 ? 1U : 0U;
            }
        }
        return static_cast<double>(inside) / (static_cast<double>(size) * size);
    }

    // A `size` square white RGBA8 image whose alpha is 255 at texels with centers inside the disc
    // and 0 elsewhere, with the mips prep makes for a mask of cutoff 0.5.
    inline prep::PreparedImage disc_image(uint32_t size, platform::ThreadPool &pool)
    {
        std::vector<uint8_t> top(size_t{ size } * size * 4, 255);
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                const double u = (x + 0.5) / size;
                const double v = (y + 0.5) / size;
                top[(((size_t{ y } * size) + x) * 4) + 3] = disc_inside_by(u, v) >= 0.0 ? 255 : 0;
            }
        }
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA8;
        image.srgb = true;
        image.linear = true;
        prep::lay_out_levels(image, size, size, std::move(top));
        prep::generate_mips(image, { .srgb = true, .coverage_cutoff = 0.5f }, &pool);
        return image;
    }

    // The square [-1, 1] squared at z = 0 facing +Z, texture coordinates (0, 0) to (1, 1) with v
    // up, and vertex colors whose alphas are `alpha` at the corners left to right when given.
    inline prep::PreparedPrimitive textured_square(std::optional<std::array<float, 2>> alpha = std::nullopt)
    {
        prep::PreparedPrimitive p;
        p.positions = { { -1.0f, -1.0f, 0.0f }, { 1.0f, -1.0f, 0.0f }, { 1.0f, 1.0f, 0.0f }, { -1.0f, 1.0f, 0.0f } };
        p.uvs.push_back({ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
        if (alpha)
        {
            for (const vec3 &q : p.positions)
            {
                const float a = q.x < 0.0f ? (*alpha)[0] : (*alpha)[1];
                p.colors.push_back({ 65535, 65535, 65535, static_cast<uint16_t>(std::lround(a * 65535.0f)) });
            }
        }
        p.indices = { 0, 1, 2, 0, 2, 3 };
        return p;
    }

    // The square scaled to `half` pixels around pixel (cx, cy) of pixel_frame(), at distance
    // `distance`.
    inline frame::InstanceTransform square_at(float cx, float cy, float half, float distance = 1.0f)
    {
        const vec3 c = pixel_point(cx, cy);
        frame::InstanceTransform t;
        t.rows = { vec4{ half, 0.0f, 0.0f, c.x }, vec4{ 0.0f, half, 0.0f, c.y }, vec4{ 0.0f, 0.0f, 1.0f, -distance } };
        return t;
    }

    inline DrawSpec masked_draw(const frame::InstanceTransform &instance, uint32_t node, uint32_t material = 0)
    {
        return {
            .material = material, .instances = { instance }, .nodes = { node }, .draw_class = frame::DrawClass::Mask
        };
    }
} // namespace visibility_cases
