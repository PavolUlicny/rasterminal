#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/background.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/front.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/cpu/front/front_end.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "src/render/cpu/scene/shade_inputs.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/guarded_array.h"
#include "tests/render/cpu/reference_front_end.h"
#include "tests/render/gpu_test.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <span>
#include <string>
#include <utility>
#include <vector>

// The fixtures follow tests/render/test_gpu_visibility.cpp, so both backends answer the same
// cases.
namespace
{
    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;
    // Linear 0.5 through the sRGB encode: the color of covered pixels, whose materials (upload)
    // emit 0.5 and reflect nothing, under the frames' identity tone mapper. The GPU's stand-in
    // for covered pixels has the same color.
    constexpr std::array<uint8_t, 4> STAND_IN = { 188, 188, 188, 255 };
    // A pixel center this close to an edge, in pixels, may go either way.
    constexpr double EDGE_MARGIN = 0.01;

    using Pixel = std::array<uint8_t, 4>;
    using Triangle = std::array<vec3, 3>;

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

    prep::PreparedPrimitive primitive_of(std::vector<vec3> positions, std::vector<uint32_t> indices)
    {
        prep::PreparedPrimitive p;
        p.positions = std::move(positions);
        p.indices = std::move(indices);
        return p;
    }

    prep::PreparedMesh mesh_of(std::vector<prep::PreparedPrimitive> primitives, scene::dvec3 origin = {})
    {
        prep::PreparedMesh mesh;
        mesh.primitives = std::move(primitives);
        mesh.origin = origin;
        return mesh;
    }

    // A scene of one mesh holding one primitive per triangle. The CPU backend renders from the
    // uploaded scene in place, so it must outlive the frames.
    prep::PreparedScene scene_of(const std::vector<Triangle> &triangles)
    {
        std::vector<prep::PreparedPrimitive> primitives;
        primitives.reserve(triangles.size());
        for (const Triangle &t : triangles)
        {
            primitives.push_back(primitive_of({ t.begin(), t.end() }, { 0, 1, 2 }));
        }
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of(std::move(primitives)));
        return scene;
    }

    // Gives a scene without materials enough of them for the draws' material numbers, each a black
    // dielectric emitting linear 0.5: without lights or an environment, every covered pixel's
    // radiance is its emission.
    void upload(render::Backend &backend, prep::PreparedScene &scene)
    {
        if (scene.materials.empty())
        {
            prep::Material glow;
            glow.base_color = { 0.0f, 0.0f, 0.0f, 1.0f };
            glow.emissive = { 0.5f, 0.5f, 0.5f };
            scene.materials.assign(8, glow);
        }
        platform::Progress progress;
        backend.upload(scene, progress);
        const platform::Progress::Snapshot s = progress.snapshot();
        ASSERT_EQ(s.done, s.total);
    }

    frame::InstanceTransform place(vec3 t, float scale_x = 1.0f)
    {
        frame::InstanceTransform transform;
        transform.rows = { vec4{ scale_x, 0.0f, 0.0f, t.x }, vec4{ 0.0f, 1.0f, 0.0f, t.y },
                           vec4{ 0.0f, 0.0f, 1.0f, t.z } };
        return transform;
    }

    frame::FrameDesc frame_with(uint32_t width, uint32_t height, const mat4 &projection, bool orthographic)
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
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, bool orthographic = false)
    {
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        return frame_with(
            width, height,
            orthographic ? orthographic_reverse_z(2.0f, aspect, ZNEAR, 100.0f)
                         : perspective_reverse_z(YFOV, aspect, ZNEAR),
            orthographic
        );
    }

    // An orthographic view of `size` square pixels where world x and y are pixel coordinates
    // centered on the frame (pixel_point), so vertices land exactly where a test puts them.
    constexpr uint32_t PIXEL_FRAME = 64;
    frame::FrameDesc pixel_frame()
    {
        constexpr float half = PIXEL_FRAME / 2.0f;
        return frame_with(PIXEL_FRAME, PIXEL_FRAME, orthographic_reverse_z(half, 1.0f, ZNEAR, 100.0f), true);
    }

    // Camera space for pixel coordinates (x right, y down) in pixel_frame().
    vec3 pixel_point(float x, float y, float distance = 1.0f)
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

    void add_draw(frame::FrameDesc &f, const DrawSpec &spec)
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

    Pixels pixels_of(const render::Image &image)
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

    // Everything a frame leaves behind: the image, then per pixel the id and the depth's bits.
    struct Targets
    {
        Pixels image;
        std::vector<uint32_t> ids; // instance, primitive; NO_GEOMETRY twice where nothing was hit
        std::vector<float> depth;

        bool operator==(const Targets &o) const
        {
            if (image.rgba != o.image.rgba || ids != o.ids || depth.size() != o.depth.size())
            {
                return false;
            }
            for (size_t i = 0; i < depth.size(); ++i)
            {
                if (std::bit_cast<uint32_t>(depth[i]) != std::bit_cast<uint32_t>(o.depth[i]))
                {
                    return false;
                }
            }
            return true;
        }
    };

    Targets targets_of(render::Backend &backend, const frame::FrameDesc &f)
    {
        Targets t;
        t.image = pixels_of(backend.render(f));
        const size_t pixels = size_t{ t.image.width } * t.image.height;
        t.ids.resize(2 * pixels);
        t.depth.resize(pixels);
        // Tile by tile: the CPU backend draws a tile again for each query outside the last one, and
        // row order would draw every tile once per row.
        constexpr uint32_t tile = render::cpu::TILE_SIZE;
        for (uint32_t ty = 0; ty < t.image.height; ty += tile)
        {
            for (uint32_t tx = 0; tx < t.image.width; tx += tile)
            {
                for (uint32_t y = ty; y < std::min(ty + tile, t.image.height); ++y)
                {
                    for (uint32_t x = tx; x < std::min(tx + tile, t.image.width); ++x)
                    {
                        const size_t i = (size_t{ y } * t.image.width) + x;
                        const std::optional<render::Hit> hit = backend.id_at(x, y);
                        t.ids[2 * i] = hit ? hit->instance : 0xFFFFFFFFU;
                        t.ids[(2 * i) + 1] = hit ? hit->primitive : 0xFFFFFFFFU;
                        t.depth[i] = backend.depth_at(x, y);
                    }
                }
            }
        }
        return t;
    }

    // Render pixel coordinates of a camera-space point, x right and y down.
    std::array<double, 2> to_pixel(const frame::View &view, const vec3 &p)
    {
        const vec4 clip = view.projection * vec4{ p.x, p.y, p.z, 1.0f };
        const double x = static_cast<double>(clip.x) / static_cast<double>(clip.w);
        const double y = static_cast<double>(clip.y) / static_cast<double>(clip.w);
        return { (x + 1.0) * 0.5 * view.render_width, (1.0 - y) * 0.5 * view.render_height };
    }

    // Signed distance in pixels of each pixel center from the triangle's edges: positive inside
    // whichever way it winds on screen.
    double inside_by(const frame::View &view, const Triangle &camera, double px, double py)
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
    size_t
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
    Pixel background_pixel(render::Backend &backend, uint32_t width, uint32_t height)
    {
        return pixels_of(backend.render(frame_of(width, height))).at(0, 0);
    }

    // A triangle facing the camera (counterclockwise on screen) at distance `d`, with its
    // centroid at the view axis.
    Triangle facing(float d, float size = 1.0f)
    {
        return { vec3{ -size, -size, -d }, vec3{ size, -size, -d }, vec3{ 0.0f, size, -d } };
    }

    void expect_hit(const std::optional<render::Hit> &hit, const render::Hit &expected)
    {
        ASSERT_TRUE(hit.has_value());
        ASSERT_EQ(hit->draw, expected.draw);
        ASSERT_EQ(hit->instance, expected.instance);
        ASSERT_EQ(hit->primitive, expected.primitive);
        ASSERT_EQ(hit->node, expected.node);
        ASSERT_EQ(hit->material, expected.material);
    }

    // How many of the separately drawn primitives of mesh 0 cover each pixel of pixel_frame().
    std::vector<uint32_t> coverage_counts(render::Backend &backend, uint32_t primitives)
    {
        std::vector<uint32_t> counts(size_t{ PIXEL_FRAME } * PIXEL_FRAME, 0);
        for (uint32_t p = 0; p < primitives; ++p)
        {
            frame::FrameDesc f = pixel_frame();
            add_draw(f, { .primitive = p, .instances = { place({}) }, .nodes = { 0 } });
            (void)backend.render(f);
            for (uint32_t y = 0; y < PIXEL_FRAME; ++y)
            {
                for (uint32_t x = 0; x < PIXEL_FRAME; ++x)
                {
                    counts[(size_t{ y } * PIXEL_FRAME) + x] += backend.id_at(x, y).has_value() ? 1U : 0U;
                }
            }
        }
        return counts;
    }

    // Pixels [first, end) on both axes once each, and no others: the square whose top and left
    // edges pass through the centers of pixel `first` and whose bottom and right edges pass
    // through those of pixel `end`, as the top-left rule covers it.
    void expect_square(const std::vector<uint32_t> &counts, uint32_t first, uint32_t end)
    {
        for (uint32_t y = 0; y < PIXEL_FRAME; ++y)
        {
            for (uint32_t x = 0; x < PIXEL_FRAME; ++x)
            {
                const bool inside = x >= first && x < end && y >= first && y < end;
                if (counts[(size_t{ y } * PIXEL_FRAME) + x] != (inside ? 1U : 0U))
                {
                    ASSERT_FAIL(
                        "pixel " + std::to_string(x) + "," + std::to_string(y) + " covered " +
                        std::to_string(counts[(size_t{ y } * PIXEL_FRAME) + x]) + " times"
                    );
                }
            }
        }
    }

    // A jittered height field of `cells` squared quads, two triangles each, in the plane z = 0
    // spanning [-1, 1]: dense and with many triangles covering no pixel center.
    prep::PreparedPrimitive terrain(uint32_t cells)
    {
        prep::PreparedPrimitive p;
        uint32_t state = 12345;
        const auto next = [&state]
        {
            state = (state * 1664525U) + 1013904223U;
            return static_cast<float>(state >> 8U) / static_cast<float>(1U << 24U);
        };
        for (uint32_t j = 0; j <= cells; ++j)
        {
            for (uint32_t i = 0; i <= cells; ++i)
            {
                const float u = (2.0f * static_cast<float>(i) / static_cast<float>(cells)) - 1.0f;
                const float v = (2.0f * static_cast<float>(j) / static_cast<float>(cells)) - 1.0f;
                p.positions.emplace_back(u, v, 0.2f * (next() - 0.5f));
            }
        }
        const uint32_t row = cells + 1;
        for (uint32_t j = 0; j < cells; ++j)
        {
            for (uint32_t i = 0; i < cells; ++i)
            {
                const uint32_t a = (j * row) + i;
                p.indices.insert(p.indices.end(), { a, a + 1, a + row + 1, a, a + row + 1, a + row });
            }
        }
        return p;
    }

    // Two copies of the terrain at the same place, which tie in depth everywhere, and a third
    // tilted through them, seen at an angle so it spans the frame.
    frame::FrameDesc terrain_frame(uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = frame_of(width, height);
        frame::InstanceTransform tilted;
        tilted.rows = { vec4{ 1.0f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 0.6f, 0.8f, 0.0f },
                        vec4{ 0.0f, -0.8f, 0.6f, -1.6f } };
        frame::InstanceTransform steeper = tilted;
        steeper.rows[1] = vec4{ 0.0f, 0.8f, 0.6f, 0.1f };
        steeper.rows[2] = vec4{ 0.0f, -0.6f, 0.8f, -1.7f };
        add_draw(f, { .instances = { tilted }, .nodes = { 0 } });
        add_draw(f, { .material = 1, .instances = { tilted }, .nodes = { 1 } });
        add_draw(f, { .material = 2, .instances = { steeper }, .nodes = { 2 } });
        return f;
    }

    // About 100k triangles, so the front end splits them into many chunks.
    constexpr uint32_t TERRAIN_CELLS = 224;
} // namespace

TEST(cpu_visibility, one_triangle)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    const Triangle tri = facing(3.0f);
    prep::PreparedScene scene = scene_of({ tri });
    upload(*cpu, scene);
    const Pixel background = background_pixel(*cpu, width, height);

    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, { .mesh = 0, .primitive = 0, .material = 3, .instances = { place({}) }, .nodes = { 7 } });
    const Pixels image = pixels_of(cpu->render(f));
    ASSERT_TRUE(expect_coverage(image, f.view, tri, background) > 100);

    expect_hit(
        cpu->id_at(width / 2, height / 2), { .draw = 0, .instance = 0, .primitive = 0, .node = 7, .material = 3 }
    );
    ASSERT_FALSE(cpu->id_at(0, 0).has_value());
    ASSERT_FALSE(cpu->id_at(width - 1, height - 1).has_value());
    ASSERT_FALSE(cpu->id_at(width, 0).has_value());
    ASSERT_FALSE(cpu->id_at(0, height).has_value());
    ASSERT_TRUE(std::isinf(cpu->depth_at(0, 0)));
    ASSERT_TRUE(std::isinf(cpu->depth_at(width, 0)));

    // An upload leaves nothing of the frame before it to query.
    upload(*cpu, scene);
    ASSERT_FALSE(cpu->id_at(width / 2, height / 2).has_value());
    ASSERT_TRUE(std::isinf(cpu->depth_at(width / 2, height / 2)));
}

TEST(cpu_visibility, depth)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 40;
    constexpr uint32_t height = 30;
    constexpr float distance = 5.0f;
    // A quad well past the view at z = -distance.
    constexpr float half = 50.0f;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ primitive_of(
        { vec3{ -half, -half, -distance }, vec3{ half, -half, -distance }, vec3{ half, half, -distance },
          vec3{ -half, half, -distance } },
        { 0, 1, 2, 0, 2, 3 }
    ) }));
    upload(*cpu, scene);
    const std::array<std::array<uint32_t, 2>, 5> probes = {
        { { 0, 0 }, { width - 1, 0 }, { width / 2, height / 2 }, { 3, height - 1 }, { width - 1, height - 1 } }
    };
    for (const bool orthographic : { false, true })
    {
        frame::FrameDesc f = frame_of(width, height, orthographic);
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
        (void)cpu->render(f);
        const frame::View &v = f.view;
        for (const std::array<uint32_t, 2> &p : probes)
        {
            // The ray through the pixel center reaches the plane at the same depth everywhere;
            // a perspective ray is longer by its slant.
            const double ndc_x = ((p[0] + 0.5) / width * 2.0) - 1.0;
            const double ndc_y = 1.0 - ((p[1] + 0.5) / height * 2.0);
            const double slope_x = ndc_x / static_cast<double>(v.projection.m[0][0]);
            const double slope_y = ndc_y / static_cast<double>(v.projection.m[1][1]);
            const auto d = static_cast<double>(distance);
            const double expected = orthographic ? d : d * std::sqrt(1.0 + (slope_x * slope_x) + (slope_y * slope_y));
            ASSERT_NEAR(cpu->depth_at(p[0], p[1]), expected, expected * 1e-4);
        }
    }
}

TEST(cpu_visibility, nearest_wins)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 32;
    // The far triangle comes first in the index list and the near one second, then the reverse
    // in a second primitive, so submission order cannot decide.
    const Triangle near = facing(2.0f);
    const Triangle far = facing(4.0f, 3.0f);
    std::vector<vec3> positions(far.begin(), far.end());
    positions.insert(positions.end(), near.begin(), near.end());
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ primitive_of(positions, { 0, 1, 2, 3, 4, 5 }),
                                     primitive_of(positions, { 3, 4, 5, 0, 1, 2 }) }));
    upload(*cpu, scene);
    for (uint32_t p = 0; p < 2; ++p)
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, { .primitive = p, .instances = { place({}) }, .nodes = { 0 } });
        (void)cpu->render(f);
        const std::optional<render::Hit> hit = cpu->id_at(width / 2, height / 2);
        ASSERT_TRUE(hit.has_value());
        ASSERT_EQ(hit->primitive, p == 0 ? 1u : 0u);
        ASSERT_NEAR(cpu->depth_at(width / 2, height / 2), 2.0, 2.0 * 1e-2);
    }
}

TEST(cpu_visibility, culling)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 32;
    const Triangle front = facing(3.0f);
    const Triangle back = { front[0], front[2], front[1] };
    prep::PreparedScene scene = scene_of({ back });
    upload(*cpu, scene);
    const Pixel background = background_pixel(*cpu, width, height);
    for (const bool cull : { true, false })
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 }, .cull_back = cull });
        const Pixels image = pixels_of(cpu->render(f));
        ASSERT_EQ(cpu->id_at(width / 2, height / 2).has_value(), !cull);
        ASSERT_TRUE(image.at(width / 2, height / 2) == (cull ? background : STAND_IN));
    }
}

TEST(cpu_visibility, mirrored_instance)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 32;
    // Primitive 0 faces the camera in its own space and primitive 1 faces away. Mirrored in x,
    // both turn around on screen, and flip_winding turns them back.
    const Triangle front = facing(3.0f);
    const Triangle back = { front[0], front[2], front[1] };
    prep::PreparedScene scene = scene_of({ front, back });
    upload(*cpu, scene);
    for (uint32_t p = 0; p < 2; ++p)
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(
            f, { .primitive = p,
                 .instances = { place({}, -1.0f) },
                 .nodes = { 0 },
                 .cull_back = true,
                 .flip_winding = true }
        );
        (void)cpu->render(f);
        ASSERT_EQ(cpu->id_at(width / 2, height / 2).has_value(), p == 0);
    }
}

TEST(cpu_visibility, instancing)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 32;
    const Triangle tri = facing(4.0f, 0.6f);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ primitive_of({ tri.begin(), tri.end() }, { 0, 1, 2 }) }));
    scene.meshes.push_back(mesh_of({ primitive_of({ tri.begin(), tri.end() }, { 0, 1, 2 }) }));
    upload(*cpu, scene);

    frame::FrameDesc f = frame_of(width, height);
    // Draw 0 holds instance 0, off screen above; draw 1 instances 1 to 3, left to right.
    add_draw(f, { .mesh = 1, .material = 5, .instances = { place({ 0.0f, 100.0f, 0.0f }) }, .nodes = { 11 } });
    add_draw(
        f, { .mesh = 0,
             .material = 2,
             .instances = { place({ -2.5f, 0.0f, 0.0f }), place({}), place({ 2.5f, 0.0f, 0.0f }) },
             .nodes = { 20, 21, 22 } }
    );
    (void)cpu->render(f);
    for (uint32_t i = 0; i < 3; ++i)
    {
        const vec3 centroid = { (static_cast<float>(i) - 1.0f) * 2.5f, -0.6f / 3.0f, -4.0f };
        const std::array<double, 2> p = to_pixel(f.view, centroid);
        expect_hit(
            cpu->id_at(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1])),
            { .draw = 1, .instance = i + 1, .primitive = 0, .node = 20 + i, .material = 2 }
        );
    }
    ASSERT_FALSE(cpu->id_at(2, 2).has_value());
}

TEST(cpu_visibility, many_primitives)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 48;
    // Positions are relative to their mesh's origin, and the instance transform already
    // includes it: placing the origin again would move the triangles off screen.
    const scene::dvec3 far_origin = { 1000.0, -500.0, 250.0 };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(
        { primitive_of(
            { vec3{ -0.5f, -0.5f, 0.0f }, vec3{ 0.5f, -0.5f, 0.0f }, vec3{ 0.0f, 0.5f, 0.0f } }, { 0, 1, 2 }
        ) },
        far_origin
    ));
    // Mesh 1: a triangle, then a quad of two triangles side by side.
    scene.meshes.push_back(mesh_of(
        { primitive_of(
              { vec3{ -0.5f, -0.5f, 0.0f }, vec3{ 0.5f, -0.5f, 0.0f }, vec3{ 0.0f, 0.5f, 0.0f } }, { 0, 1, 2 }
          ),
          primitive_of(
              { vec3{ -1.0f, -0.5f, 0.0f }, vec3{ 0.0f, -0.5f, 0.0f }, vec3{ 1.0f, -0.5f, 0.0f },
                vec3{ -1.0f, 0.5f, 0.0f }, vec3{ 0.0f, 0.5f, 0.0f }, vec3{ 1.0f, 0.5f, 0.0f } },
              { 0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4 }
          ) },
        scene::dvec3{ -7.0, 3.0, 1.0 }
    ));
    upload(*cpu, scene);

    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, { .mesh = 0, .instances = { place({ -2.0f, 0.0f, -5.0f }) }, .nodes = { 1 } });
    add_draw(f, { .mesh = 1, .primitive = 0, .instances = { place({ 0.0f, 1.0f, -5.0f }) }, .nodes = { 2 } });
    add_draw(f, { .mesh = 1, .primitive = 1, .instances = { place({ 1.5f, -1.0f, -5.0f }) }, .nodes = { 3 } });
    (void)cpu->render(f);

    const auto hit_at = [&](float x, float y)
    {
        const std::array<double, 2> p = to_pixel(f.view, vec3{ x, y, -5.0f });
        return cpu->id_at(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]));
    };
    expect_hit(hit_at(-2.0f, -0.2f), { .draw = 0, .instance = 0, .primitive = 0, .node = 1, .material = 0 });
    expect_hit(hit_at(0.0f, 0.8f), { .draw = 1, .instance = 1, .primitive = 0, .node = 2, .material = 0 });
    // The centroids of the quad's triangles: 0 and 1 on its left half, 2 and 3 on its right.
    const std::array<std::array<float, 2>, 4> quad = {
        { { 1.1667f, -1.1667f }, { 0.8333f, -0.8333f }, { 2.1667f, -1.1667f }, { 1.8333f, -0.8333f } }
    };
    for (uint32_t t = 0; t < 4; ++t)
    {
        expect_hit(
            hit_at(quad.at(t)[0], quad.at(t)[1]), { .draw = 2, .instance = 2, .primitive = t, .node = 3, .material = 0 }
        );
    }
}

TEST(cpu_visibility, empty_frame)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 24;
    constexpr uint32_t height = 16;
    prep::PreparedScene scene = scene_of({ facing(2.0f, 4.0f) });
    // Empty before any scene, and after a frame that covered pixels.
    for (const bool covered_before : { false, true })
    {
        if (covered_before)
        {
            upload(*cpu, scene);
            frame::FrameDesc f = frame_of(width, height);
            add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
            (void)cpu->render(f);
            ASSERT_TRUE(cpu->id_at(width / 2, height / 2).has_value());
        }
        const Pixels image = pixels_of(cpu->render(frame_of(width, height)));
        const Pixel first = image.at(0, 0);
        ASSERT_TRUE(first != STAND_IN);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                ASSERT_TRUE(image.at(x, y) == first);
            }
        }
        ASSERT_FALSE(cpu->id_at(width / 2, height / 2).has_value());
        ASSERT_TRUE(std::isinf(cpu->depth_at(width / 2, height / 2)));
    }
}

TEST(cpu_visibility, resize)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const Triangle tri = facing(3.0f);
    prep::PreparedScene scene = scene_of({ tri });
    upload(*cpu, scene);
    // Odd sizes, so a frame smaller than the targets is no simple fraction of them.
    for (const std::array<uint32_t, 2> size : { std::array<uint32_t, 2>{ 37, 23 }, std::array<uint32_t, 2>{ 211, 163 },
                                                std::array<uint32_t, 2>{ 37, 23 }, std::array<uint32_t, 2>{ 59, 101 } })
    {
        const Pixel background = background_pixel(*cpu, size[0], size[1]);
        frame::FrameDesc f = frame_of(size[0], size[1]);
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
        const Pixels image = pixels_of(cpu->render(f));
        ASSERT_EQ(image.width, size[0]);
        ASSERT_EQ(image.height, size[1]);
        ASSERT_TRUE(expect_coverage(image, f.view, tri, background) > 10);
        ASSERT_TRUE(cpu->id_at(size[0] / 2, size[1] / 2).has_value());
        ASSERT_FALSE(cpu->id_at(0, 0).has_value());
        // The sizes are odd, so the center pixel's ray points straight ahead.
        ASSERT_NEAR(cpu->depth_at(size[0] / 2, size[1] / 2), 3.0, 3e-4);
    }
}

TEST(cpu_visibility, image_does_not_depend_on_earlier_sizes)
{
    prep::PreparedScene scene = scene_of({ facing(3.0f, 1.3f) });
    frame::FrameDesc small = frame_of(37, 23);
    add_draw(small, { .instances = { place({}) }, .nodes = { 0 } });
    frame::FrameDesc large = frame_of(211, 163);
    add_draw(large, { .instances = { place({}) }, .nodes = { 0 } });

    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> fresh = cpu_backend(pool);
    upload(*fresh, scene);
    const Targets first = targets_of(*fresh, small);

    const std::unique_ptr<render::Backend> grown = cpu_backend(pool);
    upload(*grown, scene);
    static_cast<void>(grown->render(large));
    ASSERT_TRUE(targets_of(*grown, small) == first);
}

// A square split along its diagonal, every edge through a row or column of pixel centers: the
// top-left rule gives each center to exactly one triangle, and only centers on the top and left
// edges of the square to either.
TEST(cpu_visibility, top_left_shared_edge)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    // From the center of pixel 8 to that of pixel 40, across the tile border at 32 and several
    // 8x8 block borders.
    const vec3 a = pixel_point(8.5f, 8.5f);
    const vec3 b = pixel_point(40.5f, 8.5f);
    const vec3 c = pixel_point(40.5f, 40.5f);
    const vec3 d = pixel_point(8.5f, 40.5f);
    prep::PreparedScene scene = scene_of({ { a, c, b }, { a, d, c } });
    upload(*cpu, scene);
    expect_square(coverage_counts(*cpu, 2), 8, 40);
}

// Eight triangles meeting at a pixel center, with spokes along a row, a column and both
// diagonals of centers.
TEST(cpu_visibility, top_left_shared_vertex)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const vec3 center = pixel_point(24.5f, 24.5f);
    const std::array<vec3, 8> ring = { pixel_point(16.5f, 16.5f), pixel_point(24.5f, 16.5f), pixel_point(32.5f, 16.5f),
                                       pixel_point(32.5f, 24.5f), pixel_point(32.5f, 32.5f), pixel_point(24.5f, 32.5f),
                                       pixel_point(16.5f, 32.5f), pixel_point(16.5f, 24.5f) };
    std::vector<Triangle> fan;
    fan.reserve(ring.size());
    for (size_t i = 0; i < ring.size(); ++i)
    {
        fan.push_back({ center, ring.at(i), ring.at((i + 1) % ring.size()) });
    }
    prep::PreparedScene scene = scene_of(fan);
    upload(*cpu, scene);
    expect_square(coverage_counts(*cpu, static_cast<uint32_t>(fan.size())), 16, 32);
}

TEST(cpu_visibility, tile_and_block_borders)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    // Across most of a frame of ten by seven tiles, the last ones partial.
    const Triangle large = facing(3.0f, 1.6f);
    // Inside the block of pixels 8 to 15 on both axes, and across the tile corner at (32, 32).
    const Triangle in_block = { pixel_point(9.2f, 9.7f), pixel_point(14.8f, 10.1f), pixel_point(11.3f, 14.6f) };
    const Triangle on_corner = { pixel_point(29.3f, 30.1f), pixel_point(35.7f, 30.4f), pixel_point(31.2f, 35.9f) };
    prep::PreparedScene scene = scene_of({ large, in_block, on_corner });
    upload(*cpu, scene);

    constexpr uint32_t width = 301;
    constexpr uint32_t height = 197;
    const Pixel background = background_pixel(*cpu, width, height);
    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
    ASSERT_TRUE(expect_coverage(pixels_of(cpu->render(f)), f.view, large, background) > 10000);

    const Pixel pixel_background = pixels_of(cpu->render(pixel_frame())).at(0, 0);
    for (const uint32_t p : { 1U, 2U })
    {
        frame::FrameDesc small = pixel_frame();
        add_draw(small, { .primitive = p, .instances = { place({}) }, .nodes = { 0 } });
        const Pixels image = pixels_of(cpu->render(small));
        ASSERT_TRUE(expect_coverage(image, small.view, p == 1 ? in_block : on_corner, pixel_background) > 8);
    }
}

TEST(cpu_visibility, near_clipping)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    constexpr float floor_y = -1.0f;
    constexpr float reach = 50.0f;
    // A floor from behind the eye to `reach` ahead, a triangle with a vertex between the eye and
    // the near plane, and one wholly behind the eye.
    const std::array<vec3, 4> floor = { vec3{ -20.0f, floor_y, 5.0f }, vec3{ 20.0f, floor_y, 5.0f },
                                        vec3{ 20.0f, floor_y, -reach }, vec3{ -20.0f, floor_y, -reach } };
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(
        { primitive_of({ floor.begin(), floor.end() }, { 0, 1, 2, 0, 2, 3 }),
          primitive_of(
              { vec3{ 0.0f, 0.5f, -0.001f }, vec3{ 1.0f, 1.0f, -3.0f }, vec3{ -1.0f, 1.0f, -3.0f } }, { 0, 1, 2 }
          ),
          primitive_of(
              { vec3{ -1.0f, -1.0f, 3.0f }, vec3{ 1.0f, -1.0f, 3.0f }, vec3{ 0.0f, 1.0f, 3.0f } }, { 0, 1, 2 }
          ) }
    ));
    upload(*cpu, scene);

    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, { .primitive = 0, .instances = { place({}) }, .nodes = { 0 } });
    (void)cpu->render(f);
    const frame::View &v = f.view;
    size_t hits = 0;
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const double ndc_x = ((x + 0.5) / width * 2.0) - 1.0;
            const double ndc_y = 1.0 - ((y + 0.5) / height * 2.0);
            const double dx = ndc_x / static_cast<double>(v.projection.m[0][0]);
            const double dy = ndc_y / static_cast<double>(v.projection.m[1][1]);
            // Where the ray along (dx, dy, -1) meets the floor, if ahead and within the quad.
            const double t = dy < 0.0 ? static_cast<double>(floor_y) / dy : -1.0;
            const bool expected = t > 0.0 && t < static_cast<double>(reach) * 0.99 && std::abs(dx * t) < 19.0;
            const bool clearly_missed = t < 0.0 || t > static_cast<double>(reach) * 1.01;
            if (expected)
            {
                ASSERT_TRUE(cpu->id_at(x, y).has_value());
                const double along = t * std::sqrt((dx * dx) + (dy * dy) + 1.0);
                ASSERT_NEAR(cpu->depth_at(x, y), along, along * 1e-3);
                ++hits;
            }
            else if (clearly_missed)
            {
                ASSERT_FALSE(cpu->id_at(x, y).has_value());
            }
        }
    }
    ASSERT_TRUE(hits > 500);

    frame::FrameDesc close = frame_of(width, height);
    add_draw(close, { .primitive = 1, .instances = { place({}) }, .nodes = { 0 } });
    (void)cpu->render(close);
    ASSERT_TRUE(cpu->id_at(width / 2, 2).has_value());
    ASSERT_FALSE(cpu->id_at(width / 2, height - 2).has_value());

    frame::FrameDesc behind = frame_of(width, height);
    add_draw(behind, { .primitive = 2, .instances = { place({}) }, .nodes = { 0 } });
    const Pixels image = pixels_of(cpu->render(behind));
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            ASSERT_FALSE(cpu->id_at(x, y).has_value());
            ASSERT_TRUE(image.at(x, y) == image.at(0, 0));
        }
    }
}

// Collinear vertices, two vertices that snap to one point, and a triangle between pixel centers
// cover nothing.
TEST(cpu_visibility, degenerate_and_tiny)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene = scene_of({
        { pixel_point(4.5f, 4.5f), pixel_point(20.5f, 12.5f), pixel_point(36.5f, 20.5f) },
        { pixel_point(10.0f, 30.0f), pixel_point(10.001f, 30.0f), pixel_point(20.0f, 40.0f) },
        { pixel_point(40.6f, 40.6f), pixel_point(40.9f, 40.6f), pixel_point(40.7f, 40.9f) },
    });
    upload(*cpu, scene);
    for (uint32_t p = 0; p < 3; ++p)
    {
        frame::FrameDesc f = pixel_frame();
        add_draw(f, { .primitive = p, .instances = { place({}) }, .nodes = { 0 } });
        const Pixels image = pixels_of(cpu->render(f));
        for (uint32_t y = 0; y < PIXEL_FRAME; ++y)
        {
            for (uint32_t x = 0; x < PIXEL_FRAME; ++x)
            {
                ASSERT_FALSE(cpu->id_at(x, y).has_value());
                ASSERT_TRUE(image.at(x, y) == image.at(0, 0));
            }
        }
    }
}

// Vertices far outside the frame, past the guard band, are clipped in clip space and the
// triangle still covers every pixel at the right depth.
TEST(cpu_visibility, guard_band)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    // Odd, so the center pixel's ray points straight ahead.
    constexpr uint32_t width = 71;
    constexpr uint32_t height = 51;
    prep::PreparedScene scene = scene_of({ facing(3.0f, 1e5f) });
    upload(*cpu, scene);
    for (const bool orthographic : { false, true })
    {
        frame::FrameDesc f = frame_of(width, height, orthographic);
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
        (void)cpu->render(f);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                ASSERT_TRUE(cpu->id_at(x, y).has_value());
            }
        }
        ASSERT_NEAR(cpu->depth_at(width / 2, height / 2), 3.0, 3e-4);
    }
}

// Coplanar triangles over the same pixels keep the one submitted first: across draws, and within
// one draw's index list.
TEST(cpu_visibility, equal_depth)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 80;
    constexpr uint32_t height = 72;
    const Triangle tri = facing(3.0f, 1.2f);
    const Triangle other = { vec3{ -1.5f, 1.2f, -3.0f }, vec3{ -1.5f, -1.5f, -3.0f }, vec3{ 1.5f, 0.0f, -3.0f } };
    std::vector<vec3> positions(tri.begin(), tri.end());
    positions.insert(positions.end(), other.begin(), other.end());
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ primitive_of(positions, { 0, 1, 2 }),
                                     primitive_of(positions, { 3, 4, 5, 0, 1, 2 }),
                                     primitive_of(positions, { 0, 1, 2, 3, 4, 5 }) }));
    upload(*cpu, scene);

    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, { .primitive = 0, .material = 1, .instances = { place({}) }, .nodes = { 0 } });
    add_draw(f, { .primitive = 0, .material = 2, .instances = { place({}), place({}) }, .nodes = { 1, 2 } });
    (void)cpu->render(f);
    size_t covered = 0;
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const std::optional<render::Hit> hit = cpu->id_at(x, y);
            if (hit)
            {
                ASSERT_EQ(hit->draw, 0u);
                ++covered;
            }
        }
    }
    ASSERT_TRUE(covered > 500);

    for (const uint32_t p : { 1U, 2U })
    {
        frame::FrameDesc g = frame_of(width, height);
        add_draw(g, { .primitive = p, .instances = { place({}) }, .nodes = { 0 } });
        (void)cpu->render(g);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const double in_tri = inside_by(g.view, tri, x + 0.5, y + 0.5);
                const double in_other = inside_by(g.view, other, x + 0.5, y + 0.5);
                if (in_tri > EDGE_MARGIN && in_other > EDGE_MARGIN)
                {
                    const std::optional<render::Hit> hit = cpu->id_at(x, y);
                    ASSERT_TRUE(hit.has_value());
                    // Primitive 1 lists `other` first, primitive 2 `tri` first.
                    ASSERT_EQ(hit->primitive, 0u);
                }
            }
        }
    }
}

TEST(cpu_visibility, threads_identical)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ terrain(TERRAIN_CELLS) }));
    const frame::FrameDesc f = terrain_frame(301, 197);
    std::vector<Targets> runs;
    for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene);
        runs.push_back(targets_of(*cpu, f));
    }
    ASSERT_TRUE(runs[0] == runs[1]);
    ASSERT_TRUE(runs[0] == runs[2]);
    // The scene covers most of the frame, and the tied copy never shows.
    size_t covered = 0;
    for (size_t i = 0; i < runs[0].ids.size(); i += 2)
    {
        ASSERT_TRUE(runs[0].ids[i] != 1u);
        covered += runs[0].ids[i] != 0xFFFFFFFFU ? size_t{ 1 } : size_t{ 0 };
    }
    ASSERT_TRUE(covered > runs[0].ids.size() / 4);
}

TEST(cpu_visibility, levels_agree)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ terrain(TERRAIN_CELLS) }));
    const frame::FrameDesc f = terrain_frame(301, 197);
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> baseline = cpu_backend(pool, render::CpuIsa::Baseline);
    const std::unique_ptr<render::Backend> best = cpu_backend(pool);
    upload(*baseline, scene);
    upload(*best, scene);
    const Targets low = targets_of(*baseline, f);
    const Targets high = targets_of(*best, f);
    ASSERT_TRUE(low == high);
}

TEST(cpu_visibility, gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    constexpr uint32_t width = 320;
    constexpr uint32_t height = 240;

    prep::PreparedScene scene = scene_of({ facing(3.0f), facing(2.0f, 0.4f) });
    scene.meshes.push_back(mesh_of({ terrain(TERRAIN_CELLS) }));
    scene.materials.resize(8); // the GPU shades every covered pixel with its draw's material
    upload(*gpu, scene);
    upload(*cpu, scene);

    std::vector<frame::FrameDesc> frames;
    for (const bool orthographic : { false, true })
    {
        frame::FrameDesc f = frame_of(width, height, orthographic);
        add_draw(f, { .primitive = 0, .instances = { place({}), place({ 1.3f, 0.4f, -1.0f }) }, .nodes = { 0, 1 } });
        add_draw(
            f, { .primitive = 1,
                 .instances = { place({ 0.3f, 0.0f, 0.0f }, -1.0f) },
                 .nodes = { 2 },
                 .cull_back = true,
                 .flip_winding = true }
        );
        frames.push_back(std::move(f));
    }
    frame::FrameDesc dense = terrain_frame(width, height);
    for (frame::Draw &draw : dense.draws)
    {
        draw.mesh = 1;
    }
    frames.push_back(std::move(dense));

    // The ids on a grid of pixel centers: equal except where a triangle edge passes a center, whose
    // coverage may differ. GPU id_at reads back one pixel per call, so a grid keeps the test fast.
    constexpr uint32_t step = 7;
    for (const frame::FrameDesc &f : frames)
    {
        static_cast<void>(cpu->render(f));
        static_cast<void>(gpu->render(f));
        size_t samples = 0;
        size_t covered = 0;
        size_t differing = 0;
        for (uint32_t y = step / 2; y < height; y += step)
        {
            for (uint32_t x = step / 2; x < width; x += step)
            {
                const std::optional<render::Hit> on_cpu = cpu->id_at(x, y);
                const std::optional<render::Hit> on_gpu = gpu->id_at(x, y);
                ++samples;
                covered += on_cpu ? 1U : 0U;
                const bool same =
                    on_cpu.has_value() == on_gpu.has_value() &&
                    (!on_cpu || (on_cpu->instance == on_gpu->instance && on_cpu->primitive == on_gpu->primitive));
                differing += same ? 0U : 1U;
            }
        }
        ASSERT_TRUE(covered > samples / 10);
        if (differing * 100 > samples)
        {
            ASSERT_FAIL(std::to_string(differing) + " of " + std::to_string(samples) + " sampled ids differ");
        }
    }
}

// The front end against the scalar one it replaced (tests/render/cpu/reference_front_end.h):
// the tile raster of every level this CPU runs must draw identical depth and ids from both.
namespace
{
    struct FrontCase
    {
        std::string name;
        std::shared_ptr<const prep::PreparedScene> scene;
        frame::FrameDesc frame;
    };

    struct Visibility
    {
        std::vector<float> depth;
        std::vector<uint32_t> instance;
        std::vector<uint32_t> primitive;
        size_t entries = 0; // bin entries over all tiles
        size_t compact = 0; // of which compact records

        [[nodiscard]] bool same_as(const Visibility &o) const
        {
            return instance == o.instance && primitive == o.primitive && depth.size() == o.depth.size() &&
                   std::ranges::equal(
                       depth, o.depth, {}, [](float d) { return std::bit_cast<uint32_t>(d); },
                       [](float d) { return std::bit_cast<uint32_t>(d); }
                   );
        }
    };

    template <class RasterTile>
    Visibility draw_bins(
        const std::vector<render::cpu::BinChunk> &chunks,
        uint32_t tiles_x,
        uint32_t tiles_y,
        const RasterTile &raster_tile,
        const render::cpu::FrameInputs *inputs = nullptr
    )
    {
        const size_t tiles = size_t{ tiles_x } * tiles_y;
        Visibility v;
        v.depth.resize(tiles * render::cpu::TILE_PIXELS);
        v.instance.resize(tiles * render::cpu::TILE_PIXELS);
        v.primitive.resize(tiles * render::cpu::TILE_PIXELS);
        for (size_t t = 0; t < tiles; ++t)
        {
            const size_t offset = t * render::cpu::TILE_PIXELS;
            raster_tile({ .chunks = chunks.data(),
                          .chunk_count = chunks.size(),
                          .tile = static_cast<uint32_t>(t),
                          .x = static_cast<uint32_t>(t % tiles_x) * render::cpu::TILE_SIZE,
                          .y = static_cast<uint32_t>(t / tiles_x) * render::cpu::TILE_SIZE,
                          .depth = v.depth.data() + offset,
                          .instance = v.instance.data() + offset,
                          .primitive = v.primitive.data() + offset,
                          .inputs = inputs });
        }
        for (const render::cpu::BinChunk &chunk : chunks)
        {
            v.entries += chunk.tile_start[tiles];
            for (uint32_t e = 0; e < chunk.tile_start[tiles]; ++e)
            {
                v.compact += (chunk.entries[e] & render::cpu::COMPACT_ENTRY) != 0 ? 1U : 0U;
            }
        }
        return v;
    }

    Visibility front_end(const FrontCase &c, const render::cpu::Kernels &kernels, platform::ThreadPool &pool)
    {
        render::cpu::FrontEnd front;
        const frame::View &view = c.frame.view;
        front.run(c.frame, c.scene.get(), view.output_width, view.output_height, kernels, pool);
        return draw_bins(front.chunks(), front.tiles_x(), front.tiles_y(), kernels.raster_tile);
    }

    Visibility reference(const FrontCase &c, const render::cpu::Kernels &kernels, platform::ThreadPool &pool)
    {
        render::cpu::reference::FrontEnd front;
        const frame::View &view = c.frame.view;
        front.run(c.frame, c.scene.get(), view.output_width, view.output_height, pool);
        return draw_bins(front.chunks(), front.tiles_x(), front.tiles_y(), kernels.raster_tile);
    }

    std::shared_ptr<const prep::PreparedScene> shared(prep::PreparedScene scene)
    {
        return std::make_shared<const prep::PreparedScene>(std::move(scene));
    }

    frame::FrameDesc one_draw(frame::FrameDesc f, const DrawSpec &spec)
    {
        add_draw(f, spec);
        return f;
    }

    // A unit sphere of `rings` by `segments` quads, two triangles each, counterclockwise from
    // outside.
    prep::PreparedPrimitive sphere(uint32_t rings, uint32_t segments)
    {
        prep::PreparedPrimitive p;
        for (uint32_t i = 0; i <= rings; ++i)
        {
            const double theta = std::numbers::pi * i / rings;
            for (uint32_t j = 0; j <= segments; ++j)
            {
                const double phi = 2.0 * std::numbers::pi * j / segments;
                p.positions.emplace_back(
                    static_cast<float>(std::sin(theta) * std::cos(phi)), static_cast<float>(std::cos(theta)),
                    static_cast<float>(-std::sin(theta) * std::sin(phi))
                );
            }
        }
        const uint32_t row = segments + 1;
        for (uint32_t i = 0; i < rings; ++i)
        {
            for (uint32_t j = 0; j < segments; ++j)
            {
                const uint32_t a = (i * row) + j;
                p.indices.insert(p.indices.end(), { a, a + row, a + row + 1, a, a + row + 1, a + 1 });
            }
        }
        return p;
    }

    // About 260k triangles.
    constexpr uint32_t SPHERE_RINGS = 256;
    constexpr uint32_t SPHERE_SEGMENTS = 512;

    using Turn = std::array<std::array<float, 3>, 3>;

    // A turn by `pitch` about x after `yaw` about y, as rows.
    Turn turn(float yaw, float pitch)
    {
        const float cy = std::cos(yaw);
        const float sy = std::sin(yaw);
        const float cp = std::cos(pitch);
        const float sp = std::sin(pitch);
        return { std::array<float, 3>{ cy, 0.0f, sy }, std::array<float, 3>{ sp * sy, cp, -sp * cy },
                 std::array<float, 3>{ -cp * sy, sp, cp * cy } };
    }

    // An instance turned by `own` that lands at `ahead` in camera space once `view` applies.
    frame::InstanceTransform turned_instance(const Turn &view, const Turn &own, const vec3 &ahead)
    {
        frame::InstanceTransform t;
        for (size_t r = 0; r < 3; ++r)
        {
            const float at = (view[0][r] * ahead.x) + (view[1][r] * ahead.y) + (view[2][r] * ahead.z);
            t.rows.at(r) = vec4{ own.at(r)[0], own.at(r)[1], own.at(r)[2], at };
        }
        return t;
    }

    // Thin triangles across most of a 10 by 8 tile frame at four slopes: their bounds hold many
    // tiles that no pixel of theirs reaches.
    FrontCase sliver_case()
    {
        const auto slivers = shared(scene_of({
            { vec3{ -2.0f, -1.5f, -5.0f }, vec3{ 2.0f, 1.5f, -5.0f }, vec3{ 2.0f, 1.45f, -5.0f } },
            { vec3{ -2.0f, 1.5f, -5.0f }, vec3{ 2.0f, -1.5f, -5.0f }, vec3{ 2.0f, -1.45f, -5.0f } },
            { vec3{ -2.0f, -0.3f, -5.0f }, vec3{ 2.0f, 0.3f, -5.0f }, vec3{ 2.0f, 0.32f, -5.0f } },
            { vec3{ -0.2f, -1.5f, -5.0f }, vec3{ 0.2f, 1.5f, -5.0f }, vec3{ 0.22f, 1.5f, -5.0f } },
        }));
        frame::FrameDesc f = frame_of(320, 240);
        for (uint32_t p = 0; p < 4; ++p)
        {
            add_draw(f, { .primitive = p, .instances = { place({}) }, .nodes = { 0 } });
        }
        return { "slivers", slivers, f };
    }

    // The fixtures of the cpu_visibility tests above, and dense meshes: most of their triangles
    // cover no pixel center or one, two copies tie in depth, and the near plane cuts one.
    std::vector<FrontCase> front_cases()
    {
        std::vector<FrontCase> cases;
        const auto add =
            [&cases](std::string name, const std::shared_ptr<const prep::PreparedScene> &scene, frame::FrameDesc f)
        { cases.push_back({ std::move(name), scene, std::move(f) }); };
        const frame::InstanceTransform here = place({});

        const auto one = shared(scene_of({ facing(3.0f) }));
        add("one triangle", one, one_draw(frame_of(64, 48), { .material = 3, .instances = { here }, .nodes = { 7 } }));
        for (const std::array<uint32_t, 2> size :
             { std::array<uint32_t, 2>{ 37, 23 }, std::array<uint32_t, 2>{ 211, 163 },
               std::array<uint32_t, 2>{ 59, 101 } })
        {
            add("resize", one, one_draw(frame_of(size[0], size[1]), { .instances = { here }, .nodes = { 0 } }));
        }

        prep::PreparedScene quad;
        quad.meshes.push_back(mesh_of({ primitive_of(
            { vec3{ -50.0f, -50.0f, -5.0f }, vec3{ 50.0f, -50.0f, -5.0f }, vec3{ 50.0f, 50.0f, -5.0f },
              vec3{ -50.0f, 50.0f, -5.0f } },
            { 0, 1, 2, 0, 2, 3 }
        ) }));
        const auto quad_scene = shared(std::move(quad));
        for (const bool orthographic : { false, true })
        {
            add("depth", quad_scene,
                one_draw(frame_of(40, 30, orthographic), { .instances = { here }, .nodes = { 0 } }));
        }

        const Triangle near = facing(2.0f);
        const Triangle far = facing(4.0f, 3.0f);
        std::vector<vec3> stacked(far.begin(), far.end());
        stacked.insert(stacked.end(), near.begin(), near.end());
        prep::PreparedScene nearest;
        nearest.meshes.push_back(mesh_of({ primitive_of(stacked, { 0, 1, 2, 3, 4, 5 }),
                                           primitive_of(stacked, { 3, 4, 5, 0, 1, 2 }) }));
        const auto nearest_scene = shared(std::move(nearest));
        for (const uint32_t p : { 0U, 1U })
        {
            add("nearest wins", nearest_scene,
                one_draw(frame_of(32, 32), { .primitive = p, .instances = { here }, .nodes = { 0 } }));
        }

        const Triangle front = facing(3.0f);
        const Triangle back = { front[0], front[2], front[1] };
        const auto sides = shared(scene_of({ back, front }));
        for (const bool cull : { true, false })
        {
            add("culling", sides,
                one_draw(frame_of(32, 32), { .instances = { here }, .nodes = { 0 }, .cull_back = cull }));
        }
        for (const uint32_t p : { 0U, 1U })
        {
            add("mirrored instance", sides,
                one_draw(
                    frame_of(32, 32), { .primitive = p,
                                        .instances = { place({}, -1.0f) },
                                        .nodes = { 0 },
                                        .cull_back = true,
                                        .flip_winding = true }
                ));
        }

        const Triangle small = facing(4.0f, 0.6f);
        prep::PreparedScene instanced;
        instanced.meshes.push_back(mesh_of({ primitive_of({ small.begin(), small.end() }, { 0, 1, 2 }) }));
        instanced.meshes.push_back(mesh_of({ primitive_of({ small.begin(), small.end() }, { 0, 1, 2 }) }));
        frame::FrameDesc instancing = frame_of(96, 32);
        add_draw(instancing, { .mesh = 1, .instances = { place({ 0.0f, 100.0f, 0.0f }) }, .nodes = { 11 } });
        add_draw(
            instancing, { .instances = { place({ -2.5f, 0.0f, 0.0f }), here, place({ 2.5f, 0.0f, 0.0f }) },
                          .nodes = { 20, 21, 22 } }
        );
        add("instancing", shared(std::move(instanced)), instancing);

        prep::PreparedScene many;
        many.meshes.push_back(mesh_of({ primitive_of(
            { vec3{ -0.5f, -0.5f, 0.0f }, vec3{ 0.5f, -0.5f, 0.0f }, vec3{ 0.0f, 0.5f, 0.0f } }, { 0, 1, 2 }
        ) }));
        many.meshes.push_back(mesh_of(
            { primitive_of(
                  { vec3{ -0.5f, -0.5f, 0.0f }, vec3{ 0.5f, -0.5f, 0.0f }, vec3{ 0.0f, 0.5f, 0.0f } }, { 0, 1, 2 }
              ),
              primitive_of(
                  { vec3{ -1.0f, -0.5f, 0.0f }, vec3{ 0.0f, -0.5f, 0.0f }, vec3{ 1.0f, -0.5f, 0.0f },
                    vec3{ -1.0f, 0.5f, 0.0f }, vec3{ 0.0f, 0.5f, 0.0f }, vec3{ 1.0f, 0.5f, 0.0f } },
                  { 0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4 }
              ) }
        ));
        frame::FrameDesc many_frame = frame_of(96, 48);
        add_draw(many_frame, { .mesh = 0, .instances = { place({ -2.0f, 0.0f, -5.0f }) }, .nodes = { 1 } });
        add_draw(
            many_frame, { .mesh = 1, .primitive = 0, .instances = { place({ 0.0f, 1.0f, -5.0f }) }, .nodes = { 2 } }
        );
        add_draw(
            many_frame, { .mesh = 1, .primitive = 1, .instances = { place({ 1.5f, -1.0f, -5.0f }) }, .nodes = { 3 } }
        );
        add("many primitives", shared(std::move(many)), many_frame);

        // The top-left fixtures, every primitive in one frame so shared edges meet.
        const vec3 a = pixel_point(8.5f, 8.5f);
        const vec3 b = pixel_point(40.5f, 8.5f);
        const vec3 c = pixel_point(40.5f, 40.5f);
        const vec3 d = pixel_point(8.5f, 40.5f);
        const auto edge = shared(scene_of({ { a, c, b }, { a, d, c } }));
        frame::FrameDesc edge_frame = pixel_frame();
        for (const uint32_t p : { 0U, 1U })
        {
            add_draw(edge_frame, { .primitive = p, .instances = { here }, .nodes = { 0 } });
        }
        add("top-left shared edge", edge, edge_frame);
        const vec3 hub = pixel_point(24.5f, 24.5f);
        const std::array<vec3, 8> ring = { pixel_point(16.5f, 16.5f), pixel_point(24.5f, 16.5f),
                                           pixel_point(32.5f, 16.5f), pixel_point(32.5f, 24.5f),
                                           pixel_point(32.5f, 32.5f), pixel_point(24.5f, 32.5f),
                                           pixel_point(16.5f, 32.5f), pixel_point(16.5f, 24.5f) };
        std::vector<Triangle> fan;
        fan.reserve(ring.size());
        for (size_t i = 0; i < ring.size(); ++i)
        {
            fan.push_back({ hub, ring.at(i), ring.at((i + 1) % ring.size()) });
        }
        const auto fan_scene = shared(scene_of(fan));
        frame::FrameDesc fan_frame = pixel_frame();
        for (uint32_t p = 0; p < fan.size(); ++p)
        {
            add_draw(fan_frame, { .primitive = p, .instances = { here }, .nodes = { 0 } });
        }
        add("top-left shared vertex", fan_scene, fan_frame);

        const auto borders =
            shared(scene_of({ facing(3.0f, 1.6f),
                              { pixel_point(9.2f, 9.7f), pixel_point(14.8f, 10.1f), pixel_point(11.3f, 14.6f) },
                              { pixel_point(29.3f, 30.1f), pixel_point(35.7f, 30.4f), pixel_point(31.2f, 35.9f) } }));
        add("tile borders", borders, one_draw(frame_of(301, 197), { .instances = { here }, .nodes = { 0 } }));
        for (const uint32_t p : { 1U, 2U })
        {
            add("block borders", borders,
                one_draw(pixel_frame(), { .primitive = p, .instances = { here }, .nodes = { 0 } }));
        }

        const std::array<vec3, 4> floor = { vec3{ -20.0f, -1.0f, 5.0f }, vec3{ 20.0f, -1.0f, 5.0f },
                                            vec3{ 20.0f, -1.0f, -50.0f }, vec3{ -20.0f, -1.0f, -50.0f } };
        prep::PreparedScene clipped;
        clipped.meshes.push_back(mesh_of(
            { primitive_of({ floor.begin(), floor.end() }, { 0, 1, 2, 0, 2, 3 }),
              primitive_of(
                  { vec3{ 0.0f, 0.5f, -0.001f }, vec3{ 1.0f, 1.0f, -3.0f }, vec3{ -1.0f, 1.0f, -3.0f } }, { 0, 1, 2 }
              ),
              primitive_of(
                  { vec3{ -1.0f, -1.0f, 3.0f }, vec3{ 1.0f, -1.0f, 3.0f }, vec3{ 0.0f, 1.0f, 3.0f } }, { 0, 1, 2 }
              ) }
        ));
        const auto clipped_scene = shared(std::move(clipped));
        for (const uint32_t p : { 0U, 1U, 2U })
        {
            add("near clipping", clipped_scene,
                one_draw(frame_of(64, 48), { .primitive = p, .instances = { here }, .nodes = { 0 } }));
        }

        const auto degenerate = shared(scene_of({
            { pixel_point(4.5f, 4.5f), pixel_point(20.5f, 12.5f), pixel_point(36.5f, 20.5f) },
            { pixel_point(10.0f, 30.0f), pixel_point(10.001f, 30.0f), pixel_point(20.0f, 40.0f) },
            { pixel_point(40.6f, 40.6f), pixel_point(40.9f, 40.6f), pixel_point(40.7f, 40.9f) },
        }));
        frame::FrameDesc degenerate_frame = pixel_frame();
        for (uint32_t p = 0; p < 3; ++p)
        {
            add_draw(degenerate_frame, { .primitive = p, .instances = { here }, .nodes = { 0 } });
        }
        add("degenerate and tiny", degenerate, degenerate_frame);

        cases.push_back(sliver_case());

        const auto huge = shared(scene_of({ facing(3.0f, 1e5f) }));
        for (const bool orthographic : { false, true })
        {
            add("guard band", huge,
                one_draw(frame_of(71, 51, orthographic), { .instances = { here }, .nodes = { 0 } }));
        }

        const Triangle tri = facing(3.0f, 1.2f);
        const Triangle other = { vec3{ -1.5f, 1.2f, -3.0f }, vec3{ -1.5f, -1.5f, -3.0f }, vec3{ 1.5f, 0.0f, -3.0f } };
        std::vector<vec3> coplanar(tri.begin(), tri.end());
        coplanar.insert(coplanar.end(), other.begin(), other.end());
        prep::PreparedScene equal;
        equal.meshes.push_back(mesh_of({ primitive_of(coplanar, { 0, 1, 2 }),
                                         primitive_of(coplanar, { 3, 4, 5, 0, 1, 2 }),
                                         primitive_of(coplanar, { 0, 1, 2, 3, 4, 5 }) }));
        const auto equal_scene = shared(std::move(equal));
        frame::FrameDesc equal_frame = frame_of(80, 72);
        add_draw(equal_frame, { .primitive = 0, .instances = { here }, .nodes = { 0 } });
        add_draw(equal_frame, { .primitive = 0, .instances = { here, here }, .nodes = { 1, 2 } });
        add("equal depth", equal_scene, equal_frame);
        for (const uint32_t p : { 1U, 2U })
        {
            add("equal depth", equal_scene,
                one_draw(frame_of(80, 72), { .primitive = p, .instances = { here }, .nodes = { 0 } }));
        }

        prep::PreparedScene land;
        land.meshes.push_back(mesh_of({ terrain(TERRAIN_CELLS) }));
        const auto land_scene = shared(std::move(land));
        add("terrain", land_scene, terrain_frame(301, 197));
        add("sub-pixel terrain", land_scene, terrain_frame(96, 64));

        prep::PreparedScene ball;
        ball.meshes.push_back(mesh_of({ sphere(SPHERE_RINGS, SPHERE_SEGMENTS) }));
        const auto ball_scene = shared(std::move(ball));
        // Two copies that tie everywhere, the second culled, and a third through the near plane.
        const frame::InstanceTransform ahead = place({ 0.3f, -0.2f, -3.0f });
        for (const std::array<uint32_t, 2> size :
             { std::array<uint32_t, 2>{ 160, 120 }, std::array<uint32_t, 2>{ 640, 360 } })
        {
            frame::FrameDesc f = frame_of(size[0], size[1]);
            add_draw(f, { .instances = { ahead }, .nodes = { 0 } });
            add_draw(f, { .instances = { ahead }, .nodes = { 1 }, .cull_back = true });
            add_draw(f, { .instances = { place({ -0.4f, 0.1f, -0.5f }) }, .nodes = { 2 } });
            add("dense sphere", ball_scene, std::move(f));
        }
        // The same under a turned view and turned instances: angles with no short binary form make
        // every entry of the clip matrix products count.
        const Turn view = turn(0.7f, 0.3f);
        for (const bool orthographic : { false, true })
        {
            frame::FrameDesc f = frame_of(320, 200, orthographic);
            for (size_t column = 0; column < 3; ++column)
            {
                for (size_t r = 0; r < 3; ++r)
                {
                    f.view.view.m[column][r] = view.at(r).at(column);
                }
            }
            f.view.inverse_view = inverse(f.view.view).value_or(mat4::identity());
            add_draw(
                f,
                { .instances = { turned_instance(view, turn(-0.45f, 1.1f), { 0.2f, -0.1f, -3.0f }) }, .nodes = { 0 } }
            );
            add_draw(
                f, { .instances = { turned_instance(view, turn(2.3f, -0.8f), { -0.1f, 0.15f, -2.9f }) },
                     .nodes = { 1 },
                     .cull_back = true }
            );
            add_draw(
                f, { .instances = { turned_instance(view, turn(0.9f, 0.2f), { 0.5f, 0.0f, -0.6f }) }, .nodes = { 2 } }
            );
            add("turned sphere", ball_scene, std::move(f));
        }
        // Two draws of the dense sphere from entries of their own, one over two instances.
        {
            const std::vector<vec3> &rest = ball_scene->meshes[0].primitives[0].positions;
            frame::FrameDesc f = frame_of(320, 200);
            f.deformed.resize(2);
            for (const vec3 &p : rest)
            {
                f.deformed[0].positions.push_back(p * (1.0f + (0.15f * std::sin(9.0f * p.y))));
                f.deformed[1].positions.emplace_back((0.6f * p.x) + 0.4f, 1.3f * p.y, 0.6f * p.z);
            }
            add_draw(f, { .instances = { place({ -0.8f, 0.0f, -3.5f }) }, .nodes = { 0 } });
            f.draws.back().deformed = 0;
            add_draw(
                f, { .instances = { place({ 0.2f, 0.1f, -3.0f }), place({ 1.0f, -0.3f, -4.0f }) }, .nodes = { 1, 2 } }
            );
            f.draws.back().deformed = 1;
            add("deformed sphere", ball_scene, std::move(f));
        }
        return cases;
    }
} // namespace

TEST(cpu_front_end, matches_reference)
{
    platform::ThreadPool pool(16);
    const std::span<const render::cpu::Kernels *const> levels = render::cpu::available_kernels();
    ASSERT_TRUE(!levels.empty());
    for (const FrontCase &c : front_cases())
    {
        for (const render::cpu::Kernels *kernels : levels)
        {
            const Visibility expected = reference(c, *kernels, pool);
            const Visibility actual = front_end(c, *kernels, pool);
            if (!actual.same_as(expected))
            {
                ASSERT_FAIL(c.name + " differs at level " + std::string(render::cpu::level_name(*kernels)));
            }
        }
    }
}

// The reference bins every tile of a triangle's bounds; the front end skips tiles the triangle
// cannot reach, and the image stays the same (matches_reference).
TEST(cpu_front_end, slivers_skip_tiles_they_miss)
{
    platform::ThreadPool pool(4);
    const FrontCase c = sliver_case();
    for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
    {
        const Visibility expected = reference(c, *kernels, pool);
        const Visibility actual = front_end(c, *kernels, pool);
        ASSERT_TRUE(actual.same_as(expected));
        ASSERT_TRUE(actual.entries * 2 < expected.entries);
    }
}

// Two copies of a mesh whose triangles are mostly far below a pixel: compact records carry most
// of the coverage and every covered center ties, which the first copy must win.
TEST(cpu_front_end, compact_records)
{
    platform::ThreadPool pool(8);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ sphere(SPHERE_RINGS, SPHERE_SEGMENTS) }));
    const auto shared_scene = shared(std::move(scene));
    for (const bool orthographic : { false, true })
    {
        frame::FrameDesc f = frame_of(48, 40, orthographic);
        for (const uint32_t node : { 0U, 1U })
        {
            add_draw(f, { .instances = { place({ 0.0f, 0.0f, -2.2f }) }, .nodes = { node } });
        }
        const FrontCase c{ .name = "sub-pixel sphere", .scene = shared_scene, .frame = f };
        for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
        {
            const Visibility actual = front_end(c, *kernels, pool);
            ASSERT_TRUE(actual.same_as(reference(c, *kernels, pool)));
            ASSERT_TRUE(actual.compact * 2 > actual.entries);
            size_t covered = 0;
            for (const uint32_t instance : actual.instance)
            {
                ASSERT_TRUE(instance != 1U);
                covered += instance == 0U ? 1U : 0U;
            }
            ASSERT_TRUE(covered > 200);
        }
    }
}

// Groups of eight of each kind, so whole 8-wide batches and mixed ones reject: back faces of a
// culled draw, triangles behind the eye, off the frame inside and beyond the guard band, collinear
// ones, ones whose vertices snap together, and ones between pixel centers.
TEST(cpu_front_end, rejects)
{
    std::vector<Triangle> rejected;
    for (int i = 0; i < 8; ++i)
    {
        const float s = static_cast<float>(i) * 0.01f;
        rejected.push_back({ pixel_point(20.0f + s, 10.0f), pixel_point(30.0f, 20.0f), pixel_point(10.0f, 20.0f) });
        rejected.push_back({ vec3{ -1.0f + s, -1.0f, 3.0f }, vec3{ 1.0f, -1.0f, 3.0f }, vec3{ 0.0f, 1.0f, 3.0f + s } });
        rejected.push_back({ pixel_point(-40.0f - s, 10.0f), pixel_point(-20.0f, 10.0f), pixel_point(-30.0f, 20.0f) });
        rejected.push_back({ pixel_point(-1e6f - s, 10.0f), pixel_point(-2e6f, 10.0f), pixel_point(-1.5e6f, 20.0f) });
        rejected.push_back({ pixel_point(4.5f, 4.5f + s), pixel_point(20.5f, 12.5f + s), pixel_point(36.5f, 20.5f + s) }
        );
        rejected.push_back({ pixel_point(10.0f, 30.0f), pixel_point(10.001f, 30.0f), pixel_point(20.0f + s, 40.0f) });
        rejected.push_back({ pixel_point(40.6f, 40.6f), pixel_point(40.9f, 40.6f), pixel_point(40.7f + s, 40.9f) });
    }
    std::vector<vec3> positions;
    std::vector<uint32_t> indices;
    for (const Triangle &t : rejected)
    {
        for (const vec3 &p : t)
        {
            indices.push_back(static_cast<uint32_t>(positions.size()));
            positions.push_back(p);
        }
    }
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ primitive_of(positions, indices) }));
    frame::FrameDesc f = pixel_frame();
    add_draw(f, { .instances = { place({}) }, .nodes = { 0 }, .cull_back = true });
    platform::ThreadPool pool(4);
    for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
    {
        render::cpu::FrontEnd front;
        front.run(f, &scene, PIXEL_FRAME, PIXEL_FRAME, *kernels, pool);
        const size_t tiles = size_t{ front.tiles_x() } * front.tiles_y();
        ASSERT_TRUE(!front.chunks().empty());
        for (const render::cpu::BinChunk &chunk : front.chunks())
        {
            ASSERT_EQ(chunk.tile_start[tiles], 0u);
        }
    }
}

// One vertex near the eye and others about 2^30 times farther: rounding bends the clipped polygon
// until a plane crosses more than two of its edges, and it would take nine vertices.
TEST(cpu_front_end, drops_triangles_that_clip_to_too_many_vertices)
{
    const std::vector<Triangle> bent = {
        { vec3{ 149495.953f, 30433.9219f, -715.774109f }, vec3{ -26.5115032f, 19.1438618f, 0.0713034645f },
          vec3{ -835872448.0f, -2.2868608e+09f, -4171085.0f } },
        { vec3{ -6.7162921e+09f, 1.30297815e+10f, -7977379.5f }, vec3{ -11.3937178f, 15.4616365f, -0.0023346555f },
          vec3{ 161632.656f, -10584.8193f, -703.344116f } },
        { vec3{ 16.5998211f, 16.2122459f, 0.030693613f }, vec3{ -1654617.88f, 315181.562f, -8501.5625f },
          vec3{ 5.0456704e+09f, -9.71570381e+09f, -24630110.0f } },
        { vec3{ 10.2915573f, -5.32797718f, -0.00577542093f }, vec3{ -4.7392664f, -2.09777355f, -0.0207199398f },
          vec3{ 2.18452966e+09f, -2.27048294e+09f, -1001929.0f } },
    };
    std::vector<vec3> positions;
    for (const Triangle &t : bent)
    {
        positions.insert(positions.end(), t.begin(), t.end());
    }
    std::vector<uint32_t> indices(positions.size());
    std::iota(indices.begin(), indices.end(), 0U);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ primitive_of(positions, indices) }));
    frame::FrameDesc f = frame_of(64, 48);
    add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
    platform::ThreadPool pool(1);
    for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
    {
        render::cpu::FrontEnd front;
        front.run(f, &scene, 64, 48, *kernels, pool);
        const size_t tiles = size_t{ front.tiles_x() } * front.tiles_y();
        ASSERT_EQ(front.chunks().size(), size_t{ 1 });
        ASSERT_EQ(front.chunks()[0].tile_start[tiles], 0U);
    }
}

// A vertex halfway between two 1/256 pixel steps takes the even one, on both sides of 0, in the
// wide transform and in the scalar one of clipped triangles.
TEST(cpu_front_end, ties_round_to_even)
{
    constexpr std::array<int32_t, 4> steps = { 2560, 2561, -769, -770 };
    const auto pixels = [](int32_t step) { return (static_cast<float>(step) + 0.5f) / render::cpu::SUBPIXEL_ONE; };
    const auto even = [](int32_t step) { return step % 2 == 0 ? step : step + 1; };
    platform::ThreadPool pool(1);
    // The second is past the guard band, where the triangle is clipped and keeps its first vertex.
    for (const float below : { 40.0f, 20000.0f })
    {
        std::vector<vec3> positions;
        for (const int32_t x : steps)
        {
            for (const int32_t y : steps)
            {
                positions.push_back(pixel_point(pixels(x), pixels(y)));
                positions.push_back(pixel_point(60.0f, 30.0f));
                positions.push_back(pixel_point(20.0f, below));
            }
        }
        std::vector<uint32_t> indices(positions.size());
        std::iota(indices.begin(), indices.end(), 0U);
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of({ primitive_of(positions, indices) }));
        frame::FrameDesc f = pixel_frame();
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
        for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
        {
            render::cpu::FrontEnd front;
            front.run(f, &scene, PIXEL_FRAME, PIXEL_FRAME, *kernels, pool);
            const size_t tiles = size_t{ front.tiles_x() } * front.tiles_y();
            std::array<bool, steps.size() * steps.size()> seen{};
            for (const render::cpu::BinChunk &chunk : front.chunks())
            {
                for (size_t e = 0; e < chunk.tile_start[tiles]; ++e)
                {
                    ASSERT_EQ(chunk.entries[e] & render::cpu::COMPACT_ENTRY, 0U);
                    const render::cpu::PackedTriangle &t = chunk.triangles[chunk.entries[e]];
                    seen.at(t.primitive) = true;
                    ASSERT_EQ(t.x[0], even(steps.at(t.primitive / steps.size())));
                    ASSERT_EQ(t.y[0], even(steps.at(t.primitive % steps.size())));
                }
            }
            ASSERT_TRUE(std::ranges::all_of(seen, [](bool s) { return s; }));
        }
    }
}

// Triangles around the size that rasters a row at a time, as wide as a vector and 16 pixels tall,
// against a scalar raster, over and under larger ones.
TEST(cpu_raster, small_triangles)
{
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same cases every run
    std::mt19937 random(11);
    const auto between = [&random](float low, float high)
    { return low + ((high - low) * (static_cast<float>(random() % 4097U) / 4096.0f)); };
    std::vector<vec3> positions;
    const auto add = [&positions](const Triangle &t) { positions.insert(positions.end(), t.begin(), t.end()); };

    // Large triangles bring rows 0 to 7 and 16 to 23 near, and the pixels between them stay far. The
    // small one spans all three rows of blocks and shows in the middle one only.
    for (const float top : { 0.0f, 16.0f })
    {
        add({ pixel_point(0.0f, top, 1.5f), pixel_point(0.0f, top + 8.0f, 1.5f), pixel_point(64.0f, top, 1.5f) });
        add({ pixel_point(64.0f, top, 1.5f), pixel_point(0.0f, top + 8.0f, 1.5f), pixel_point(64.0f, top + 8.0f, 1.5f) }
        );
    }
    const size_t between_rows = positions.size() / 3;
    add({ pixel_point(9.0f, 7.0f, 2.0f), pixel_point(9.0f, 22.0f, 2.0f), pixel_point(15.0f, 14.0f, 2.0f) });

    for (int i = 0; i < 4000; ++i)
    {
        const float x = between(-4.0f, 68.0f);
        const float y = between(-4.0f, 68.0f);
        const float distance = between(1.2f, 60.0f);
        // Every eighth is large, and some reach far past the frame, which cuts their bounds to a few
        // pixels.
        const float width = i % 8 == 0 ? 60.0f : 9.5f;
        const float height = i % 8 == 0 ? 60.0f : 18.0f;
        const float past = i % 16 == 1 ? 3000.0f : 0.0f;
        const auto corner = [&]
        {
            return pixel_point(
                x + between(-0.5f * width, 0.5f * width), y + between(-0.5f * height, 0.5f * height),
                distance + between(-1.0f, 1.0f)
            );
        };
        Triangle t = { corner(), corner(), corner() };
        t[2].x += x < 32.0f ? -past : past;
        add(t);
    }
    std::vector<uint32_t> indices(positions.size());
    std::iota(indices.begin(), indices.end(), 0U);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ primitive_of(positions, indices) }));
    platform::ThreadPool pool(4);
    for (const size_t triangles : { between_rows + 1, positions.size() / 3 })
    {
        scene.meshes[0].primitives[0].indices.assign(
            indices.begin(), indices.begin() + static_cast<ptrdiff_t>(triangles * 3)
        );
        frame::FrameDesc f = pixel_frame();
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
        render::cpu::reference::FrontEnd front;
        front.run(f, &scene, PIXEL_FRAME, PIXEL_FRAME, pool);
        const Visibility expected =
            draw_bins(front.chunks(), front.tiles_x(), front.tiles_y(), render::cpu::reference::raster_tile);
        ASSERT_TRUE(triangles > between_rows + 1 || std::ranges::count(expected.primitive, between_rows) > 10);
        for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
        {
            ASSERT_TRUE(
                draw_bins(front.chunks(), front.tiles_x(), front.tiles_y(), kernels->raster_tile).same_as(expected)
            );
        }
    }
}

namespace
{
    // What the reference front end and raster show of the triangles whose corners are three
    // `corners` each, in pixels right and down and distance, in a frame of the given size. Fails
    // where a level's front end and raster differ.
    Visibility expect_as_reference(
        const std::string &name,
        uint32_t width,
        uint32_t height,
        const std::vector<vec3> &corners,
        bool cull_back = false
    )
    {
        const float half_width = static_cast<float>(width) / 2.0f;
        const float half_height = static_cast<float>(height) / 2.0f;
        std::vector<vec3> positions;
        positions.reserve(corners.size());
        for (const vec3 &c : corners)
        {
            positions.emplace_back(c.x - half_width, half_height - c.y, -c.z);
        }
        std::vector<uint32_t> indices(positions.size());
        std::iota(indices.begin(), indices.end(), 0U);
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of({ primitive_of(positions, indices) }));
        const mat4 projection = orthographic_reverse_z(half_height, half_width / half_height, ZNEAR, 100.0f);
        frame::FrameDesc f = frame_with(width, height, projection, true);
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 }, .cull_back = cull_back });
        platform::ThreadPool pool(1);
        render::cpu::reference::FrontEnd reference_front;
        reference_front.run(f, &scene, width, height, pool);
        Visibility expected = draw_bins(
            reference_front.chunks(), reference_front.tiles_x(), reference_front.tiles_y(),
            render::cpu::reference::raster_tile
        );
        for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
        {
            render::cpu::FrontEnd front;
            front.run(f, &scene, width, height, *kernels, pool);
            if (!draw_bins(front.chunks(), front.tiles_x(), front.tiles_y(), kernels->raster_tile).same_as(expected))
            {
                ASSERT_FAIL(name + " differs at level " + std::string(render::cpu::level_name(*kernels)));
            }
        }
        return expected;
    }

    size_t shown_pixels(const Visibility &v)
    {
        return v.instance.size() - static_cast<size_t>(std::ranges::count(v.instance, render::cpu::NO_GEOMETRY));
    }
} // namespace

// A small triangle in two columns of blocks, one of which a nearer strip hides.
TEST(cpu_raster, small_triangle_beside_a_nearer_strip)
{
    for (const float strip : { 0.0f, 8.0f })
    {
        const std::vector<vec3> corners = {
            { strip, 0.0f, 1.5f },        { strip, 64.0f, 1.5f }, { strip + 8.0f, 0.0f, 1.5f },
            { strip + 8.0f, 0.0f, 1.5f }, { strip, 64.0f, 1.5f }, { strip + 8.0f, 64.0f, 1.5f },
            { 4.0f, 9.0f, 2.0f },         { 8.0f, 23.0f, 2.0f },  { 12.0f, 9.0f, 2.0f },
        };
        const Visibility v = expect_as_reference("strip at " + std::to_string(strip), 64, 64, corners);
        ASSERT_TRUE(std::ranges::count(v.primitive, 2U) > 10);
    }
}

// Triangles 8000 pixels long that end inside the frame: their bounds in it are as small as a small
// triangle's, their edge functions are not. One at a time, so that none hides another.
TEST(cpu_raster, slivers_from_far_outside)
{
    size_t shown = 0;
    for (int i = 0; i < 12; ++i)
    {
        const float at = 4.0f + (4.0f * static_cast<float>(i));
        const std::string name = "sliver " + std::to_string(i);
        shown += shown_pixels(expect_as_reference(
            name + " along x", 64, 64, { { 6.0f, at, 2.0f }, { 5.0f, at + 15.0f, 3.0f }, { -8000.0f, at + 7.0f, 2.0f } }
        ));
        shown += shown_pixels(expect_as_reference(
            name + " along y", 64, 64,
            { { at, 14.0f, 2.0f }, { at + 7.5f, 13.0f, 3.0f }, { at + 3.0f, -8000.0f, 2.0f } }
        ));
    }
    ASSERT_TRUE(shown > 100);
}

// Corners on pixel centers put pixels exactly on every edge, which belong to a top or left edge only.
TEST(cpu_raster, small_triangle_edges_through_pixel_centers)
{
    const std::vector<vec3> corners = {
        { 4.5f, 4.5f, 2.0f },   { 4.5f, 10.5f, 2.0f },  { 10.5f, 4.5f, 2.0f },  // left, bottom right and top edges
        { 30.5f, 4.5f, 2.0f },  { 24.5f, 10.5f, 2.0f }, { 30.5f, 10.5f, 2.0f }, // top left, bottom and right edges
        { 44.5f, 4.5f, 2.0f },  { 41.5f, 7.5f, 2.0f },  { 47.5f, 7.5f, 2.0f },
        { 44.5f, 27.5f, 2.0f }, { 47.5f, 24.5f, 2.0f }, { 41.5f, 24.5f, 2.0f },
    };
    // The 15 centers inside a triangle with legs of 6 pixels, and 6 on each of two edges, or 5 on one.
    const Visibility v = expect_as_reference("corners on centers", 64, 64, corners);
    ASSERT_EQ(std::ranges::count(v.primitive, 1U), 15);
    ASSERT_TRUE(shown_pixels(v) > 40);
}

// A vector of pixels at a tile's last row and right edge, with nothing after the tile's planes.
TEST(cpu_raster, small_triangle_in_the_last_corner)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ primitive_of(
        { pixel_point(29.2f, 31.8f), pixel_point(31.9f, 31.9f), pixel_point(31.9f, 25.3f) }, { 0, 1, 2 }
    ) }));
    frame::FrameDesc f = pixel_frame();
    add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
    platform::ThreadPool pool(1);
    for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
    {
        render::cpu::FrontEnd front;
        front.run(f, &scene, PIXEL_FRAME, PIXEL_FRAME, *kernels, pool);
        GuardedArray<float> depth(std::vector<float>(render::cpu::TILE_PIXELS), Edge::End);
        const std::vector<uint32_t> ids(render::cpu::TILE_PIXELS);
        GuardedArray<uint32_t> instance(ids, Edge::End);
        GuardedArray<uint32_t> primitive(ids, Edge::End);
        kernels->raster_tile({ .chunks = front.chunks().data(),
                               .chunk_count = front.chunks().size(),
                               .depth = depth.data(),
                               .instance = instance.data(),
                               .primitive = primitive.data() });
        ASSERT_EQ(instance.data()[render::cpu::TILE_PIXELS - 1], 0U);
        ASSERT_EQ(instance.data()[render::cpu::TILE_PIXELS - 5], render::cpu::NO_GEOMETRY);
    }
}

// Blocks that reach past the frame, under small triangles that cross its right and bottom edges.
TEST(cpu_raster, frame_not_a_multiple_of_a_block)
{
    std::vector<vec3> corners;
    for (int i = 0; i < 40; ++i)
    {
        for (int j = 0; j < 40; ++j)
        {
            const float x = (1.7f * static_cast<float>(i)) - 3.0f;
            const float y = (1.6f * static_cast<float>(j)) - 5.0f;
            const float d = 2.0f + static_cast<float>(((i * 7) + (j * 11)) % 50);
            corners.insert(
                corners.end(), { { x, y, d }, { x + 7.0f, y + 5.3f, d + 1.0f }, { x + 2.2f, y + 14.0f, d } }
            );
        }
    }
    ASSERT_TRUE(shown_pixels(expect_as_reference("61x53", 61, 53, corners)) > 2000);
}

// Both windings of triangles whose doubled area passes int32 from legs of 181 pixels on.
TEST(cpu_front_end, culls_large_triangles_by_winding)
{
    for (int i = 1; i <= 24; ++i)
    {
        const float leg = 20.0f * static_cast<float>(i);
        const vec3 a{ 3.0f, 5.0f, 2.0f };
        const vec3 b{ 3.0f, 5.0f + leg, 2.0f };
        const vec3 c{ 3.0f + leg, 5.0f, 2.0f };
        const std::string name = "leg " + std::to_string(leg);
        ASSERT_TRUE(shown_pixels(expect_as_reference(name + ", front", 512, 512, { a, b, c }, true)) > 100);
        ASSERT_EQ(shown_pixels(expect_as_reference(name + ", back", 512, 512, { a, c, b }, true)), size_t{ 0 });
    }
}

// The wide transform loads whole vectors of positions, which an unmapped page may follow.
TEST(cpu_front_end, positions_end_at_a_page)
{
    for (uint32_t n = 3; n <= 40; ++n)
    {
        const GuardedArray<vec3> positions(std::vector<vec3>(n, vec3{ 0.1f, 0.2f, 0.3f }), Edge::End);
        std::vector<uint32_t> indices;
        for (uint32_t i = 0; i + 2 < n; ++i)
        {
            indices.insert(indices.end(), { i, i + 1, i + 2 });
        }
        for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
        {
            std::vector<int32_t> xy(2 * render::cpu::RING_VERTICES);
            std::vector<float> depth(render::cpu::RING_VERTICES);
            render::cpu::SetupJob job;
            job.positions = positions.data();
            job.vertex_count = n;
            job.indices = indices.data();
            for (size_t c = 0; c < 4; ++c)
            {
                job.clip_from_local.at(c * 5) = 1.0f;
            }
            job.end = indices.size() / 3;
            job.xy = xy.data();
            job.depth = depth.data();
            kernels->transform_triangles({ .width = 64, .height = 64, .tiles_x = 2 }, job);
            // Every vertex went through: 0.1 of the frame's half width right of its center.
            for (uint32_t i = 0; i < n; ++i)
            {
                ASSERT_EQ(xy.at(size_t{ 2 } * i), 9011);
                ASSERT_EQ(depth.at(i), 0.3f);
            }
        }
    }
}

// edges_of against the edge functions in exact arithmetic at pixel centers: inside is positive, or 0
// on a top or left edge. Corners on pixel centers, which the small steps give, put many on the edges.
TEST(cpu_front_end, edges_match_exact_arithmetic)
{
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same cases every run
    std::mt19937 random(7);
    for (const int32_t reach : { 4, 64, 2000, 32000 })
    {
        for (const int32_t step : { 128, 1 })
        {
            for (int n = 0; n < 200; ++n)
            {
                const int32_t limit = (reach * render::cpu::SUBPIXEL_ONE) / step;
                const auto pick = [&random, limit]
                { return static_cast<int32_t>(random() % static_cast<uint32_t>(2 * limit)) - limit; };
                render::cpu::PackedTriangle t{};
                for (size_t k = 0; k < 3; ++k)
                {
                    t.x[k] = pick() * step;
                    t.y[k] = pick() * step;
                }
                const render::cpu::TriangleEdges edges = render::cpu::edges_of(t);
                for (int p = 0; p < 32; ++p)
                {
                    const int32_t x = pick() * step / render::cpu::SUBPIXEL_ONE;
                    const int32_t y = pick() * step / render::cpu::SUBPIXEL_ONE;
                    for (size_t k = 0; k < 3; ++k)
                    {
                        const size_t to = (k + 1) % 3;
                        const int64_t dx = int64_t{ t.x[to] } - t.x[k];
                        const int64_t dy = int64_t{ t.y[to] } - t.y[k];
                        const int64_t cx = (int64_t{ x } * render::cpu::SUBPIXEL_ONE) + render::cpu::SUBPIXEL_HALF;
                        const int64_t cy = (int64_t{ y } * render::cpu::SUBPIXEL_ONE) + render::cpu::SUBPIXEL_HALF;
                        const int64_t exact = (dx * (cy - t.y[k])) - (dy * (cx - t.x[k]));
                        const bool top_left = dy < 0 || (dy == 0 && dx > 0);
                        const int64_t got =
                            edges.c.at(k) + (int64_t{ edges.a.at(k) } * x) + (int64_t{ edges.b.at(k) } * y);
                        ASSERT_EQ(got >= 0, exact > 0 || (exact == 0 && top_left));
                    }
                }
            }
        }
    }
}

TEST(cpu_front_end, threads_identical)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ sphere(SPHERE_RINGS, SPHERE_SEGMENTS) }));
    frame::FrameDesc f = frame_of(320, 200);
    add_draw(f, { .instances = { place({ 0.3f, -0.2f, -3.0f }) }, .nodes = { 0 } });
    add_draw(f, { .instances = { place({ -0.4f, 0.1f, -0.5f }) }, .nodes = { 1 }, .cull_back = true });
    const FrontCase c{ .name = "sphere", .scene = shared(std::move(scene)), .frame = f };
    for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
    {
        std::vector<Visibility> runs;
        for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
        {
            platform::ThreadPool pool(threads);
            runs.push_back(front_end(c, *kernels, pool));
        }
        ASSERT_TRUE(runs[0].same_as(runs[1]));
        ASSERT_TRUE(runs[0].same_as(runs[2]));
        ASSERT_TRUE(runs[0].compact > 0);
    }
}

namespace
{
    // `p` with vertex v renumbered to to[v], its streams moved along.
    prep::PreparedPrimitive renumbered(const prep::PreparedPrimitive &p, const std::vector<uint32_t> &to)
    {
        prep::PreparedPrimitive out = p;
        for (size_t v = 0; v < to.size(); ++v)
        {
            out.positions[to[v]] = p.positions[v];
            if (!p.normals.empty())
            {
                out.normals[to[v]] = p.normals[v];
            }
        }
        for (uint32_t &index : out.indices)
        {
            index = to[index];
        }
        return out;
    }

    // Vertex v of `p` at (v * 7919) % n: neighbors in a triangle land far apart.
    prep::PreparedPrimitive scattered(const prep::PreparedPrimitive &p)
    {
        const size_t n = p.positions.size();
        std::vector<uint32_t> to(n);
        for (size_t v = 0; v < n; ++v)
        {
            to[v] = static_cast<uint32_t>((v * 7919) % n);
        }
        return renumbered(p, to);
    }

    prep::PreparedPrimitive lit_sphere()
    {
        prep::PreparedPrimitive p = sphere(SPHERE_RINGS, SPHERE_SEGMENTS);
        p.normals = p.positions;
        return p;
    }

    frame::FrameDesc lit_frame(uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = frame_of(width, height);
        frame::Light light;
        light.type = frame::LightType::Directional;
        light.direction = normalize(vec3{ -0.4f, -0.7f, -0.6f });
        light.radiance = { 2.0f, 2.0f, 2.0f };
        f.lights.push_back(light);
        return f;
    }

    // A gray dielectric that the frames' light shades by the interpolated normals.
    void upload_lit(render::Backend &backend, prep::PreparedScene &scene)
    {
        prep::Material gray;
        gray.base_color = { 0.6f, 0.6f, 0.6f, 1.0f };
        gray.roughness = 0.6f;
        scene.materials.assign(1, gray);
        upload(backend, scene);
    }

    template <class Error> bool throws(render::Backend &backend, const frame::FrameDesc &f)
    {
        try
        {
            static_cast<void>(backend.render(f));
        }
        catch (const Error &)
        {
            return true;
        }
        return false;
    }
} // namespace

// Triangles whose vertex numbers spread wider than the front end keeps transformed between
// blocks (RING_VERTICES): a sphere with scattered vertex numbers, where every block of triangles
// spans them all, and one whose rows of triangles run out of order, jumping forward past the
// kept vertices and back below them.
TEST(cpu_front_end, wide_vertex_windows)
{
    const prep::PreparedPrimitive ball = sphere(SPHERE_RINGS, SPHERE_SEGMENTS);
    const size_t row = size_t{ SPHERE_SEGMENTS } * 6; // indices per row of quads
    const size_t jump = (render::cpu::RING_VERTICES / (SPHERE_SEGMENTS + 1)) + 2;
    std::vector<std::array<size_t, 2>> rows = {
        { 0, jump }, { 2 * jump, 3 * jump }, { jump, 2 * jump }, { 3 * jump, SPHERE_RINGS }
    };
    prep::PreparedPrimitive jumping = ball;
    jumping.indices.clear();
    for (const std::array<size_t, 2> &range : rows)
    {
        jumping.indices.insert(
            jumping.indices.end(), ball.indices.begin() + static_cast<ptrdiff_t>(range[0] * row),
            ball.indices.begin() + static_cast<ptrdiff_t>(range[1] * row)
        );
    }
    ASSERT_EQ(jumping.indices.size(), ball.indices.size());

    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ scattered(ball), std::move(jumping) }));
    const auto shared_scene = shared(std::move(scene));
    platform::ThreadPool pool(8);
    for (const uint32_t p : { 0U, 1U })
    {
        frame::FrameDesc f = frame_of(320, 200);
        add_draw(f, { .primitive = p, .instances = { place({ 0.3f, -0.2f, -3.0f }) }, .nodes = { 0 } });
        add_draw(f, { .primitive = p, .instances = { place({ -0.4f, 0.1f, -0.5f }) }, .nodes = { 1 } });
        const FrontCase c{ .name = "wide windows", .scene = shared_scene, .frame = f };
        for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
        {
            const Visibility actual = front_end(c, *kernels, pool);
            ASSERT_TRUE(actual.same_as(reference(c, *kernels, pool)));
            ASSERT_TRUE(actual.compact > 0);
        }
    }
}

// The transform kernel bounds a block's indices in float lanes when the primitive has at most 2^24
// vertices and in integer lanes otherwise. It reads no position past the one after the highest its
// triangles name, so a small primitive that claims more vertices takes the integer path, which must
// leave the same vertices and ring after every block.
TEST(cpu_front_end, wide_primitive_index_bounds)
{
    prep::PreparedPrimitive p = sphere(60, 120);
    const size_t vertices = p.positions.size();
    p.positions.emplace_back();
    mat4 local = mat4::identity();
    local.m[3][2] = -3.0f;
    const mat4 clip = perspective_reverse_z(YFOV, 1.6f, ZNEAR) * local;
    const render::cpu::FrontFrame frame{
        .width = 320, .height = 200, .tiles_x = 10, .guard_x = 52.2f, .guard_y = 82.9f
    };
    for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
    {
        std::array<render::cpu::SetupJob, 2> jobs;
        std::array<std::vector<int32_t>, 2> xys;
        std::array<std::vector<float>, 2> depths;
        for (size_t j = 0; j < 2; ++j)
        {
            xys.at(j).assign(2 * render::cpu::RING_VERTICES, 0);
            depths.at(j).assign(render::cpu::RING_VERTICES, 0.0f);
            render::cpu::SetupJob &job = jobs.at(j);
            job.positions = p.positions.data();
            job.vertex_count = j == 0 ? vertices : (size_t{ 1 } << 24) + 1;
            job.indices = p.indices.data();
            for (size_t c = 0; c < 4; ++c)
            {
                for (size_t r = 0; r < 4; ++r)
                {
                    job.clip_from_local.at((c * 4) + r) = clip.m[c][r];
                }
            }
            job.xy = xys.at(j).data();
            job.depth = depths.at(j).data();
        }
        const size_t triangles = p.indices.size() / 3;
        // Blocks of 1000 triangles leave a tail of 3000 mod 64 corners to the scalar bounds.
        for (size_t first = 0; first < triangles; first += 1000)
        {
            for (render::cpu::SetupJob &job : jobs)
            {
                job.first = first;
                job.end = std::min(triangles, first + 1000);
                kernels->transform_triangles(frame, job);
            }
            ASSERT_EQ(jobs[0].ring_first, jobs[1].ring_first);
            ASSERT_EQ(jobs[0].ring_last, jobs[1].ring_last);
            ASSERT_EQ(jobs[0].per_corner, jobs[1].per_corner);
            ASSERT_TRUE(xys[0] == xys[1]);
            ASSERT_TRUE(depths[0] == depths[1]);
        }
        ASSERT_EQ(jobs[0].ring_last + 1, vertices);
    }
}

// Prep numbers vertices in first-use order (src/prep/geometry.cpp); any other numbering of the
// same triangles must give the same bytes, on the CPU and on a GPU when there is one.
TEST(cpu_front_end, fetch_order_keeps_the_image)
{
    const prep::PreparedPrimitive ball = lit_sphere();
    std::vector<prep::PreparedScene> scenes(2);
    scenes[0].meshes.push_back(mesh_of({ ball }));
    scenes[1].meshes.push_back(mesh_of({ scattered(ball) }));
    frame::FrameDesc f = lit_frame(320, 200);
    add_draw(f, { .instances = { place({ 0.3f, -0.2f, -3.0f }) }, .nodes = { 0 } });
    add_draw(f, { .instances = { place({ -0.4f, 0.1f, -0.5f }) }, .nodes = { 1 }, .cull_back = true });

    platform::ThreadPool pool(8);
    std::vector<Targets> cpu;
    for (prep::PreparedScene &scene : scenes)
    {
        const std::unique_ptr<render::Backend> backend = cpu_backend(pool);
        upload_lit(*backend, scene);
        cpu.push_back(targets_of(*backend, f));
    }
    ASSERT_TRUE(cpu[0] == cpu[1]);

    const gpu_test::GpuBackend gpu;
    std::vector<Pixels> images;
    for (prep::PreparedScene &scene : scenes)
    {
        upload_lit(*gpu, scene);
        images.push_back(pixels_of(gpu->render(f)));
    }
    ASSERT_TRUE(images[0].rgba == images[1].rgba);
}

// Thousands of instances, as many one-instance draws and one draw of many: the per-instance work
// of the front end and of the shading tables runs on the pool.
TEST(cpu_visibility, many_instances_threads_identical)
{
    prep::PreparedPrimitive small = sphere(4, 8);
    small.normals = small.positions;
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ small }));
    frame::FrameDesc f = lit_frame(320, 200);
    constexpr uint32_t columns = 80;
    constexpr uint32_t rows = 50;
    std::vector<frame::InstanceTransform> shared_draw;
    for (uint32_t i = 0; i < columns * rows; ++i)
    {
        const uint32_t row = i / columns;
        const float x = (static_cast<float>(i % columns) - (columns / 2.0f)) * 0.1f;
        const float y = (static_cast<float>(row) - (rows / 2.0f)) * 0.1f;
        frame::InstanceTransform t = place({ x, y, -6.0f - (0.01f * static_cast<float>(i % 7)) });
        for (vec4 &r : t.rows)
        {
            r.x *= 0.06f;
            r.y *= 0.06f;
            r.z *= 0.06f;
        }
        if (i % 2 == 0)
        {
            add_draw(f, { .instances = { t }, .nodes = { i } });
        }
        else
        {
            shared_draw.push_back(t);
        }
    }
    std::vector<uint32_t> nodes(shared_draw.size());
    std::iota(nodes.begin(), nodes.end(), 0U);
    add_draw(f, { .instances = shared_draw, .nodes = nodes, .cull_back = true });

    std::vector<Targets> runs;
    for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload_lit(*cpu, scene);
        runs.push_back(targets_of(*cpu, f));
    }
    ASSERT_TRUE(runs[0] == runs[1]);
    ASSERT_TRUE(runs[0] == runs[2]);
    std::set<uint32_t> seen;
    for (size_t i = 0; i < runs[0].ids.size(); i += 2)
    {
        seen.insert(runs[0].ids[i]);
    }
    ASSERT_TRUE(seen.size() > (columns * rows) / 2);
}

// The shade tables build beside the front end, which reports the draws that name what the frame or
// scene lacks. Whatever the thread count, such a frame throws the front end's error ahead of the
// tables' own, and the next frame renders.
TEST(cpu_visibility, bad_draws_throw_at_any_thread_count)
{
    prep::PreparedScene scene = scene_of({ facing(3.0f) });
    frame::FrameDesc good = frame_of(32, 24);
    add_draw(good, { .instances = { place({}) }, .nodes = { 0 } });
    frame::FrameDesc bad_mesh = good;
    bad_mesh.draws[0].mesh = 4;
    frame::FrameDesc bad_primitive = good;
    bad_primitive.draws[0].primitive = 2;
    frame::FrameDesc bad_instances = good;
    bad_instances.draws[0].instance_count = 5;
    frame::FrameDesc bad_material = good;
    bad_material.draws[0].material = 8;
    // The material error belongs to the tables, the instance error to the front end.
    frame::FrameDesc both = bad_material;
    add_draw(both, { .instances = { place({}) }, .nodes = { 1 } });
    both.draws[1].instance_count = 2;

    for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene);
        ASSERT_TRUE(throws<std::out_of_range>(*cpu, bad_mesh));
        ASSERT_TRUE(throws<std::out_of_range>(*cpu, bad_primitive));
        ASSERT_TRUE(throws<std::invalid_argument>(*cpu, bad_instances));
        ASSERT_TRUE(throws<std::out_of_range>(*cpu, bad_material));
        ASSERT_TRUE(throws<std::invalid_argument>(*cpu, both));
        ASSERT_FALSE(cpu->id_at(16, 12).has_value());
        static_cast<void>(cpu->render(good));
        ASSERT_TRUE(cpu->id_at(16, 12).has_value());
    }
}

// The backend keeps no full-frame targets and draws a queried tile again from the front end's
// bins, so its answers must match a full-frame raster of the same bins at every pixel. Columns
// first, so consecutive queries change tiles, and a smaller second frame, so no tile of the first
// one answers for it.
TEST(cpu_visibility, queries_match_a_full_frame_raster)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ terrain(TERRAIN_CELLS) }));
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const render::cpu::Kernels &kernels = **render::cpu::select_kernels(render::CpuIsa::Best);
    for (const frame::FrameDesc &f : { terrain_frame(301, 197), terrain_frame(96, 64) })
    {
        const frame::View &view = f.view;
        render::cpu::FrontEnd front;
        front.run(f, &scene, view.output_width, view.output_height, kernels, pool);
        const Visibility full = draw_bins(front.chunks(), front.tiles_x(), front.tiles_y(), kernels.raster_tile);
        static_cast<void>(cpu->render(f));
        size_t covered = 0;
        for (uint32_t x = 0; x < view.output_width; ++x)
        {
            for (uint32_t y = 0; y < view.output_height; ++y)
            {
                const size_t tile =
                    (size_t{ y / render::cpu::TILE_SIZE } * front.tiles_x()) + (x / render::cpu::TILE_SIZE);
                const size_t at = (tile * render::cpu::TILE_PIXELS) +
                                  (size_t{ y % render::cpu::TILE_SIZE } * render::cpu::TILE_SIZE) +
                                  (x % render::cpu::TILE_SIZE);
                const std::optional<render::Hit> hit = cpu->id_at(x, y);
                const float distance = cpu->depth_at(x, y);
                if (full.instance[at] == render::cpu::NO_GEOMETRY)
                {
                    ASSERT_FALSE(hit.has_value());
                    ASSERT_TRUE(std::isinf(distance));
                    continue;
                }
                ++covered;
                ASSERT_TRUE(hit.has_value());
                ASSERT_EQ(hit->instance, full.instance[at]);
                ASSERT_EQ(hit->primitive, full.primitive[at]);
                ASSERT_EQ(hit->node, full.instance[at]);
                // depth_at's own arithmetic on the stored depth, the pixel center in NDC through
                // the inverse projection.
                const std::array<double, 4> ndc = { ((2.0 * (x + 0.5)) / view.output_width) - 1.0,
                                                    1.0 - ((2.0 * (y + 0.5)) / view.output_height),
                                                    static_cast<double>(full.depth[at]), 1.0 };
                std::array<double, 4> eye{};
                for (size_t r = 0; r < 4; ++r)
                {
                    for (size_t c = 0; c < 4; ++c)
                    {
                        eye.at(r) += static_cast<double>(view.inverse_projection.m[c][r]) * ndc.at(c);
                    }
                }
                const double ex = eye[0] / eye[3];
                const double ey = eye[1] / eye[3];
                const double ez = eye[2] / eye[3];
                const auto expected = static_cast<float>(std::sqrt((ex * ex) + (ey * ey) + (ez * ez)));
                ASSERT_EQ(std::bit_cast<uint32_t>(distance), std::bit_cast<uint32_t>(expected));
            }
        }
        ASSERT_TRUE(covered > (size_t{ view.output_width } * view.output_height) / 4);
    }
}

// Masked materials: squares whose texture holds a hard-edged disc in alpha, drawn as
// frame::DrawClass::Mask, so a pixel shows the square only inside the disc.
namespace
{
    constexpr double DISC_RADIUS = 0.35; // in texture coordinates, around (0.5, 0.5)

    // How far texture coordinates (u, v) lie inside the disc's edge, in texture coordinates.
    double disc_inside_by(double u, double v)
    {
        return DISC_RADIUS - std::hypot(u - 0.5, v - 0.5);
    }

    // The fraction of a `size` square image's texels whose centers lie inside the disc: the area
    // its alpha encodes.
    double disc_fraction(uint32_t size)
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
    prep::PreparedImage disc_image(uint32_t size, platform::ThreadPool &pool)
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
    prep::PreparedPrimitive textured_square(std::optional<std::array<float, 2>> alpha = std::nullopt)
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

    // The draws' emissive glow of upload(), masked by `texture`'s alpha, or by the factor alone
    // without one.
    prep::Material masked_glow(uint32_t texture, float cutoff = 0.5f)
    {
        prep::Material m;
        m.base_color = { 0.0f, 0.0f, 0.0f, 1.0f };
        m.emissive = { 0.5f, 0.5f, 0.5f };
        m.alpha_class = prep::AlphaClass::Mask;
        m.alpha_cutoff = cutoff;
        m.base_color_texture.texture = texture;
        m.opacity_source = texture != prep::NO_TEXTURE ? prep::OpacitySource::ColorAlpha : prep::OpacitySource::Factor;
        return m;
    }

    prep::Material opaque_glow()
    {
        prep::Material m;
        m.base_color = { 0.0f, 0.0f, 0.0f, 1.0f };
        m.emissive = { 0.5f, 0.5f, 0.5f };
        return m;
    }

    // Mesh 0 the textured square, texture 0 a `size` disc, material 0 masked by it and material 1
    // opaque.
    prep::PreparedScene disc_scene(uint32_t size, platform::ThreadPool &pool)
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of({ textured_square() }));
        scene.images.push_back(disc_image(size, pool));
        scene.samplers.emplace_back();
        scene.textures.push_back({ 0, 0 });
        scene.materials = { masked_glow(0), opaque_glow() };
        return scene;
    }

    // The square scaled to `half` pixels around pixel (cx, cy) of pixel_frame(), at distance
    // `distance`.
    frame::InstanceTransform square_at(float cx, float cy, float half, float distance = 1.0f)
    {
        const vec3 c = pixel_point(cx, cy);
        frame::InstanceTransform t;
        t.rows = { vec4{ half, 0.0f, 0.0f, c.x }, vec4{ 0.0f, half, 0.0f, c.y }, vec4{ 0.0f, 0.0f, 1.0f, -distance } };
        return t;
    }

    DrawSpec masked_draw(const frame::InstanceTransform &instance, uint32_t node, uint32_t material = 0)
    {
        return {
            .material = material, .instances = { instance }, .nodes = { node }, .draw_class = frame::DrawClass::Mask
        };
    }

    // The texture coordinates of pixel (x, y)'s center on a square_at(cx, cy, half).
    std::array<double, 2> square_uv(uint32_t x, uint32_t y, double cx, double cy, double half)
    {
        return { (x + 0.5 - (cx - half)) / (2.0 * half), 1.0 - ((y + 0.5 - (cy - half)) / (2.0 * half)) };
    }

    // Pixels of pixel_frame() inside the disc of a square_at(cx, cy, half) by more than `margin`
    // in texture coordinates show instance 0, and those outside it by more show nothing. Returns
    // how many pixels show it.
    size_t expect_disc(render::Backend &backend, double cx, double cy, double half, double margin)
    {
        size_t shown = 0;
        for (uint32_t y = 0; y < PIXEL_FRAME; ++y)
        {
            for (uint32_t x = 0; x < PIXEL_FRAME; ++x)
            {
                const auto [u, v] = square_uv(x, y, cx, cy, half);
                const double inside = disc_inside_by(u, v);
                const std::optional<render::Hit> hit = backend.id_at(x, y);
                shown += hit ? 1U : 0U;
                if (std::abs(inside) <= margin)
                {
                    continue;
                }
                if (hit.has_value() != (inside > 0.0))
                {
                    ASSERT_FAIL(
                        "pixel " + std::to_string(x) + "," + std::to_string(y) +
                        (inside > 0.0 ? " should show the disc" : " should be a hole")
                    );
                }
            }
        }
        return shown;
    }

    // Per pixel, the id that shows when the frames' draws are drawn together, from frames that
    // each show one of them: the nearest, by depth_at. Pixels where two lie closer than
    // `tie` are left out as NO_GEOMETRY + 1.
    std::vector<uint32_t> nearest_of(const std::vector<Targets> &alone, float tie)
    {
        std::vector<uint32_t> out(alone.front().depth.size(), 0xFFFFFFFFU);
        for (size_t i = 0; i < out.size(); ++i)
        {
            float best = std::numeric_limits<float>::infinity();
            for (const Targets &t : alone)
            {
                const float d = t.depth[i];
                if (std::isinf(d))
                {
                    continue;
                }
                if (std::abs(d - best) < tie)
                {
                    out[i] = 0xFFFFFFFFU - 1;
                }
                else if (d < best)
                {
                    best = d;
                    out[i] = t.ids[i * 2];
                }
            }
        }
        return out;
    }

    // A frame showing only draw `keep` of `f`: the others move behind the eye, which keeps their
    // instance numbers.
    frame::FrameDesc only(frame::FrameDesc f, size_t keep)
    {
        for (size_t d = 0; d < f.draws.size(); ++d)
        {
            if (d != keep)
            {
                f.instances[f.draws[d].first_instance].rows[2].w = 50.0f;
            }
        }
        return f;
    }

    // `f` drawn together shows at every pixel what its draws drawn alone predict.
    void expect_depth_order(render::Backend &backend, const frame::FrameDesc &f)
    {
        std::vector<Targets> alone;
        alone.reserve(f.draws.size());
        for (size_t d = 0; d < f.draws.size(); ++d)
        {
            alone.push_back(targets_of(backend, only(f, d)));
        }
        const std::vector<uint32_t> expected = nearest_of(alone, 1e-4f);
        const Targets together = targets_of(backend, f);
        for (size_t i = 0; i < expected.size(); ++i)
        {
            if (expected[i] != 0xFFFFFFFFU - 1 && together.ids[i * 2] != expected[i])
            {
                ASSERT_FAIL(
                    "pixel " + std::to_string(i % PIXEL_FRAME) + "," + std::to_string(i / PIXEL_FRAME) + " shows " +
                    std::to_string(together.ids[i * 2]) + " instead of " + std::to_string(expected[i])
                );
            }
        }
    }

    // The terrain with texture coordinates across it, so the disc masks it.
    prep::PreparedPrimitive textured_terrain(uint32_t cells)
    {
        prep::PreparedPrimitive p = terrain(cells);
        p.uvs.emplace_back();
        for (const vec3 &q : p.positions)
        {
            p.uvs[0].emplace_back((q.x + 1.0f) * 0.5f, (q.y + 1.0f) * 0.5f);
        }
        return p;
    }

    // terrain_frame()'s scene masked: the textured terrain, and materials 0 to 2 masked by a
    // disc.
    prep::PreparedScene masked_terrain_scene(platform::ThreadPool &pool)
    {
        prep::PreparedScene scene = disc_scene(64, pool);
        scene.meshes[0] = mesh_of({ textured_terrain(TERRAIN_CELLS) });
        scene.materials = { masked_glow(0), masked_glow(0), masked_glow(0) };
        return scene;
    }

    frame::FrameDesc masked_terrain_frame(uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = terrain_frame(width, height);
        for (frame::Draw &draw : f.draws)
        {
            draw.draw_class = frame::DrawClass::Mask;
        }
        return f;
    }
} // namespace

// Magnified four times: the mask follows the disc to within a texel.
TEST(cpu_masked, coverage)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene = disc_scene(16, pool);
    upload(*cpu, scene);
    frame::FrameDesc f = pixel_frame();
    add_draw(f, masked_draw(square_at(32.0f, 32.0f, 32.0f), 0));
    static_cast<void>(cpu->render(f));
    const size_t shown = expect_disc(*cpu, 32.0, 32.0, 32.0, 1.0 / 16.0);
    const double area = disc_fraction(16) * PIXEL_FRAME * PIXEL_FRAME;
    ASSERT_NEAR(static_cast<double>(shown), area, area * 0.03);
}

// Eight texels per pixel, so the samples read level 3: the coverage-preserving mips keep the
// disc's area, and the edge stays within a pixel's footprint.
TEST(cpu_masked, minified)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene = disc_scene(256, pool);
    upload(*cpu, scene);
    frame::FrameDesc f = pixel_frame();
    add_draw(f, masked_draw(square_at(32.0f, 32.0f, 16.0f), 0));
    static_cast<void>(cpu->render(f));
    const size_t shown = expect_disc(*cpu, 32.0, 32.0, 16.0, 1.0 / 32.0);
    const double area = disc_fraction(256) * 32.0 * 32.0;
    ASSERT_NEAR(static_cast<double>(shown), area, area * 0.05);
}

// A masked pixel that fails the test leaves depth and id as they were, whatever the order.
TEST(cpu_masked, depth_order)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene = disc_scene(32, pool);
    upload(*cpu, scene);
    const DrawSpec front_mask = masked_draw(square_at(32.0f, 32.0f, 30.0f, 1.0f), 0);
    const DrawSpec back_mask = masked_draw(square_at(32.0f, 32.0f, 30.0f, 2.0f), 0);
    const DrawSpec front_opaque = { .material = 1,
                                    .instances = { square_at(30.0f, 34.0f, 16.0f, 1.0f) },
                                    .nodes = { 1 } };
    const DrawSpec back_opaque = { .material = 1,
                                   .instances = { square_at(30.0f, 34.0f, 28.0f, 2.0f) },
                                   .nodes = { 1 } };
    frame::InstanceTransform left = square_at(26.0f, 30.0f, 24.0f, 1.5f);
    left.rows[2].x = 0.4f;
    frame::InstanceTransform right = square_at(38.0f, 34.0f, 24.0f, 1.5f);
    right.rows[2].x = -0.4f;

    const std::vector<std::vector<DrawSpec>> cases = {
        { back_opaque, front_mask },                     // holes show the opaque square
        { front_mask, back_opaque },                     // the same, the opaque square drawn second
        { back_mask, front_opaque },                     // the opaque square wins
        { front_opaque, back_mask },                     //
        { masked_draw(left, 0), masked_draw(right, 1) }, // crossing masks
    };
    for (const std::vector<DrawSpec> &draws : cases)
    {
        frame::FrameDesc f = pixel_frame();
        for (const DrawSpec &d : draws)
        {
            add_draw(f, d);
        }
        expect_depth_order(*cpu, f);
    }
}

// Opacity from the factor alone, from an opacity texture's channel and from vertex alpha, each
// crossing the cutoff.
TEST(cpu_masked, resolved_opacity)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ textured_square() }));
    scene.meshes.push_back(mesh_of({ textured_square(std::array<float, 2>{ 0.0f, 1.0f }) }));
    // Red rises with u, one texel per pixel; green holds the opposite.
    constexpr uint32_t size = PIXEL_FRAME;
    std::vector<uint8_t> top(size_t{ size } * size * 4, 255);
    for (uint32_t y = 0; y < size; ++y)
    {
        for (uint32_t x = 0; x < size; ++x)
        {
            const auto value = static_cast<uint8_t>(std::lround(255.0 * (x + 0.5) / size));
            top[((size_t{ y } * size) + x) * 4] = value;
            top[(((size_t{ y } * size) + x) * 4) + 1] = static_cast<uint8_t>(255 - value);
        }
    }
    prep::PreparedImage ramp;
    ramp.format = prep::TexelFormat::RGBA8;
    ramp.linear = true;
    prep::lay_out_levels(ramp, size, size, std::move(top));
    prep::generate_mips(ramp, {}, &pool);
    scene.images.push_back(std::move(ramp));
    scene.samplers.emplace_back();
    scene.textures.push_back({ 0, 0 });

    // Each material with the opacity it gives at u and the mesh it draws.
    struct Case
    {
        prep::Material material;
        uint32_t mesh;
        double (*opacity)(double u);
    };
    std::vector<Case> cases;
    for (const float factor : { 0.4f, 0.6f })
    {
        prep::Material m = masked_glow(prep::NO_TEXTURE);
        m.base_color.w = factor;
        cases.push_back({ m, 0, factor < 0.5f ? +[](double) { return 0.4; } : +[](double) { return 0.6; } });
    }
    for (const prep::Channel channel : { prep::Channel::R, prep::Channel::G })
    {
        prep::Material m = masked_glow(prep::NO_TEXTURE, 0.3f);
        m.opacity_source = prep::OpacitySource::OpacityTexture;
        m.opacity_texture.texture = 0;
        m.opacity_texture.channel = static_cast<uint32_t>(channel);
        cases.push_back({ m, 0, channel == prep::Channel::R ? +[](double u) { return u; } : +[](double u) {
                             return 1.0 - u;
                         } });
    }
    {
        prep::Material m = masked_glow(prep::NO_TEXTURE, 0.7f);
        cases.push_back({ m, 1, [](double u) { return u; } });
        m.base_color.w = 0.5f;
        m.alpha_cutoff = 0.2f;
        cases.push_back({ m, 1, [](double u) { return 0.5 * u; } });
    }
    for (const Case &c : cases)
    {
        scene.materials.push_back(c.material);
    }
    upload(*cpu, scene);

    for (uint32_t m = 0; m < cases.size(); ++m)
    {
        const Case &c = cases[m];
        frame::FrameDesc f = pixel_frame();
        add_draw(
            f, { .mesh = c.mesh,
                 .material = m,
                 .instances = { square_at(32.0f, 32.0f, 32.0f) },
                 .nodes = { 0 },
                 .draw_class = frame::DrawClass::Mask }
        );
        static_cast<void>(cpu->render(f));
        const auto cutoff = static_cast<double>(c.material.alpha_cutoff);
        size_t shown = 0;
        for (uint32_t y = 0; y < PIXEL_FRAME; ++y)
        {
            for (uint32_t x = 0; x < PIXEL_FRAME; ++x)
            {
                const double opacity = c.opacity((x + 0.5) / PIXEL_FRAME);
                const bool hit = cpu->id_at(x, y).has_value();
                shown += hit ? 1U : 0U;
                // Within a pixel of the crossing, the texel quantization may go either way.
                if (std::abs(opacity - cutoff) > 1.5 / PIXEL_FRAME && hit != (opacity >= cutoff))
                {
                    ASSERT_FAIL(
                        "material " + std::to_string(m) + " at pixel " + std::to_string(x) + "," + std::to_string(y)
                    );
                }
            }
        }
        ASSERT_TRUE(shown > 0 || c.opacity(1.0) < cutoff);
        ASSERT_TRUE(shown < size_t{ PIXEL_FRAME } * PIXEL_FRAME || c.opacity(0.0) >= cutoff);
    }
}

// Single-sided masked draws cull back faces, double-sided ones do not, and a mirrored instance
// flips which face is in front.
TEST(cpu_masked, culling)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene = disc_scene(32, pool);
    upload(*cpu, scene);
    // Turned half a turn about y: the back face shows, at the same place.
    frame::InstanceTransform turned = square_at(32.0f, 32.0f, 30.0f);
    turned.rows[0].x = -turned.rows[0].x;
    turned.rows[2].z = -1.0f;
    frame::InstanceTransform mirrored = square_at(32.0f, 32.0f, 30.0f);
    mirrored.rows[0].x = -mirrored.rows[0].x;

    const auto shows = [&](const frame::InstanceTransform &instance, bool cull_back, bool flip_winding)
    {
        frame::FrameDesc f = pixel_frame();
        DrawSpec d = masked_draw(instance, 0);
        d.cull_back = cull_back;
        d.flip_winding = flip_winding;
        add_draw(f, d);
        static_cast<void>(cpu->render(f));
        return expect_disc(*cpu, 32.0, 32.0, 30.0, 1.0 / 32.0) != 0;
    };
    ASSERT_TRUE(shows(square_at(32.0f, 32.0f, 30.0f), true, false));
    ASSERT_TRUE(shows(turned, false, false));
    ASSERT_TRUE(shows(mirrored, true, true));
    for (const auto &[instance, flip] : { std::pair{ turned, false }, std::pair{ mirrored, false } })
    {
        frame::FrameDesc f = pixel_frame();
        DrawSpec d = masked_draw(instance, 0);
        d.cull_back = true;
        d.flip_winding = flip;
        add_draw(f, d);
        static_cast<void>(cpu->render(f));
        for (uint32_t y = 0; y < PIXEL_FRAME; ++y)
        {
            for (uint32_t x = 0; x < PIXEL_FRAME; ++x)
            {
                ASSERT_FALSE(cpu->id_at(x, y).has_value());
            }
        }
    }
}

// Identical ids, depth and images at any thread count and at every level.
TEST(cpu_masked, deterministic)
{
    platform::ThreadPool loader(4);
    prep::PreparedScene scene = masked_terrain_scene(loader);
    const frame::FrameDesc f = masked_terrain_frame(301, 197);
    std::vector<Targets> runs;
    for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene);
        runs.push_back(targets_of(*cpu, f));
    }
    ASSERT_TRUE(runs[0] == runs[1]);
    ASSERT_TRUE(runs[0] == runs[2]);

    const std::unique_ptr<render::Backend> baseline = cpu_backend(loader, render::CpuIsa::Baseline);
    upload(*baseline, scene);
    const Targets low = targets_of(*baseline, f);
    ASSERT_TRUE(low == runs[0]);

    // The disc masks part of what the unmasked terrain covers, and the tied copy never shows.
    frame::FrameDesc opaque = terrain_frame(301, 197);
    const Targets unmasked = targets_of(*baseline, opaque);
    size_t covered = 0;
    size_t covered_unmasked = 0;
    for (size_t i = 0; i < runs[0].ids.size(); i += 2)
    {
        ASSERT_TRUE(runs[0].ids[i] != 1u);
        covered += runs[0].ids[i] != 0xFFFFFFFFU ? size_t{ 1 } : size_t{ 0 };
        covered_unmasked += unmasked.ids[i] != 0xFFFFFFFFU ? size_t{ 1 } : size_t{ 0 };
    }
    ASSERT_TRUE(covered > runs[0].ids.size() / 20);
    ASSERT_TRUE(covered * 10 < covered_unmasked * 9);
}

// Masked triangles mostly below a pixel, so compact records carry them: the raster keeps the same
// pixels as when the reference front end sets every triangle up in full.
TEST(cpu_masked, compact_records)
{
    platform::ThreadPool pool(8);
    prep::PreparedScene scene = disc_scene(64, pool);
    scene.meshes[0] = mesh_of({ textured_terrain(TERRAIN_CELLS) });
    render::cpu::ShadeScene shade;
    platform::Progress progress;
    shade.upload(scene, std::numeric_limits<uint64_t>::max(), pool, progress);
    for (const bool orthographic : { false, true })
    {
        frame::FrameDesc f = frame_of(48, 40, orthographic);
        add_draw(f, masked_draw(place({ 0.0f, 0.0f, -2.2f }), 0));
        add_draw(f, masked_draw(place({ 0.1f, 0.05f, -2.2f }), 1));
        render::cpu::FrameTables tables;
        const render::cpu::FrameInputs frame_shade = tables.build(f, &scene, shade, render::Background{}, pool);
        // The reference sets up opaque draws only; its entries get the masked flag here.
        frame::FrameDesc opaque = f;
        for (frame::Draw &draw : opaque.draws)
        {
            draw.draw_class = frame::DrawClass::Opaque;
        }
        const frame::View &view = f.view;
        for (const render::cpu::Kernels *kernels : render::cpu::available_kernels())
        {
            render::cpu::FrontEnd front;
            front.run(f, &scene, view.output_width, view.output_height, *kernels, pool);
            const Visibility actual =
                draw_bins(front.chunks(), front.tiles_x(), front.tiles_y(), kernels->raster_tile, &frame_shade);

            render::cpu::reference::FrontEnd ref;
            ref.run(opaque, &scene, view.output_width, view.output_height, pool);
            const size_t tiles = size_t{ ref.tiles_x() } * ref.tiles_y();
            std::vector<std::vector<uint32_t>> entries;
            std::vector<render::cpu::BinChunk> chunks = ref.chunks();
            for (render::cpu::BinChunk &chunk : chunks)
            {
                std::vector<uint32_t> &e = entries.emplace_back(chunk.entries, chunk.entries + chunk.tile_start[tiles]);
                for (uint32_t &entry : e)
                {
                    entry |= render::cpu::MASKED_ENTRY;
                }
                chunk.entries = e.data();
            }
            const Visibility expected =
                draw_bins(chunks, ref.tiles_x(), ref.tiles_y(), kernels->raster_tile, &frame_shade);
            ASSERT_TRUE(actual.same_as(expected));
            ASSERT_TRUE(actual.compact * 2 > actual.entries);

            const Visibility unmasked = draw_bins(ref.chunks(), ref.tiles_x(), ref.tiles_y(), kernels->raster_tile);
            const auto shown = [](const Visibility &v)
            { return std::ranges::count_if(v.instance, [](uint32_t i) { return i != render::cpu::NO_GEOMETRY; }); };
            ASSERT_TRUE(shown(actual) > 100);
            ASSERT_TRUE(shown(actual) * 10 < shown(unmasked) * 9);
        }
    }
}

// Coverage of the masked disc within an edge pixel of the GPU backend's, seen in perspective.
TEST(cpu_masked, gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene = disc_scene(64, pool);
    upload(*gpu, scene);
    upload(*cpu, scene);
    constexpr uint32_t width = 160;
    constexpr uint32_t height = 120;
    frame::FrameDesc f = frame_of(width, height);
    frame::InstanceTransform tilted;
    tilted.rows = { vec4{ 0.9f, 0.0f, 0.3f, 0.1f }, vec4{ 0.0f, 0.8f, -0.4f, 0.0f }, vec4{ -0.3f, 0.4f, 0.8f, -2.4f } };
    add_draw(f, masked_draw(tilted, 0));
    static_cast<void>(cpu->render(f));
    static_cast<void>(gpu->render(f));
    const auto covered = [&](int64_t x, int64_t y)
    {
        return x >= 0 && y >= 0 && x < width && y < height &&
               cpu->id_at(static_cast<uint32_t>(x), static_cast<uint32_t>(y)).has_value();
    };
    // GPU id_at reads back one pixel per call, so a grid keeps the test fast.
    constexpr uint32_t step = 3;
    size_t shown = 0;
    for (uint32_t y = 1; y < height; y += step)
    {
        for (uint32_t x = 1; x < width; x += step)
        {
            const bool on_cpu = covered(x, y);
            shown += on_cpu ? 1U : 0U;
            if (on_cpu == gpu->id_at(x, y).has_value())
            {
                continue;
            }
            bool edge = false;
            for (int64_t dy = -1; dy <= 1; ++dy)
            {
                for (int64_t dx = -1; dx <= 1; ++dx)
                {
                    edge = edge || covered(int64_t{ x } + dx, int64_t{ y } + dy) != on_cpu;
                }
            }
            if (!edge)
            {
                ASSERT_FAIL("pixel " + std::to_string(x) + "," + std::to_string(y) + " differs off the mask's edge");
            }
        }
    }
    ASSERT_TRUE(shown > 100);
}
