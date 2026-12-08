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
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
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

    std::unique_ptr<render::Backend> gpu_backend()
    {
        render::GpuOptions options;
        const char *selector = std::getenv("RASTERMINAL_GPU_DEVICE"); // NOLINT(concurrency-mt-unsafe)
        options.device = selector != nullptr ? selector : "0";
        platform::Expected<std::unique_ptr<render::Backend>, render::FallbackReason> made =
            render::create_gpu_backend(options);
        if (!made)
        {
            const char *require = std::getenv("RASTERMINAL_REQUIRE_GPU"); // NOLINT(concurrency-mt-unsafe)
            const std::string reason = "no GPU backend: " + made.error().message;
            if (require != nullptr && std::string_view(require) == "1")
            {
                ASSERT_FAIL(reason);
            }
            SKIP(reason);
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

    // Camera space for pixel coordinates (x right, y down) in pixel_frame(), at distance 1.
    vec3 pixel_point(float x, float y)
    {
        constexpr float half = PIXEL_FRAME / 2.0f;
        return { x - half, half - y, -1.0f };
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
        for (uint32_t y = 0; y < t.image.height; ++y)
        {
            for (uint32_t x = 0; x < t.image.width; ++x)
            {
                const std::optional<render::Hit> hit = backend.id_at(x, y);
                t.ids.push_back(hit ? hit->instance : 0xFFFFFFFFU);
                t.ids.push_back(hit ? hit->primitive : 0xFFFFFFFFU);
                t.depth.push_back(backend.depth_at(x, y));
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

// Coverage is fixed point, so every level finds the same ids; depth may differ in the last bits.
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
    ASSERT_TRUE(low.image.rgba == high.image.rgba);
    ASSERT_TRUE(low.ids == high.ids);
    for (size_t i = 0; i < low.depth.size(); ++i)
    {
        if (std::isinf(low.depth[i]))
        {
            ASSERT_TRUE(std::isinf(high.depth[i]));
            continue;
        }
        ASSERT_NEAR(high.depth[i], low.depth[i], static_cast<double>(std::abs(low.depth[i])) * 1e-6);
    }
}

TEST(cpu_visibility, gpu_agreement)
{
    const std::unique_ptr<render::Backend> gpu = gpu_backend();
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

    // The ids on a grid of pixel centers: equal except where a triangle edge passes a center,
    // whose coverage may differ (PLAN 5.13). GPU id_at reads back one pixel per call, so a grid
    // keeps the test fast.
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
