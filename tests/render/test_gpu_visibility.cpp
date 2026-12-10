#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/gpu/vulkan/vk.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/render/gpu_test.h"

#include <array>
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

namespace
{
    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;
    // Linear 0.5 through the sRGB encode: the color of covered pixels, whose materials only emit
    // 0.5 and are drawn without a tone mapper, no lights and no environment.
    constexpr std::array<uint8_t, 4> STAND_IN = { 188, 188, 188, 255 };
    // The draws here name materials up to this index.
    constexpr size_t MATERIALS = 6;
    // A pixel center this close to an edge, in pixels, may go either way.
    constexpr double EDGE_MARGIN = 0.01;

    using Pixel = std::array<uint8_t, 4>;
    using Triangle = std::array<vec3, 3>;

    // A scene whose materials all show as STAND_IN.
    prep::PreparedScene emissive_scene()
    {
        prep::PreparedScene scene;
        prep::Material emissive;
        emissive.base_color = { 0.0f, 0.0f, 0.0f, 1.0f };
        emissive.emissive = { 0.5f, 0.5f, 0.5f };
        scene.materials.assign(MATERIALS, emissive);
        return scene;
    }

    prep::PreparedPrimitive primitive_of(std::vector<vec3> positions, std::vector<uint32_t> indices)
    {
        prep::PreparedPrimitive p;
        p.positions = std::move(positions);
        p.indices = std::move(indices);
        return p;
    }

    // One primitive per triangle-list mesh.
    prep::PreparedMesh mesh_of(std::vector<prep::PreparedPrimitive> primitives, scene::dvec3 origin = {})
    {
        prep::PreparedMesh mesh;
        mesh.primitives = std::move(primitives);
        mesh.origin = origin;
        return mesh;
    }

    void upload(render::Backend &backend, const prep::PreparedScene &scene)
    {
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

    // The eye at the origin looking down -Z, with a solid blue background.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, bool orthographic = false)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.background_colors = { vec3{ 0.2f, 0.4f, 0.8f }, vec3{ 0.0f, 0.0f, 0.0f } };
        frame::View &v = f.view;
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        v.projection = orthographic ? orthographic_reverse_z(2.0f, aspect, ZNEAR, 100.0f)
                                    : perspective_reverse_z(YFOV, aspect, ZNEAR);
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
} // namespace

TEST(gpu_visibility, one_triangle)
{
    const gpu_test::GpuBackend gpu;
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 48;
    const Triangle tri = facing(3.0f);
    prep::PreparedScene scene = emissive_scene();
    scene.meshes.push_back(mesh_of({ primitive_of({ tri.begin(), tri.end() }, { 0, 1, 2 }) }));
    upload(*gpu, scene);
    const Pixel background = background_pixel(*gpu, width, height);

    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, { .mesh = 0, .primitive = 0, .material = 3, .instances = { place({}) }, .nodes = { 7 } });
    const Pixels image = pixels_of(gpu->render(f));
    ASSERT_TRUE(expect_coverage(image, f.view, tri, background) > 100);

    expect_hit(
        gpu->id_at(width / 2, height / 2), { .draw = 0, .instance = 0, .primitive = 0, .node = 7, .material = 3 }
    );
    ASSERT_FALSE(gpu->id_at(0, 0).has_value());
    ASSERT_FALSE(gpu->id_at(width - 1, height - 1).has_value());
    ASSERT_FALSE(gpu->id_at(width, 0).has_value());
    ASSERT_FALSE(gpu->id_at(0, height).has_value());
    ASSERT_TRUE(std::isinf(gpu->depth_at(0, 0)));

    // An upload leaves nothing of the frame before it to query.
    upload(*gpu, scene);
    ASSERT_FALSE(gpu->id_at(width / 2, height / 2).has_value());
    ASSERT_TRUE(std::isinf(gpu->depth_at(width / 2, height / 2)));
}

TEST(gpu_visibility, depth)
{
    const gpu_test::GpuBackend gpu;
    constexpr uint32_t width = 40;
    constexpr uint32_t height = 30;
    constexpr float distance = 5.0f;
    // A quad well past the view at z = -distance.
    constexpr float half = 50.0f;
    prep::PreparedScene scene = emissive_scene();
    scene.meshes.push_back(mesh_of({ primitive_of(
        { vec3{ -half, -half, -distance }, vec3{ half, -half, -distance }, vec3{ half, half, -distance },
          vec3{ -half, half, -distance } },
        { 0, 1, 2, 0, 2, 3 }
    ) }));
    upload(*gpu, scene);
    const std::array<std::array<uint32_t, 2>, 5> probes = {
        { { 0, 0 }, { width - 1, 0 }, { width / 2, height / 2 }, { 3, height - 1 }, { width - 1, height - 1 } }
    };
    for (const bool orthographic : { false, true })
    {
        frame::FrameDesc f = frame_of(width, height, orthographic);
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
        (void)gpu->render(f);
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
            ASSERT_NEAR(gpu->depth_at(p[0], p[1]), expected, expected * 1e-4);
        }
    }
}

TEST(gpu_visibility, nearest_wins)
{
    const gpu_test::GpuBackend gpu;
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 32;
    // The far triangle comes first in the index list and the near one second, then the reverse
    // in a second primitive, so submission order cannot decide.
    const Triangle near = facing(2.0f);
    const Triangle far = facing(4.0f, 3.0f);
    std::vector<vec3> positions(far.begin(), far.end());
    positions.insert(positions.end(), near.begin(), near.end());
    prep::PreparedScene scene = emissive_scene();
    scene.meshes.push_back(mesh_of({ primitive_of(positions, { 0, 1, 2, 3, 4, 5 }),
                                     primitive_of(positions, { 3, 4, 5, 0, 1, 2 }) }));
    upload(*gpu, scene);
    for (uint32_t p = 0; p < 2; ++p)
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, { .primitive = p, .instances = { place({}) }, .nodes = { 0 } });
        (void)gpu->render(f);
        const std::optional<render::Hit> hit = gpu->id_at(width / 2, height / 2);
        ASSERT_TRUE(hit.has_value());
        ASSERT_EQ(hit->primitive, p == 0 ? 1u : 0u);
        ASSERT_NEAR(gpu->depth_at(width / 2, height / 2), 2.0, 2.0 * 1e-2);
    }
}

TEST(gpu_visibility, culling)
{
    const gpu_test::GpuBackend gpu;
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 32;
    const Triangle front = facing(3.0f);
    const Triangle back = { front[0], front[2], front[1] };
    prep::PreparedScene scene = emissive_scene();
    scene.meshes.push_back(mesh_of({ primitive_of({ back.begin(), back.end() }, { 0, 1, 2 }) }));
    upload(*gpu, scene);
    const Pixel background = background_pixel(*gpu, width, height);
    for (const bool cull : { true, false })
    {
        frame::FrameDesc f = frame_of(width, height);
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 }, .cull_back = cull });
        const Pixels image = pixels_of(gpu->render(f));
        ASSERT_EQ(gpu->id_at(width / 2, height / 2).has_value(), !cull);
        ASSERT_TRUE(image.at(width / 2, height / 2) == (cull ? background : STAND_IN));
    }
}

TEST(gpu_visibility, mirrored_instance)
{
    const gpu_test::GpuBackend gpu;
    constexpr uint32_t width = 32;
    constexpr uint32_t height = 32;
    // Primitive 0 faces the camera in its own space and primitive 1 faces away. Mirrored in x,
    // both turn around on screen, and flip_winding turns them back.
    const Triangle front = facing(3.0f);
    const Triangle back = { front[0], front[2], front[1] };
    prep::PreparedScene scene = emissive_scene();
    scene.meshes.push_back(mesh_of({ primitive_of({ front.begin(), front.end() }, { 0, 1, 2 }),
                                     primitive_of({ back.begin(), back.end() }, { 0, 1, 2 }) }));
    upload(*gpu, scene);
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
        (void)gpu->render(f);
        ASSERT_EQ(gpu->id_at(width / 2, height / 2).has_value(), p == 0);
    }
}

TEST(gpu_visibility, instancing)
{
    const gpu_test::GpuBackend gpu;
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 32;
    const Triangle tri = facing(4.0f, 0.6f);
    prep::PreparedScene scene = emissive_scene();
    scene.meshes.push_back(mesh_of({ primitive_of({ tri.begin(), tri.end() }, { 0, 1, 2 }) }));
    scene.meshes.push_back(mesh_of({ primitive_of({ tri.begin(), tri.end() }, { 0, 1, 2 }) }));
    upload(*gpu, scene);

    frame::FrameDesc f = frame_of(width, height);
    // Draw 0 holds instance 0, off screen above; draw 1 instances 1 to 3, left to right.
    add_draw(f, { .mesh = 1, .material = 5, .instances = { place({ 0.0f, 100.0f, 0.0f }) }, .nodes = { 11 } });
    add_draw(
        f, { .mesh = 0,
             .material = 2,
             .instances = { place({ -2.5f, 0.0f, 0.0f }), place({}), place({ 2.5f, 0.0f, 0.0f }) },
             .nodes = { 20, 21, 22 } }
    );
    (void)gpu->render(f);
    for (uint32_t i = 0; i < 3; ++i)
    {
        const vec3 centroid = { (static_cast<float>(i) - 1.0f) * 2.5f, -0.6f / 3.0f, -4.0f };
        const std::array<double, 2> p = to_pixel(f.view, centroid);
        expect_hit(
            gpu->id_at(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1])),
            { .draw = 1, .instance = i + 1, .primitive = 0, .node = 20 + i, .material = 2 }
        );
    }
    ASSERT_FALSE(gpu->id_at(2, 2).has_value());
}

TEST(gpu_visibility, many_primitives)
{
    const gpu_test::GpuBackend gpu;
    constexpr uint32_t width = 96;
    constexpr uint32_t height = 48;
    // Positions are relative to their mesh's origin, and the instance transform already
    // includes it: placing the origin again would move the triangles off screen.
    const scene::dvec3 far_origin = { 1000.0, -500.0, 250.0 };
    prep::PreparedScene scene = emissive_scene();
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
    upload(*gpu, scene);

    frame::FrameDesc f = frame_of(width, height);
    add_draw(f, { .mesh = 0, .instances = { place({ -2.0f, 0.0f, -5.0f }) }, .nodes = { 1 } });
    add_draw(f, { .mesh = 1, .primitive = 0, .instances = { place({ 0.0f, 1.0f, -5.0f }) }, .nodes = { 2 } });
    add_draw(f, { .mesh = 1, .primitive = 1, .instances = { place({ 1.5f, -1.0f, -5.0f }) }, .nodes = { 3 } });
    (void)gpu->render(f);

    const auto hit_at = [&](float x, float y)
    {
        const std::array<double, 2> p = to_pixel(f.view, vec3{ x, y, -5.0f });
        return gpu->id_at(static_cast<uint32_t>(p[0]), static_cast<uint32_t>(p[1]));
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

TEST(gpu_visibility, empty_frame)
{
    const gpu_test::GpuBackend gpu;
    constexpr uint32_t width = 24;
    constexpr uint32_t height = 16;
    const Triangle tri = facing(2.0f, 4.0f);
    prep::PreparedScene scene = emissive_scene();
    scene.meshes.push_back(mesh_of({ primitive_of({ tri.begin(), tri.end() }, { 0, 1, 2 }) }));
    // Empty before any scene, and after a frame that covered pixels.
    for (const bool covered_before : { false, true })
    {
        if (covered_before)
        {
            upload(*gpu, scene);
            frame::FrameDesc f = frame_of(width, height);
            add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
            (void)gpu->render(f);
            ASSERT_TRUE(gpu->id_at(width / 2, height / 2).has_value());
        }
        const Pixels image = pixels_of(gpu->render(frame_of(width, height)));
        const Pixel first = image.at(0, 0);
        ASSERT_TRUE(first != STAND_IN);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                ASSERT_TRUE(image.at(x, y) == first);
            }
        }
        ASSERT_FALSE(gpu->id_at(width / 2, height / 2).has_value());
        ASSERT_TRUE(std::isinf(gpu->depth_at(width / 2, height / 2)));
    }
}

TEST(gpu_visibility, resize)
{
    const gpu_test::GpuBackend gpu;
    const Triangle tri = facing(3.0f);
    prep::PreparedScene scene = emissive_scene();
    scene.meshes.push_back(mesh_of({ primitive_of({ tri.begin(), tri.end() }, { 0, 1, 2 }) }));
    upload(*gpu, scene);
    // Odd sizes, so a frame smaller than the targets is no simple fraction of them.
    for (const std::array<uint32_t, 2> size : { std::array<uint32_t, 2>{ 37, 23 }, std::array<uint32_t, 2>{ 211, 163 },
                                                std::array<uint32_t, 2>{ 37, 23 }, std::array<uint32_t, 2>{ 59, 101 } })
    {
        const Pixel background = background_pixel(*gpu, size[0], size[1]);
        frame::FrameDesc f = frame_of(size[0], size[1]);
        add_draw(f, { .instances = { place({}) }, .nodes = { 0 } });
        const Pixels image = pixels_of(gpu->render(f));
        ASSERT_EQ(image.width, size[0]);
        ASSERT_EQ(image.height, size[1]);
        ASSERT_TRUE(expect_coverage(image, f.view, tri, background) > 10);
        ASSERT_TRUE(gpu->id_at(size[0] / 2, size[1] / 2).has_value());
        ASSERT_FALSE(gpu->id_at(0, 0).has_value());
        // The sizes are odd, so the center pixel's ray points straight ahead.
        ASSERT_NEAR(gpu->depth_at(size[0] / 2, size[1] / 2), 3.0, 3e-4);
    }
}

// Targets keep their largest size, so a frame drawn after a larger one goes into their corner.
// Its pixels must not depend on that history.
TEST(gpu_visibility, image_does_not_depend_on_earlier_sizes)
{
    const Triangle tri = facing(3.0f, 1.3f);
    prep::PreparedScene scene = emissive_scene();
    scene.meshes.push_back(mesh_of({ primitive_of({ tri.begin(), tri.end() }, { 0, 1, 2 }) }));
    frame::FrameDesc small = frame_of(37, 23);
    add_draw(small, { .instances = { place({}) }, .nodes = { 0 } });
    frame::FrameDesc large = frame_of(211, 163);
    add_draw(large, { .instances = { place({}) }, .nodes = { 0 } });

    const gpu_test::GpuBackend fresh;
    upload(*fresh, scene);
    const Pixels first = pixels_of(fresh->render(small));

    const gpu_test::GpuBackend grown;
    upload(*grown, scene);
    static_cast<void>(grown->render(large));
    const Pixels after = pixels_of(grown->render(small));
    ASSERT_TRUE(first.rgba == after.rgba);
}

// The backend API has no invalid use that provokes a validation message, so the test submits one
// into the shared instance, whose messengers hear every message (src/render/gpu/vulkan/instance.h).
// The backend's messenger must pass it to the helper, which then fails the test.
TEST(gpu_visibility, validation_messages_fail_backend_tests)
{
    bool failed = false;
    try
    {
        const gpu_test::GpuBackend gpu;
        (void)gpu->render(frame_of(8, 8));
        if (vkSubmitDebugUtilsMessageEXT == nullptr)
        {
            SKIP("the Vulkan loader has no VK_EXT_debug_utils");
        }
        const VkDebugUtilsMessengerCallbackDataEXT data{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
            .pMessage = "submitted by gpu_visibility.validation_messages_fail_backend_tests",
        };
        // The backend's device was the last to load volk, with its instance.
        vkSubmitDebugUtilsMessageEXT(
            volkGetLoadedInstance(), VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT, &data
        );
    }
    catch (const testing::AssertionError &)
    {
        failed = true;
    }
    ASSERT_TRUE(failed);
}
