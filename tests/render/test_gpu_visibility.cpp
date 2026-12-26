#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/gpu/vulkan/vk.h"
#include "src/scene/types.h"
#include "tests/render/gpu_test.h"
#include "tests/render/render_test.h"
#include "tests/render/visibility_cases.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using render_test::upload;
    using visibility_cases::add_draw;
    using visibility_cases::background_pixel;
    using visibility_cases::disc_fraction;
    using visibility_cases::disc_image;
    using visibility_cases::disc_inside_by;
    using visibility_cases::DrawSpec;
    using visibility_cases::expect_coverage;
    using visibility_cases::expect_hit;
    using visibility_cases::facing;
    using visibility_cases::frame_of;
    using visibility_cases::masked_draw;
    using visibility_cases::mesh_of;
    using visibility_cases::Pixel;
    using visibility_cases::pixel_frame;
    using visibility_cases::PIXEL_FRAME;
    using visibility_cases::Pixels;
    using visibility_cases::pixels_of;
    using visibility_cases::place;
    using visibility_cases::primitive_of;
    using visibility_cases::square_at;
    using visibility_cases::STAND_IN;
    using visibility_cases::textured_square;
    using visibility_cases::to_pixel;
    using visibility_cases::Triangle;

    // The draws here name materials up to this index.
    constexpr size_t MATERIALS = 6;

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
        // An earlier test in the process may have loaded volk, but a Metal backend hears no
        // Vulkan messages.
        if (gpu->info().device.ends_with("(Metal)"))
        {
            SKIP("a Metal backend has no messenger");
        }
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

// Checks that a pass ran hold only where frames name their passes (gpu_test::names_passes), so a
// device with timestamps must name them, and one without must not claim to.
TEST(gpu_visibility, frames_name_their_passes_where_the_device_has_timestamps)
{
    bool timestamps = false;
    {
        const gpu_test::Gpu device;
        timestamps = device->info().timestamps;
    }
    const gpu_test::GpuBackend gpu;
    (void)gpu->render(frame_of(8, 8));
    ASSERT_EQ(gpu_test::names_passes(*gpu), timestamps);
}

// Masked materials: squares whose texture holds a hard-edged disc in alpha, drawn as
// frame::DrawClass::Mask, so a pixel shows the square only inside the disc. The cases follow
// cpu_masked in tests/render/test_cpu_visibility.cpp, but read coverage from the image: GPU id_at
// reads back one pixel per call.
namespace
{
    // A `size` square RGBA8 image whose red rises with u, one step per texel, and whose green
    // holds the opposite.
    prep::PreparedImage ramp_image(uint32_t size, platform::ThreadPool &pool)
    {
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
        ramp.srgb = true;
        ramp.linear = true;
        prep::lay_out_levels(ramp, size, size, std::move(top));
        prep::generate_mips(ramp, {}, &pool);
        return ramp;
    }

    // A black dielectric emitting linear `emission`.
    prep::Material glow(float emission)
    {
        prep::Material m;
        m.base_color = { 0.0f, 0.0f, 0.0f, 1.0f };
        m.emissive = { emission, emission, emission };
        return m;
    }

    // The STAND_IN glow masked by `texture`'s alpha, or by the factor alone without one.
    prep::Material masked_glow(uint32_t texture, float cutoff = 0.5f)
    {
        prep::Material m = glow(0.5f);
        m.alpha_class = prep::AlphaClass::Mask;
        m.alpha_cutoff = cutoff;
        m.base_color_texture.texture = texture;
        m.opacity_source = texture != prep::NO_TEXTURE ? prep::OpacitySource::ColorAlpha : prep::OpacitySource::Factor;
        return m;
    }

    // Mesh 0 the textured square, texture 0 a `size` disc, material 0 masked by it and material 1
    // an opaque glow dimmer than STAND_IN.
    prep::PreparedScene disc_scene(uint32_t size, platform::ThreadPool &pool)
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(mesh_of({ textured_square() }));
        scene.images.push_back(disc_image(size, pool));
        scene.samplers.emplace_back();
        scene.textures.push_back({ 0, 0 });
        scene.materials = { masked_glow(0), glow(0.1f) };
        return scene;
    }

    // Where a test's disc lies: on a square_at(cx, cy, half), with pixels closer to its edge than
    // `margin` in texture coordinates left out.
    struct Disc
    {
        double cx = 0.0;
        double cy = 0.0;
        double half = 0.0;
        double margin = 0.0;
    };

    // Pixels inside the disc show STAND_IN and those outside it `behind`'s pixel, except where
    // `front` is given and shows more than `behind`. Returns how many pixels show STAND_IN.
    size_t expect_disc(const Pixels &image, const Disc &disc, const Pixels &behind, const Pixels *front = nullptr)
    {
        size_t shown = 0;
        for (uint32_t y = 0; y < image.height; ++y)
        {
            for (uint32_t x = 0; x < image.width; ++x)
            {
                const Pixel got = image.at(x, y);
                shown += got == STAND_IN ? 1U : 0U;
                if (front != nullptr && front->at(x, y) != behind.at(x, y))
                {
                    if (got != front->at(x, y))
                    {
                        ASSERT_FAIL("pixel " + std::to_string(x) + "," + std::to_string(y) + " should show the front");
                    }
                    continue;
                }
                const double u = (x + 0.5 - (disc.cx - disc.half)) / (2.0 * disc.half);
                const double v = 1.0 - ((y + 0.5 - (disc.cy - disc.half)) / (2.0 * disc.half));
                const double inside = disc_inside_by(u, v);
                if (std::abs(inside) <= disc.margin)
                {
                    continue;
                }
                if (got != (inside > 0.0 ? STAND_IN : behind.at(x, y)))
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
} // namespace

// Magnified four times: the mask follows the disc to within a texel.
TEST(gpu_masked, coverage)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    upload(*gpu, disc_scene(16, pool));
    const Pixels empty = pixels_of(gpu->render(pixel_frame()));
    frame::FrameDesc f = pixel_frame();
    add_draw(f, masked_draw(square_at(32.0f, 32.0f, 32.0f), 4));
    const Pixels image = pixels_of(gpu->render(f));
    const size_t shown = expect_disc(image, { 32.0, 32.0, 32.0, 1.0 / 16.0 }, empty);
    const double area = disc_fraction(16) * PIXEL_FRAME * PIXEL_FRAME;
    ASSERT_NEAR(static_cast<double>(shown), area, area * 0.03);
    const std::optional<render::Hit> hit = gpu->id_at(32, 32);
    ASSERT_TRUE(hit.has_value());
    ASSERT_EQ(hit->node, 4u);
    ASSERT_FALSE(gpu->id_at(2, 2).has_value());
}

// Eight texels per pixel, so the samples read level 3, the only level that shows the disc.
TEST(gpu_masked, minified)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    prep::PreparedScene scene = disc_scene(256, pool);
    prep::PreparedImage &disc = scene.images[0];
    for (size_t k = 0; k < disc.levels.size(); ++k)
    {
        const prep::MipLevel &level = disc.levels[k];
        for (size_t t = 0; k != 3 && t < size_t{ level.width } * level.height; ++t)
        {
            disc.texels[level.offset + (t * 4) + 3] = 0;
        }
    }
    upload(*gpu, scene);
    const Pixels empty = pixels_of(gpu->render(pixel_frame()));
    frame::FrameDesc f = pixel_frame();
    add_draw(f, masked_draw(square_at(32.0f, 32.0f, 16.0f), 0));
    const Pixels image = pixels_of(gpu->render(f));
    const size_t shown = expect_disc(image, { 32.0, 32.0, 16.0, 1.0 / 32.0 }, empty);
    const double area = disc_fraction(256) * 32.0 * 32.0;
    ASSERT_NEAR(static_cast<double>(shown), area, area * 0.05);
}

// A masked pixel that fails the test leaves depth and id as they were, whatever the order.
TEST(gpu_masked, depth_order)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    upload(*gpu, disc_scene(32, pool));
    const DrawSpec front_mask = masked_draw(square_at(32.0f, 32.0f, 30.0f, 1.0f), 0);
    const DrawSpec back_mask = masked_draw(square_at(32.0f, 32.0f, 30.0f, 2.0f), 0);
    const DrawSpec front_opaque = { .material = 1,
                                    .instances = { square_at(30.0f, 34.0f, 16.0f, 1.0f) },
                                    .nodes = { 1 } };
    const DrawSpec back_opaque = { .material = 1,
                                   .instances = { square_at(30.0f, 34.0f, 28.0f, 2.0f) },
                                   .nodes = { 1 } };
    const Pixels empty = pixels_of(gpu->render(pixel_frame()));
    const auto alone = [&](const DrawSpec &d)
    {
        frame::FrameDesc f = pixel_frame();
        add_draw(f, d);
        return pixels_of(gpu->render(f));
    };
    const Pixels back = alone(back_opaque);
    const Pixels front = alone(front_opaque);
    constexpr Disc disc = { 32.0, 32.0, 30.0, 1.0 / 32.0 };

    for (const bool mask_first : { true, false })
    {
        // Holes show the opaque square behind: pixel (5, 60) lies outside the disc and on it.
        frame::FrameDesc f = pixel_frame();
        add_draw(f, mask_first ? front_mask : back_opaque);
        add_draw(f, mask_first ? back_opaque : front_mask);
        ASSERT_TRUE(expect_disc(pixels_of(gpu->render(f)), disc, back) > 100);
        const uint32_t opaque = mask_first ? 1 : 0;
        expect_hit(gpu->id_at(5, 60), { .draw = opaque, .instance = opaque, .primitive = 0, .node = 1, .material = 1 });
        const std::optional<render::Hit> inside = gpu->id_at(32, 32);
        ASSERT_TRUE(inside.has_value());
        ASSERT_EQ(inside->draw, 1 - opaque);

        // The opaque square in front wins.
        frame::FrameDesc g = pixel_frame();
        add_draw(g, mask_first ? back_mask : front_opaque);
        add_draw(g, mask_first ? front_opaque : back_mask);
        ASSERT_TRUE(expect_disc(pixels_of(gpu->render(g)), disc, empty, &front) > 100);
    }
}

// Opacity from the factor alone, from an opacity texture's channel and from vertex alpha, each
// crossing the cutoff.
TEST(gpu_masked, resolved_opacity)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ textured_square() }));
    scene.meshes.push_back(mesh_of({ textured_square(std::array<float, 2>{ 0.0f, 1.0f }) }));
    scene.images.push_back(ramp_image(PIXEL_FRAME, pool));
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
    upload(*gpu, scene);
    const Pixels empty = pixels_of(gpu->render(pixel_frame()));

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
        const Pixels image = pixels_of(gpu->render(f));
        const auto cutoff = static_cast<double>(c.material.alpha_cutoff);
        size_t shown = 0;
        for (uint32_t y = 0; y < PIXEL_FRAME; ++y)
        {
            for (uint32_t x = 0; x < PIXEL_FRAME; ++x)
            {
                const double opacity = c.opacity((x + 0.5) / PIXEL_FRAME);
                const Pixel got = image.at(x, y);
                ASSERT_TRUE(got == STAND_IN || got == empty.at(x, y));
                const bool hit = got == STAND_IN;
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

// An opacity that equals the cutoff covers. Interpolating the vertices' alpha of 1, or filtering a
// white texture, must not round it below.
TEST(gpu_masked, opacity_equal_to_the_cutoff)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ textured_square() }));
    scene.meshes.push_back(mesh_of({ textured_square(std::array<float, 2>{ 1.0f, 1.0f }) }));
    prep::PreparedImage white;
    white.format = prep::TexelFormat::RGBA8;
    white.srgb = true;
    prep::lay_out_levels(white, 16, 16, std::vector<uint8_t>(size_t{ 16 } * 16 * 4, 255));
    prep::generate_mips(white, { .srgb = true }, &pool);
    scene.images.push_back(std::move(white));
    scene.samplers.emplace_back();
    scene.textures.push_back({ 0, 0 });
    prep::Material m = masked_glow(0);
    m.base_color.w = 0.5f;
    scene.materials.push_back(m);
    upload(*gpu, scene);
    const Pixels empty = pixels_of(gpu->render(pixel_frame()));

    for (uint32_t mesh = 0; mesh < scene.meshes.size(); ++mesh)
    {
        std::array<size_t, 2> shown{};
        for (const bool masked : { false, true })
        {
            frame::FrameDesc f = pixel_frame();
            add_draw(
                f, { .mesh = mesh,
                     .material = 0,
                     .instances = { square_at(31.7f, 32.2f, 30.3f) },
                     .nodes = { 0 },
                     .draw_class = masked ? frame::DrawClass::Mask : frame::DrawClass::Opaque }
            );
            const Pixels image = pixels_of(gpu->render(f));
            for (uint32_t y = 0; y < PIXEL_FRAME; ++y)
            {
                for (uint32_t x = 0; x < PIXEL_FRAME; ++x)
                {
                    shown[masked ? 1 : 0] += image.at(x, y) != empty.at(x, y) ? 1U : 0U;
                }
            }
        }
        ASSERT_TRUE(shown[0] > 3000);
        ASSERT_EQ(shown[1], shown[0]);
    }
}

// Single-sided masked draws cull back faces, double-sided ones do not, and a mirrored instance
// flips which face is in front.
TEST(gpu_masked, culling)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    upload(*gpu, disc_scene(32, pool));
    const Pixels empty = pixels_of(gpu->render(pixel_frame()));
    // Turned half a turn about y: the back face shows, at the same place.
    frame::InstanceTransform turned = square_at(32.0f, 32.0f, 30.0f);
    turned.rows[0].x = -turned.rows[0].x;
    turned.rows[2].z = -1.0f;
    frame::InstanceTransform mirrored = square_at(32.0f, 32.0f, 30.0f);
    mirrored.rows[0].x = -mirrored.rows[0].x;

    const auto image_of = [&](const frame::InstanceTransform &instance, bool cull_back, bool flip_winding)
    {
        frame::FrameDesc f = pixel_frame();
        DrawSpec d = masked_draw(instance, 0);
        d.cull_back = cull_back;
        d.flip_winding = flip_winding;
        add_draw(f, d);
        return pixels_of(gpu->render(f));
    };
    constexpr Disc disc = { 32.0, 32.0, 30.0, 1.0 / 32.0 };
    ASSERT_TRUE(expect_disc(image_of(square_at(32.0f, 32.0f, 30.0f), true, false), disc, empty) > 100);
    ASSERT_TRUE(expect_disc(image_of(turned, false, false), disc, empty) > 100);
    ASSERT_TRUE(expect_disc(image_of(mirrored, true, true), disc, empty) > 100);
    ASSERT_TRUE(image_of(turned, true, false).rgba == empty.rgba);
    ASSERT_TRUE(image_of(mirrored, true, false).rgba == empty.rgba);
}

// A masked draw that keeps every pixel shades exactly as the same draw opaque: the ids it writes
// feed the same reconstruction. The ramp base color under an ambient light makes the color depend
// on the texture coordinates.
TEST(gpu_masked, kept_pixels_shade_as_opaque)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of({ textured_square() }));
    scene.images.push_back(ramp_image(16, pool));
    scene.samplers.emplace_back();
    scene.textures.push_back({ 0, 0 });
    prep::Material m;
    m.base_color_texture.texture = 0;
    m.alpha_class = prep::AlphaClass::Mask;
    scene.materials = { m };
    upload(*gpu, scene);

    std::vector<Pixels> images;
    for (const frame::DrawClass draw_class : { frame::DrawClass::Opaque, frame::DrawClass::Mask })
    {
        frame::FrameDesc f = pixel_frame();
        f.lights.push_back({ .type = frame::LightType::Ambient, .radiance = { 0.8f, 0.8f, 0.8f } });
        add_draw(f, { .instances = { square_at(32.0f, 32.0f, 24.0f) }, .nodes = { 0 }, .draw_class = draw_class });
        images.push_back(pixels_of(gpu->render(f)));
    }
    ASSERT_TRUE(images[0].rgba == images[1].rgba);
    std::set<uint8_t> reds;
    for (size_t i = 0; i < images[0].rgba.size(); i += 4)
    {
        reds.insert(images[0].rgba[i]);
    }
    ASSERT_TRUE(reds.size() > 10);
}
