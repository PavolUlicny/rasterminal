#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "src/render/image.h"
#include "tests/allocations.h"
#include "tests/render/mixed_scene.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// What a frame may take from the frames before it, the tiles before it or the look: nothing but
// what the frame description says.

namespace
{
    constexpr uint32_t WIDTH = 200;
    constexpr uint32_t HEIGHT = 150;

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

    std::vector<uint8_t> bytes_of(const render::Image &image)
    {
        std::vector<uint8_t> out(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            std::memcpy(out.data() + (size_t{ y } * image.width * 4), image.row(y), size_t{ image.width } * 4);
        }
        return out;
    }

    size_t differing_pixels(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
    {
        ASSERT_EQ(a.size(), b.size());
        size_t n = 0;
        for (size_t i = 0; i < a.size(); i += 4)
        {
            n += std::memcmp(a.data() + i, b.data() + i, 4) != 0 ? size_t{ 1 } : size_t{ 0 };
        }
        return n;
    }

    void expect_same(const std::vector<uint8_t> &got, const std::vector<uint8_t> &want, const std::string &what)
    {
        if (const size_t n = differing_pixels(got, want); n != 0)
        {
            ASSERT_FAIL(what + ": " + std::to_string(n) + " pixels differ");
        }
    }

    struct NamedLook
    {
        std::string name;
        frame::Look look;
        uint32_t supersample = 1;
    };

    // Looks that switch every pass and buffer on and off from one to the next.
    std::vector<NamedLook> looks()
    {
        std::vector<NamedLook> out;
        const auto add = [&out](const char *name, auto &&change, uint32_t supersample = 1)
        {
            NamedLook n{ name, {}, supersample };
            change(n.look);
            out.push_back(std::move(n));
        };
        add("pbr", [](frame::Look &) {});
        add("solid",
            [](frame::Look &l)
            {
                l.style = frame::Style::Solid;
                l.ao = true;
            });
        add("no textures", [](frame::Look &l) { l.textures = false; });
        add("shadows and ground",
            [](frame::Look &l)
            {
                l.shadows = true;
                l.ground = true;
                l.ao = true;
            });
        add("wireframe", [](frame::Look &l) { l.style = frame::Style::Wireframe; });
        add("base color", [](frame::Look &l) { l.inspect = frame::Inspect::BaseColor; });
        add("unlit",
            [](frame::Look &l)
            {
                l.style = frame::Style::Unlit;
                l.edges = true;
            });
        add("flat, supersampled", [](frame::Look &l) { l.flat_shading = true; }, 2);
        add("normals in solid",
            [](frame::Look &l)
            {
                l.style = frame::Style::Solid;
                l.inspect = frame::Inspect::Normals;
            });
        add("matcap without textures",
            [](frame::Look &l)
            {
                l.style = frame::Style::Solid;
                l.solid_lighting = frame::SolidLighting::Matcap;
                l.textures = false;
            });
        add("back faces",
            [](frame::Look &l)
            {
                l.back_faces = frame::BackFaces::Highlighted;
                l.point_shape = frame::PointShape::Sphere;
                l.point_size = 9.0f;
                l.fxaa = true;
            });
        return out;
    }
} // namespace

// An inspection view shows the material and geometry, so the style under it changes nothing. Glass
// arrives as opaque draws under a view.
TEST(cpu_views, every_view_in_every_style)
{
    platform::ThreadPool pool(4);
    const mixed_scene::Scene scene = mixed_scene::build(pool);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene.prepared);
    std::vector<std::vector<uint8_t>> views;
    for (const frame::Inspect view : { frame::Inspect::BaseColor, frame::Inspect::Normals, frame::Inspect::UvChecker })
    {
        frame::Look look;
        look.inspect = view;
        const std::vector<uint8_t> pbr = bytes_of(cpu->render(mixed_scene::frame_of(scene, look, WIDTH, HEIGHT)));
        for (const frame::Style style : { frame::Style::Unlit, frame::Style::Solid })
        {
            for (const frame::SolidLighting lighting : { frame::SolidLighting::Studio, frame::SolidLighting::Matcap })
            {
                look.style = style;
                look.solid_lighting = lighting;
                look.solid_color = frame::SolidColor::Random;
                expect_same(
                    bytes_of(cpu->render(mixed_scene::frame_of(scene, look, WIDTH, HEIGHT))), pbr,
                    "view " + std::to_string(static_cast<int>(view)) + ", style " +
                        std::to_string(static_cast<int>(style))
                );
            }
        }
        views.push_back(pbr);
    }
    // The views differ from each other, so the comparisons above compared something.
    ASSERT_TRUE(differing_pixels(views[0], views[1]) > 5000);
    ASSERT_TRUE(differing_pixels(views[1], views[2]) > 5000);
}

// One backend drawing look after look gives each frame a new backend draws.
TEST(cpu_frame, switching_looks)
{
    platform::ThreadPool pool(4);
    const mixed_scene::Scene scene = mixed_scene::build(pool);
    const std::vector<NamedLook> all = looks();
    std::vector<std::vector<uint8_t>> fresh;
    for (const NamedLook &n : all)
    {
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene.prepared);
        fresh.push_back(bytes_of(cpu->render(mixed_scene::frame_of(scene, n.look, WIDTH, HEIGHT, n.supersample))));
    }
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene.prepared);
    // A stride of 4 through 11 looks visits all of them in another order, each after two others.
    for (const size_t stride : { size_t{ 1 }, size_t{ 4 } })
    {
        for (size_t i = 0; i < all.size(); ++i)
        {
            const size_t k = (i * stride) % all.size();
            expect_same(
                bytes_of(cpu->render(mixed_scene::frame_of(scene, all[k].look, WIDTH, HEIGHT, all[k].supersample))),
                fresh[k], all[k].name + " at stride " + std::to_string(stride)
            );
        }
    }
}

// A repeated frame finds every buffer at its size, whichever thread draws which tile. The second one
// may still grow the front end's, which keeps what the first left.
TEST(cpu_frame, repeat_allocates_nothing)
{
#if RASTERMINAL_COUNTS_ALLOCATIONS
    if constexpr (allocations::EMPTY_CONTAINERS_ALLOCATE)
    {
        SKIP("the debug standard library allocates for every container");
    }
    for (const size_t threads : { size_t{ 1 }, size_t{ 4 } })
    {
        platform::ThreadPool pool(threads);
        const allocations::CountedThreads counted(pool);
        const mixed_scene::Scene scene = mixed_scene::build(pool);
        for (const NamedLook &n : looks())
        {
            const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
            upload(*cpu, scene.prepared);
            const frame::FrameDesc f = mixed_scene::frame_of(scene, n.look, WIDTH, HEIGHT, n.supersample);
            static_cast<void>(cpu->render(f));
            static_cast<void>(cpu->render(f));
            allocations::start();
            static_cast<void>(cpu->render(f));
            const size_t count = allocations::stop();
            if (count != 0)
            {
                ASSERT_FAIL(
                    n.name + " on " + std::to_string(threads) + " threads: " + std::to_string(count) + " allocations"
                );
            }
        }
    }
#else
    SKIP("a sanitizer runtime defines the global operator new");
#endif
}

// On one thread every tile uses the same storage. Glass in one tile leaves its fragments and
// transmittance there, and the tiles drawn after it, with and without a surface, must not read them.
TEST(cpu_frame, tiles_without_fragments)
{
    constexpr uint32_t size = 96; // 3 by 3 tiles
    constexpr uint32_t tile = 32;
    platform::ThreadPool pool(1);
    mixed_scene::Scene scene = mixed_scene::build(pool);
    prep::Material tinted = mixed_scene::blended({ 0.9f, 0.2f, 0.1f }, 0.5f, prep::BlendMode::Transmission);
    tinted = render_test::transmissive(tinted, 0.8f, prep::AlphaClass::Blend, scene.prepared);
    scene.prepared.materials.push_back(tinted);
    const auto glass = static_cast<uint32_t>(scene.prepared.materials.size() - 1);
    const mixed_scene::Object wall = scene.objects[0];
    const uint32_t pane = wall.mesh;
    // The view spans 2.18 units at depth 2. The panes cover the middle tile's center and no pixel
    // outside it.
    const auto object = [&](uint32_t material, float half, float x, float z)
    {
        return mixed_scene::Object{ pane, material, mixed_scene::placed({ half, half, 1.0f }, 0.0f, { x, 0.0f, z }),
                                    false };
    };
    for (const uint32_t material : { glass, scene.objects[13].material, scene.objects[15].material })
    {
        // The surface covers the right third, so a tile after the glass has one and others show the
        // background.
        scene.objects = { object(1, 2.0f, 3.2f, -3.0f) };
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene.prepared);
        const std::vector<uint8_t> without =
            bytes_of(cpu->render(mixed_scene::frame_of(scene, frame::Look{}, size, size)));
        scene.objects.push_back(object(material, 0.2f, 0.0f, -2.0f));
        const std::vector<uint8_t> with =
            bytes_of(cpu->render(mixed_scene::frame_of(scene, frame::Look{}, size, size)));
        size_t inside = 0;
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                const size_t at = ((size_t{ y } * size) + x) * 4;
                const bool same = std::memcmp(with.data() + at, without.data() + at, 4) == 0;
                if (x / tile == 1 && y / tile == 1)
                {
                    inside += same ? size_t{ 0 } : size_t{ 1 };
                }
                else if (!same)
                {
                    ASSERT_FAIL("pixel (" + std::to_string(x) + ", " + std::to_string(y) + ") outside the glass");
                }
            }
        }
        ASSERT_TRUE(inside > 200);
    }
}

// Every level draws the same bytes: no pixel depends on which CPU drew it.
TEST(cpu_levels, images_match)
{
    platform::ThreadPool pool(4);
    const mixed_scene::Scene scene = mixed_scene::build(pool);
    std::vector<NamedLook> all = looks();
    for (const frame::Style style :
         { frame::Style::Pbr, frame::Style::Unlit, frame::Style::Solid, frame::Style::Wireframe })
    {
        for (const frame::Inspect view :
             { frame::Inspect::None, frame::Inspect::BaseColor, frame::Inspect::Normals, frame::Inspect::UvChecker })
        {
            NamedLook n{ "style " + std::to_string(static_cast<int>(style)) + ", view " +
                             std::to_string(static_cast<int>(view)),
                         {},
                         1 };
            n.look.style = style;
            n.look.inspect = view;
            all.push_back(std::move(n));
        }
    }
    {
        NamedLook n{ "environment background, dithered", {}, 1 };
        n.look.background = frame::Background::Environment;
        n.look.tone_mapper = frame::ToneMapper::Agx;
        n.look.environment_rotation = 0.7f;
        n.look.exposure = 0.5f;
        n.look.dither = true;
        all.push_back(n);
        n = { "transparent background, supersampled", {}, 3 };
        n.look.transparent_background = true;
        n.look.fxaa = true;
        n.look.edges = true;
        all.push_back(n);
    }
    std::vector<std::vector<uint8_t>> reference;
    for (const render::cpu::Kernels *level : render::cpu::available_kernels())
    {
        const std::string_view name = render::cpu::level_name(*level);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool, render::CpuIsa{ name });
        ASSERT_TRUE(cpu->info().device == name);
        upload(*cpu, scene.prepared);
        for (size_t i = 0; i < all.size(); ++i)
        {
            const NamedLook &n = all[i];
            std::vector<uint8_t> image =
                bytes_of(cpu->render(mixed_scene::frame_of(scene, n.look, WIDTH, HEIGHT, n.supersample)));
            if (i == reference.size())
            {
                reference.push_back(std::move(image));
            }
            else
            {
                expect_same(image, reference[i], n.name + " at " + std::string(name));
            }
        }
    }
}
