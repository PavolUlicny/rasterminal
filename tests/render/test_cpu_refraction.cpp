#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/platform/expected.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/frame/cpu_backend.h"
#include "src/render/cpu/frame/scratch.h"
#include "tests/parity/image_diff.h"
#include "tests/render/environments.h"
#include "tests/render/gpu_test.h"
#include "tests/render/dispersion_cases.h"
#include "tests/render/refraction_cases.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using refraction_cases::add_all;
    using refraction_cases::BACKGROUND;
    using refraction_cases::dielectric;
    using refraction_cases::frame_of;
    using refraction_cases::HEIGHT;
    using refraction_cases::Pixels;
    using refraction_cases::pixels_of;
    using refraction_cases::square;
    using refraction_cases::upload;
    using refraction_cases::WIDTH;
    using refraction_cases::with_volume;

    // The CPU backend, its fragment arenas capped at `arena_bytes` each unless that is 0.
    std::unique_ptr<render::Backend> cpu_backend(platform::ThreadPool &pool, uint64_t arena_bytes = 0)
    {
        platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
            render::cpu::create_cpu_backend(pool, render::CpuOptions{}, arena_bytes);
        if (!made)
        {
            ASSERT_FAIL(made.error());
        }
        return std::move(*made);
    }

    // Render column GLASS_END, inside the second tile of a row, where the glass of occluded_scene
    // ends.
    constexpr uint32_t GLASS_END = 40;

    // The world x in the plane z = `z` that projects to the left edge of render column GLASS_END.
    double glass_end_at(double z)
    {
        const double ndc = (2.0 * GLASS_END / WIDTH) - 1.0;
        return ndc * std::tan(static_cast<double>(refraction_cases::YFOV) / 2.0) * WIDTH / HEIGHT * -z;
    }

    // refraction_cases::refracting_stack's slab and front layer left of GLASS_END, in front of a
    // lit wall in two depths under a uniform sky: the step between the depths gives ambient
    // occlusion on the wall near it.
    prep::PreparedScene occluded_scene(platform::ThreadPool &pool)
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(square(-4.0, 20.0));
        scene.materials.push_back(dielectric({ 0.8, 0.7, 0.6 }, 0.6));
        scene.meshes.push_back(square(-3.5, 1.0, 0.5));
        scene.materials.push_back(dielectric({ 0.6, 0.7, 0.8 }, 0.6));
        scene.meshes.push_back(square(-2.0, 10.0, glass_end_at(-2.0) - 10.0));
        scene.materials.push_back(with_volume(dielectric({ 0.75, 1.0, 0.75 }, 0.4), 2.0, scene));
        scene.meshes.push_back(square(-1.5, 10.0, glass_end_at(-1.5) - 10.0));
        scene.materials.push_back(refraction_cases::glass({ 0.25, 0.25, 1.0 }, 0.25, prep::BlendMode::Blend));
        scene.brdf_table = prep::brdf_table(&pool);
        scene.environments.push_back(render_test::uniform_environment(0.75f, pool));
        scene.transmission.max_blur = 0.4f;
        return scene;
    }

    // occluded_scene with ambient occlusion and the sky's light, or without its glass.
    frame::FrameDesc occluded_frame(const prep::PreparedScene &scene, bool glass)
    {
        frame::FrameDesc f = frame_of(BACKGROUND);
        f.look.environment = 0;
        f.look.ao = true;
        f.ao_radius = 1.0f;
        add_all(f, scene);
        if (!glass)
        {
            f.draws.resize(2);
        }
        return f;
    }
} // namespace

TEST(cpu_refraction, shift)
{
    platform::ThreadPool pool(4);
    refraction_cases::shift(*cpu_backend(pool));
}

TEST(cpu_refraction, any_scale)
{
    platform::ThreadPool pool(4);
    refraction_cases::any_scale(*cpu_backend(pool));
}

TEST(cpu_refraction, orthographic)
{
    platform::ThreadPool pool(4);
    refraction_cases::orthographic(*cpu_backend(pool));
}

TEST(cpu_refraction, depth_guard)
{
    platform::ThreadPool pool(4);
    refraction_cases::depth_guard(*cpu_backend(pool));
}

TEST(cpu_refraction, masked_out_glass)
{
    platform::ThreadPool pool(4);
    refraction_cases::masked_out_glass(*cpu_backend(pool));
}

TEST(cpu_refraction, backgrounds)
{
    platform::ThreadPool pool(4);
    refraction_cases::backgrounds(*cpu_backend(pool));
}

TEST(cpu_refraction, environment)
{
    platform::ThreadPool pool(4);
    refraction_cases::environment(*cpu_backend(pool));
}

TEST(cpu_refraction, minified_environment)
{
    platform::ThreadPool pool(4);
    refraction_cases::minified_environment(*cpu_backend(pool));
}

TEST(cpu_refraction, blur_threshold)
{
    platform::ThreadPool pool(4);
    refraction_cases::blur_threshold(*cpu_backend(pool));
}

TEST(cpu_refraction, dispersion_spectrum)
{
    platform::ThreadPool pool(4);
    dispersion_cases::spectrum(*cpu_backend(pool));
}

TEST(cpu_refraction, dispersion_unrelated_blur)
{
    platform::ThreadPool pool(4);
    dispersion_cases::unrelated_blur(*cpu_backend(pool));
}

TEST(cpu_refraction, dispersion_lights)
{
    platform::ThreadPool pool(4);
    dispersion_cases::lights(*cpu_backend(pool));
}

TEST(cpu_refraction, dispersion_beside_plain_glass)
{
    platform::ThreadPool pool(4);
    dispersion_cases::beside_plain_glass(*cpu_backend(pool));
}

TEST(cpu_refraction, dispersion_in_front)
{
    platform::ThreadPool pool(4);
    dispersion_cases::in_front(*cpu_backend(pool));
}

TEST(cpu_refraction, dispersion_behind_the_eye)
{
    platform::ThreadPool pool(4);
    dispersion_cases::behind_the_eye(*cpu_backend(pool));
}

// A refracting tile whose fragments outgrow a capped arena composites in bands of rows, in both
// runs over the tiles, and gives the uncapped image: three nodes a pixel give a tile 3072
// fragments, and the cap holds a quarter of them.
TEST(cpu_refraction, bands)
{
    platform::ThreadPool pool(4);
    Pixels undispersed;
    for (const double dispersion : { 0.0, 10.0 })
    {
        const prep::PreparedScene scene = refraction_cases::refracting_stack(dispersion);
        const frame::FrameDesc f = refraction_cases::refracting_frame(scene);
        const std::unique_ptr<render::Backend> whole = cpu_backend(pool);
        upload(*whole, scene);
        const Pixels want = pixels_of(whole->render(f));
        ASSERT_TRUE(refraction_cases::has_pass(*whole, "backdrop mips"));
        ASSERT_FALSE(want == undispersed);
        undispersed = want;
        const render::cpu::ArenaRoom quarter{ .fragments = 768, .runs = 120 };
        const size_t planes = dispersion > 0.0 ? render::cpu::FRAGMENT_PLANES : render::cpu::GLASS_PLANES;
        const std::unique_ptr<render::Backend> capped = cpu_backend(pool, quarter.bytes(planes));
        upload(*capped, scene);
        for (int frame = 0; frame < 2; ++frame)
        {
            ASSERT_TRUE(pixels_of(capped->render(f)) == want);
            ASSERT_FALSE(capped->stats().truncated);
        }
    }
}

// A refracting frame with ambient occlusion is the same at 1, 3 and 16 threads, which hand its
// tiles to the runs and the mips differently. Each tile's second run draws, occludes and shades
// it again, so the pixels its glass does not cover equal a frame without the glass, and the
// occlusion shows in them.
TEST(cpu_refraction, threads)
{
    platform::ThreadPool one(1);
    const prep::PreparedScene scene = occluded_scene(one);
    const frame::FrameDesc f = occluded_frame(scene, true);
    const frame::FrameDesc bare = occluded_frame(scene, false);
    std::vector<Pixels> images;
    for (const size_t threads : { 1U, 3U, 16U })
    {
        platform::ThreadPool pool(threads);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene);
        images.push_back(pixels_of(cpu->render(f)));
        ASSERT_TRUE(refraction_cases::has_pass(*cpu, "backdrop"));
        ASSERT_TRUE(refraction_cases::has_pass(*cpu, "ao denoise"));
        if (threads == 1)
        {
            const Pixels wall = pixels_of(cpu->render(bare));
            frame::FrameDesc open = bare;
            open.look.ao = false;
            const Pixels unoccluded = pixels_of(cpu->render(open));
            uint32_t occluded = 0;
            for (uint32_t y = 0; y < HEIGHT; ++y)
            {
                for (uint32_t x = GLASS_END; x < WIDTH; ++x)
                {
                    ASSERT_TRUE(images.back().at(x, y) == wall.at(x, y));
                    occluded += wall.at(x, y) != unoccluded.at(x, y) ? 1U : 0U;
                }
            }
            ASSERT_TRUE(occluded > 20);
        }
    }
    ASSERT_TRUE(images[1] == images[0]);
    ASSERT_TRUE(images[2] == images[0]);
}

// Refracting scenes on the GPU backend, within the parity limits: the refracting stack, its
// supersampled view, the stack with dispersion and the occluded scene.
TEST(cpu_refraction, gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    std::vector<std::pair<prep::PreparedScene, frame::FrameDesc>> cases;
    const prep::PreparedScene stack = refraction_cases::refracting_stack();
    cases.emplace_back(stack, refraction_cases::refracting_frame(stack));
    frame::FrameDesc supersampled = refraction_cases::refracting_frame(stack);
    supersampled.view.supersample = 3;
    supersampled.view.render_width = WIDTH * 3;
    supersampled.view.render_height = HEIGHT * 3;
    cases.emplace_back(stack, supersampled);
    const prep::PreparedScene split = refraction_cases::refracting_stack(10.0);
    cases.emplace_back(split, refraction_cases::refracting_frame(split));
    prep::PreparedScene occluded = occluded_scene(pool);
    const frame::FrameDesc occluded_view = occluded_frame(occluded, true);
    cases.emplace_back(std::move(occluded), occluded_view);
    for (const auto &[scene, f] : cases)
    {
        upload(*cpu, scene);
        upload(*gpu, scene);
        const Pixels on_cpu = pixels_of(cpu->render(f));
        const Pixels on_gpu = pixels_of(gpu->render(f));
        const parity::DiffStats stats =
            parity::compare({ WIDTH, HEIGHT, on_cpu.rgba.data() }, { WIDTH, HEIGHT, on_gpu.rgba.data() }, nullptr);
        if (!parity::within(stats, parity::PARITY_LIMITS))
        {
            ASSERT_FAIL(
                "mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
                std::to_string(stats.share)
            );
        }
    }
}
