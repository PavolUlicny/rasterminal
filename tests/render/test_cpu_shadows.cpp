#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/render/backend.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/front/shadows.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "src/scene/types.h"
#include "tests/render/cpu/probes.h"
#include "tests/render/gpu_test.h"
#include "tests/render/render_test.h"
#include "tests/render/shadow_cases.h"
#include "tests/render/shell_cases.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace
{
    using render_test::cpu_backend;
    using render_test::upload;
    using shadow_cases::add_map;
    using shadow_cases::Busy;
    using shadow_cases::directional;
    using shadow_cases::FloorBox;
    using shadow_cases::point;
    using shadow_cases::rendered_maps;
    using shadow_cases::Shot;
    using shadow_cases::spot;
    using shadow_cases::to_float;
} // namespace

TEST(cpu_shadows, umbra)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    shadow_cases::umbra(*cpu);
    // Without this, umbra could skip its check that the maps rendered.
    ASSERT_TRUE(gpu_test::names_passes(*cpu));
}

TEST(cpu_shadows, maps_count_against_the_budget)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    shadow_cases::memory(*cpu);
}

TEST(cpu_shadows, acne)
{
    platform::ThreadPool pool(4);
    shadow_cases::acne(*cpu_backend(pool));
}

TEST(cpu_shadows, long_floor)
{
    platform::ThreadPool pool(4);
    shadow_cases::long_floor(*cpu_backend(pool));
}

TEST(cpu_shadows, spot_and_point)
{
    platform::ThreadPool pool(4);
    shadow_cases::spot_and_point(*cpu_backend(pool));
}

TEST(cpu_shadows, full_shadow_has_no_lit_lines)
{
    platform::ThreadPool pool(4);
    shadow_cases::full_shadow_has_no_lit_lines(*cpu_backend(pool));
}

TEST(cpu_shadows, shells_glow)
{
    platform::ThreadPool pool(4);
    shell_cases::glow(*cpu_backend(pool));
}

TEST(cpu_shadows, shells_contact)
{
    platform::ThreadPool pool(4);
    shell_cases::contact(*cpu_backend(pool));
}

TEST(cpu_shadows, shells_map_edges)
{
    platform::ThreadPool pool(4);
    shell_cases::map_edges(*cpu_backend(pool));
}

TEST(cpu_shadows, shells_blocked)
{
    platform::ThreadPool pool(4);
    shell_cases::blocked(*cpu_backend(pool));
}

TEST(cpu_shadows, shells_blocked_from_afar)
{
    platform::ThreadPool pool(4);
    shell_cases::blocked_from_afar(*cpu_backend(pool));
}

TEST(cpu_shadows, one_sided_sheets)
{
    platform::ThreadPool pool(4);
    shell_cases::sheets(*cpu_backend(pool));
}

TEST(cpu_shadows, shells_alone)
{
    platform::ThreadPool pool(4);
    shell_cases::alone(*cpu_backend(pool));
}

// A receiver whose 4x4 footprint holds 16 distinct depths across the corner of four of a map's
// tiles: its visibility is the filter of the 16 comparisons in texel order. Footprint texels past
// the map's edge compare lit.
TEST(cpu_shadows, gather_order)
{
    constexpr int32_t size = 64;
    // Texel (x, y) at its place in the tile layout.
    const auto index = [](int32_t x, int32_t y)
    {
        const auto ux = static_cast<size_t>(x);
        const auto uy = static_cast<size_t>(y);
        return ((((uy / 32) * (size_t{ size } / 32)) + (ux / 32)) * 1024) + ((uy % 32) * 32) + (ux % 32);
    };
    std::vector<float> depth(size_t{ size } * size, 1.0f);
    // The receiver compares at 0.01 (0 + 1.5) + 0.5 plus a bias of one texel of depth, 0.01.
    const std::array<float, 16> footprint = { 0.50f, 0.56f, 0.51f,  0.57f, 0.53f,  0.52f, 0.58f, 0.50f,
                                              0.59f, 0.54f, 0.505f, 0.60f, 0.515f, 0.61f, 0.62f, 0.518f };
    for (int32_t j = 0; j < 4; ++j)
    {
        for (int32_t i = 0; i < 4; ++i)
        {
            depth.at(index(30 + i, 31 + j)) = footprint.at((static_cast<size_t>(j) * 4) + static_cast<size_t>(i));
        }
    }
    render::cpu::ShadeShadowMap map;
    map.depth = depth.data();
    map.size = size;
    // u = x + 32 and v = 32 - y in texels, z = 0.01 z + 0.5, one world unit per texel.
    map.matrix[0] = 1.0f / 32.0f;
    map.matrix[5] = 1.0f / 32.0f;
    map.matrix[10] = 0.01f;
    map.matrix[11] = 0.5f;
    map.matrix[15] = 1.0f;
    map.texel = 1.0f;
    map.travel[2] = -1.0f;
    render::cpu::FrameInputs frame;
    frame.lights.shadow_maps = &map;
    frame.lights.shadow_map_count = 1;
    const render::cpu::Kernels &kernels = **render::cpu::select_kernels(render::CpuIsa::Best);
    const render::cpu::Kernels &low = **render::cpu::select_kernels(render::CpuIsa::Baseline);

    // At u = 32.25 and v = 32.625 the footprint starts at texel (30, 31), fx = 0.75, fy = 0.125;
    // at u = 1.25 it starts at x = -1.
    const std::array<float, 2> xs = { 0.25f, -30.75f };
    const std::array<float, 2> ys = { -0.625f, -0.625f };
    const std::array<float, 2> starts = { 30.0f, -1.0f };
    std::array<float, 2> zero{};
    std::array<float, 2> one{};
    one.fill(1.0f);
    std::array<float, 2> out{};
    render::cpu::checks::SharedArrays arrays;
    arrays.in = { xs.data(),  ys.data(),   zero.data(), zero.data(), zero.data(),
                  one.data(), zero.data(), zero.data(), one.data() };
    arrays.out[0] = out.data();
    arrays.count = xs.size();
    const double receiver = (0.01 * 1.5) + 0.5 + 0.01;
    for (const render::cpu::Kernels *k : { &kernels, &low })
    {
        render::cpu::checks::probes_at(*k).shadow(frame, 0, arrays);
        for (size_t r = 0; r < xs.size(); ++r)
        {
            const auto bx = static_cast<int32_t>(starts.at(r));
            const double fx = 0.75;
            const double fy = 0.125;
            std::array<double, 4> rows{};
            for (int32_t j = 0; j < 4; ++j)
            {
                std::array<double, 4> c{};
                for (int32_t i = 0; i < 4; ++i)
                {
                    const int32_t tx = bx + i;
                    const float texel = tx < 0 ? 0.0f : depth.at(index(tx, 31 + j));
                    c.at(static_cast<size_t>(i)) = receiver >= static_cast<double>(texel) ? 1.0 : 0.0;
                }
                rows.at(static_cast<size_t>(j)) = ((1.0 - fx) * c[0]) + c[1] + c[2] + (fx * c[3]);
            }
            const double want = (((1.0 - fy) * rows[0]) + rows[1] + rows[2] + (fy * rows[3])) / 9.0;
            if (std::abs(static_cast<double>(out.at(r)) - want) > 1e-6)
            {
                ASSERT_FAIL(
                    "receiver " + std::to_string(r) + ": " + std::to_string(out.at(r)) + " != " + std::to_string(want)
                );
            }
        }
    }
    // The first receiver's footprint is neither all lit nor all shadowed.
    ASSERT_TRUE(out[0] > 0.1f && out[0] < 0.9f);
}

TEST(cpu_shadows, masked_caster)
{
    platform::ThreadPool pool(4);
    shadow_cases::masked_caster(*cpu_backend(pool));
}

TEST(cpu_shadows, derived_light)
{
    platform::ThreadPool pool(4);
    shadow_cases::derived_light(*cpu_backend(pool));
}

// Maps render only when the casters, a map's description or the textures toggle change.
TEST(cpu_shadows, caching)
{
    const FloorBox world;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, world.scene);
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
        static_cast<void>(cpu->render(frame));
        return rendered_maps(*cpu);
    };
    ASSERT_TRUE(renders(f));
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
    f.dirty.caster_materials = true;
    f.draws[1].material = 0;
    ASSERT_TRUE(renders(f));
    f.dirty.caster_materials = false;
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

// A frame without maps frees them; a map of another kind replaces the storage, and one of the same
// kind and size renders into it.
TEST(cpu_shadows, memory)
{
    const FloorBox world;
    platform::ThreadPool pool(4);
    const render::cpu::Kernels &kernels = **render::cpu::select_kernels(render::CpuIsa::Best);
    render::cpu::ShadowMaps maps;
    const render::cpu::FrameInputs inputs;
    const Shot shot{ { 0.0, 5.0, 4.0 }, { 0.0, 0.0, 0.0 } };
    frame::FrameDesc f = world.frame(shot);
    f.lights.push_back(directional({ 0.0, -1.0, 0.0 }, 1.0f));
    f.lights.push_back(point(f, { 0.0, 3.0, 0.0 }, 1.0f));
    f.lights.push_back(spot(f, { 0.0, 3.0, 0.0 }, { 0.0, -1.0, 0.0 }, 0.6f, 1.0f));
    const auto with_map = [&](uint32_t light)
    {
        frame::FrameDesc g = f;
        add_map(g, light, world.bounds);
        return g;
    };
    const frame::FrameDesc orthographic = with_map(0);
    const frame::FrameDesc cube = with_map(1);
    const frame::FrameDesc perspective = with_map(2);

    ASSERT_TRUE(maps.update(orthographic, &world.scene, inputs, kernels, pool));
    ASSERT_EQ(maps.bytes(), uint64_t{ 2048 } * 2048 * 4);
    const float *first = maps.depth(0);
    frame::FrameDesc changed = orthographic;
    changed.dirty.geometry = true;
    ASSERT_TRUE(maps.update(changed, &world.scene, inputs, kernels, pool));
    ASSERT_TRUE(maps.depth(0) == first);
    ASSERT_FALSE(maps.update(orthographic, &world.scene, inputs, kernels, pool));

    ASSERT_FALSE(maps.update(f, &world.scene, inputs, kernels, pool));
    ASSERT_EQ(maps.bytes(), uint64_t{ 0 });

    ASSERT_TRUE(maps.update(orthographic, &world.scene, inputs, kernels, pool));
    ASSERT_TRUE(maps.update(cube, &world.scene, inputs, kernels, pool));
    ASSERT_EQ(maps.bytes(), uint64_t{ 6 } * 512 * 512 * 4);
    ASSERT_TRUE(maps.update(perspective, &world.scene, inputs, kernels, pool));
    ASSERT_EQ(maps.bytes(), uint64_t{ 1024 } * 1024 * 4);
}

TEST(cpu_shadows, ground)
{
    platform::ThreadPool pool(4);
    shadow_cases::ground(*cpu_backend(pool));
}

TEST(cpu_shadows, ground_over_the_environment)
{
    platform::ThreadPool pool(4);
    shadow_cases::ground_over_the_environment(*cpu_backend(pool));
}

TEST(cpu_shadows, ground_pick)
{
    platform::ThreadPool pool(4);
    shadow_cases::ground_pick(*cpu_backend(pool));
}

// The busy shadow scene gives the same bytes at 1, 3 and 16 threads and at the baseline level.
TEST(cpu_shadows, threads_and_levels)
{
    const Busy busy;
    const frame::FrameDesc f = busy.frame(211, 137);
    render_test::expect_threads_and_levels(busy.scene, f, "shadows");
}
