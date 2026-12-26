#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/shadows.h"
#include "src/scene/types.h"
#include "tests/render/gpu_test.h"
#include "tests/render/render_test.h"
#include "tests/render/shadow_cases.h"
#include "tests/render/shell_cases.h"

#include "rasterminal_tests_shaders.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace
{
    using render_test::bounds_of;
    using render_test::bytes_of;
    using render_test::mesh_of;
    using render_test::upload;
    using shadow_cases::add_draw;
    using shadow_cases::add_map;
    using shadow_cases::Busy;
    using shadow_cases::diffuse;
    using shadow_cases::directional;
    using shadow_cases::FloorBox;
    using shadow_cases::frame_of;
    using shadow_cases::PI;
    using shadow_cases::point;
    using shadow_cases::rendered_maps;
    using shadow_cases::Shot;
    using shadow_cases::sphere;
    using shadow_cases::spot;
    using shadow_cases::to_float;
} // namespace

TEST(gpu_shadows, umbra)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::umbra(*gpu);
}

TEST(gpu_shadows, acne)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::acne(*gpu);
}

// A frame that shades from cached maps matches the frame that rendered them. Where frames name
// their passes, the second render must be the one that reused the maps.
TEST(gpu_shadows, cached_maps_shade_alike)
{
    prep::PreparedScene scene;
    scene.meshes.push_back(mesh_of(sphere(48, 96)));
    scene.materials = { diffuse(0.8f) };
    const prep::WorldBounds bounds = bounds_of({ -1.0, -1.0, -1.0 }, { 1.0, 1.0, 1.0 });
    const Shot shot{ { 0.0, 0.0, 3.5 }, { 0.0, 0.0, 0.0 }, 200, 200 };
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    for (const double degrees : { 30.0, 60.0, 80.0 })
    {
        const double a = degrees * PI / 180.0;
        frame::FrameDesc f = frame_of(shot, bounds);
        add_draw(f, 0, 0, {});
        f.lights.push_back(directional(-normalize(dvec3{ std::sin(a), 0.3, std::cos(a) }), 2.0f));
        f.look.shadows = true;
        add_map(f, 0, bounds);
        const std::vector<uint8_t> rendering = bytes_of(gpu.render(f));
        const bool named = gpu_test::names_passes(gpu);
        ASSERT_TRUE(!named || rendered_maps(gpu));
        ASSERT_TRUE(bytes_of(gpu.render(f)) == rendering);
        ASSERT_TRUE(!named || !rendered_maps(gpu));
    }
}

TEST(gpu_shadows, long_floor)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::long_floor(*gpu);
}

TEST(gpu_shadows, spot_and_point)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::spot_and_point(*gpu);
}

TEST(gpu_shadows, full_shadow_has_no_lit_lines)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::full_shadow_has_no_lit_lines(*gpu);
}

TEST(gpu_shadows, shells_glow)
{
    const gpu_test::GpuBackend gpu;
    shell_cases::glow(*gpu);
}

TEST(gpu_shadows, shells_contact)
{
    const gpu_test::GpuBackend gpu;
    shell_cases::contact(*gpu);
}

TEST(gpu_shadows, shells_map_edges)
{
    const gpu_test::GpuBackend gpu;
    shell_cases::map_edges(*gpu);
}

TEST(gpu_shadows, shells_blocked)
{
    const gpu_test::GpuBackend gpu;
    shell_cases::blocked(*gpu);
}

TEST(gpu_shadows, shells_blocked_from_afar)
{
    const gpu_test::GpuBackend gpu;
    shell_cases::blocked_from_afar(*gpu);
}

TEST(gpu_shadows, one_sided_sheets)
{
    const gpu_test::GpuBackend gpu;
    shell_cases::sheets(*gpu);
}

TEST(gpu_shadows, shells_alone)
{
    const gpu_test::GpuBackend gpu;
    shell_cases::alone(*gpu);
}

// A receiver whose 4x4 footprint holds 16 distinct depths: its visibility is the filter of the 16
// comparisons in texel order, which a mix-up of the gathers' texel order breaks. Footprint texels
// past the map's edge compare lit.
TEST(gpu_shadows, gather_order)
{
    namespace gpu = render::gpu;
    const gpu_test::Gpu device;
    // The sampler the backend reads maps with, and a record buffer at the binding it uses.
    const gpu::Shadows shadows(*device);
    constexpr uint32_t size = 64;
    std::vector<float> depth(size_t{ size } * size, 1.0f);
    // The receiver compares at 0.01 (0 + 1.5) + 0.5 plus a bias of one texel of depth, 0.01.
    const std::array<float, 16> footprint = { 0.50f, 0.56f, 0.51f,  0.57f, 0.53f,  0.52f, 0.58f, 0.50f,
                                              0.59f, 0.54f, 0.505f, 0.60f, 0.515f, 0.61f, 0.62f, 0.518f };
    for (uint32_t j = 0; j < 4; ++j)
    {
        for (uint32_t i = 0; i < 4; ++i)
        {
            depth.at(((size_t{ 31 } + j) * size) + 30 + i) = footprint.at((size_t{ j } * 4) + i);
        }
    }
    const gpu::TextureHandle map = device->create_texture({ .kind = gpu::TextureKind::Array,
                                                            .format = gpu::Format::D32Float,
                                                            .width = size,
                                                            .height = size,
                                                            .layers = 1,
                                                            .usage = { .sampled = true, .depth_target = true },
                                                            .name = "map" });
    device->write_texture(map, 0, 0, gpu_test::bytes_of(depth));
    device->set_texture_slot(gpu::FIRST_SHADOW_MAP_SLOT, map, gpu::View::Default);

    // shade.slang's ShadowMapRecord: u = x + 32 and v = 32 - y in texels, z = 0.01 z + 0.5, one
    // world unit per texel.
    struct MapRecord
    {
        std::array<uint32_t, 4> info{};
        std::array<float, 4> light{};
        std::array<float, 4> lift{};
        std::array<std::array<float, 4>, 24> rows{};
    };
    MapRecord record;
    record.info = { 0, size, gpu::FIRST_SHADOW_MAP_SLOT, scene::NONE };
    record.light = { 0.0f, 0.0f, -1.0f, 1.0f };
    record.rows[0] = { 1.0f / 32.0f, 0.0f, 0.0f, 0.0f };
    record.rows[1] = { 0.0f, 1.0f / 32.0f, 0.0f, 0.0f };
    record.rows[2] = { 0.0f, 0.0f, 0.01f, 0.5f };
    record.rows[3] = { 0.0f, 0.0f, 0.0f, 1.0f };
    const gpu::BufferHandle records = device->create_buffer({ .size = sizeof(record), .usage = { .storage = true } });
    device->write_buffer(records, 0, std::as_bytes(std::span(&record, 1)));
    device->bind_storage_buffer(gpu::SHADOW_MAPS_BINDING, records);

    // At u = 32.25 and v = 32.625 the footprint starts at texel (30, 31), fx = 0.75, fy = 0.125;
    // at u = 1.25 it starts at x = -1. Normals face the light.
    const std::array<float, 2> xs = { 0.25f, -30.75f };
    const std::array<int32_t, 2> starts = { 30, -1 };
    std::vector<std::array<float, 8>> receivers;
    receivers.reserve(xs.size());
    for (const float x : xs)
    {
        receivers.push_back({ x, -0.625f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f });
    }
    const uint64_t out_bytes = receivers.size() * sizeof(float);
    const gpu::BufferHandle inputs =
        device->create_buffer({ .size = receivers.size() * sizeof(receivers[0]), .usage = { .storage = true } });
    device->write_buffer(inputs, 0, gpu_test::bytes_of(receivers));
    const gpu::BufferHandle out =
        device->create_buffer({ .size = out_bytes, .usage = { .storage = true, .transfer_src = true } });
    const gpu::BufferHandle readback = device->create_buffer({ .size = out_bytes, .usage = { .readback = true } });
    device->bind_storage_buffer(20, inputs);
    device->bind_storage_buffer(21, out);
    const gpu::PipelineHandle probe =
        device->create_pipeline(gpu::ComputePipelineDesc{ .shader = test_shaders::shadow_probe });
    const auto count = static_cast<uint32_t>(receivers.size());
    const std::array passes = {
        gpu::Pass{ .name = "probe",
                   .accesses = { { .texture = map, .usage = gpu::Usage::Sampled },
                                 { .buffer = records, .usage = gpu::Usage::StorageRead },
                                 { .buffer = inputs, .usage = gpu::Usage::StorageRead },
                                 { .buffer = out, .usage = gpu::Usage::StorageWrite } },
                   .record =
                       [probe, count](gpu::Commands &c)
                   {
                       c.bind(probe);
                       c.dispatch(count, 1, 1);
                   } },
        gpu::Pass{ .name = "copy",
                   .accesses = { { .buffer = out, .usage = gpu::Usage::TransferSrc },
                                 { .buffer = readback, .usage = gpu::Usage::TransferDst } },
                   .record = [out, readback, out_bytes](gpu::Commands &c)
                   { c.copy_buffer(out, 0, readback, 0, out_bytes); } },
        gpu::Pass{ .name = "host read", .accesses = { { .buffer = readback, .usage = gpu::Usage::HostRead } } },
    };
    ASSERT_TRUE(device->execute(passes));
    std::array<float, 2> got{};
    std::memcpy(got.data(), device->mapped(readback).data(), sizeof(got));
    device.expect_clean();

    const double receiver = (0.01 * 1.5) + 0.5 + 0.01;
    for (size_t r = 0; r < xs.size(); ++r)
    {
        const double fx = 0.75;
        const double fy = 0.125;
        std::array<double, 4> rows{};
        for (uint32_t j = 0; j < 4; ++j)
        {
            std::array<double, 4> c{};
            for (uint32_t i = 0; i < 4; ++i)
            {
                const int32_t tx = starts.at(r) + static_cast<int32_t>(i);
                const float texel = tx < 0 ? 0.0f : depth.at(((size_t{ 31 } + j) * size) + static_cast<size_t>(tx));
                c.at(i) = receiver >= static_cast<double>(texel) ? 1.0 : 0.0;
            }
            rows.at(j) = ((1.0 - fx) * c[0]) + c[1] + c[2] + (fx * c[3]);
        }
        const double want = (((1.0 - fy) * rows[0]) + rows[1] + rows[2] + (fy * rows[3])) / 9.0;
        if (std::abs(static_cast<double>(got.at(r)) - want) > 1e-6)
        {
            ASSERT_FAIL(
                "receiver " + std::to_string(r) + ": " + std::to_string(got.at(r)) + " != " + std::to_string(want)
            );
        }
    }
    // The first receiver's footprint is neither all lit nor all shadowed.
    ASSERT_TRUE(got[0] > 0.1f && got[0] < 0.9f);
    for (const gpu::BufferHandle buffer : { records, inputs, out, readback })
    {
        device->destroy(buffer);
    }
    device->destroy(map);
}

TEST(gpu_shadows, masked_caster)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::masked_caster(*gpu);
}

TEST(gpu_shadows, derived_light)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::derived_light(*gpu);
}

// Maps render only when the casters, a map's description or the textures toggle change.
TEST(gpu_shadows, caching)
{
    const FloorBox world;
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, world.scene);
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
        static_cast<void>(gpu.render(frame));
        return rendered_maps(gpu);
    };
    const bool first = renders(f);
    if (!gpu_test::names_passes(gpu))
    {
        SKIP("the device has no timestamps, so frames name no passes");
    }
    ASSERT_TRUE(first);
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
    f.dirty.materials = true;
    f.draws[1].material = 0;
    ASSERT_TRUE(renders(f));
    f.dirty.materials = false;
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

// A frame without maps frees them; a map of another kind or size replaces the storage. The memory
// the maps hold is what the backend's target budget loses to them.
TEST(gpu_shadows, memory)
{
    const FloorBox world;
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, world.scene);
    const Shot shot{ { 0.0, 5.0, 4.0 }, { 0.0, 0.0, 0.0 } };
    frame::FrameDesc f = world.frame(shot);
    f.lights.push_back(directional({ 0.0, -1.0, 0.0 }, 1.0f));
    f.lights.push_back(point(f, { 0.0, 3.0, 0.0 }, 1.0f));
    f.lights.push_back(spot(f, { 0.0, 3.0, 0.0 }, { 0.0, -1.0, 0.0 }, 0.6f, 1.0f));
    const auto with_map = [&](uint32_t light)
    {
        frame::FrameDesc g = f;
        g.look.shadows = true;
        add_map(g, light, world.bounds);
        return g;
    };
    const frame::FrameDesc orthographic = with_map(0);
    const frame::FrameDesc cube = with_map(1);
    const frame::FrameDesc perspective = with_map(2);
    const auto held = [&](const frame::FrameDesc &frame)
    {
        static_cast<void>(gpu.render(frame));
        return gpu.limits().target_budget;
    };

    const uint64_t none = held(f);
    ASSERT_EQ(none - held(orthographic), uint64_t{ 2048 } * 2048 * 4);
    ASSERT_EQ(held(f), none);
    ASSERT_EQ(none - held(orthographic), uint64_t{ 2048 } * 2048 * 4);
    ASSERT_EQ(none - held(cube), uint64_t{ 6 } * 512 * 512 * 4);
    ASSERT_EQ(none - held(perspective), uint64_t{ 1024 } * 1024 * 4);
    ASSERT_EQ(held(f), none);
}

TEST(gpu_shadows, ground)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::ground(*gpu);
}

TEST(gpu_shadows, ground_over_the_environment)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::ground_over_the_environment(*gpu);
}

TEST(gpu_shadows, ground_pick)
{
    const gpu_test::GpuBackend gpu;
    shadow_cases::ground_pick(*gpu);
}

// The shading variant follows the frame's shadows and ground: on, off and on again on one backend
// gives the first image byte for byte, and off differs from on.
TEST(gpu_shadows, variants_follow_the_frame)
{
    const Busy busy;
    const gpu_test::GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, busy.scene);
    const frame::FrameDesc on = busy.frame(211, 137);
    frame::FrameDesc off = on;
    off.look.shadows = false;
    off.look.ground = false;
    off.shadow_maps.clear();
    for (frame::Light &light : off.lights)
    {
        light.shadow_map = scene::NONE;
    }
    off.ground.on = false;
    const std::vector<uint8_t> first = bytes_of(gpu.render(on));
    const std::vector<uint8_t> plain = bytes_of(gpu.render(off));
    ASSERT_TRUE(bytes_of(gpu.render(on)) == first);
    ASSERT_TRUE(plain != first);
}
