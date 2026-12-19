#include "tests/render/gpu_test.h"
#include "tests/test.h"

#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/gpu/vulkan/device.h"

#include "rasterminal_tests_shaders.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using gpu_test::bytes_of;
using gpu_test::Gpu;
using render::gpu::BufferHandle;
using render::gpu::Commands;
using render::gpu::ComputePipelineDesc;
using render::gpu::Device;
using render::gpu::Format;
using render::gpu::Pass;
using render::gpu::PipelineHandle;
using render::gpu::RasterPipelineDesc;
using render::gpu::SpecConstant;
using render::gpu::TextureHandle;
using render::gpu::Usage;

namespace
{
    std::vector<uint32_t> read_words(const Device &device, BufferHandle readback, size_t count)
    {
        const auto mapped = device.mapped(readback);
        std::vector<uint32_t> words(count);
        std::memcpy(words.data(), mapped.data(), count * sizeof(uint32_t));
        return words;
    }

    BufferHandle readback_buffer(Device &device, uint64_t size)
    {
        return device.create_buffer({ .size = size, .usage = { .readback = true }, .name = "readback" });
    }

    // Copies `size` bytes of `source` into `readback` and makes them visible to the host.
    Pass read_back(BufferHandle source, BufferHandle readback, uint64_t size)
    {
        return { .name = "read back",
                 .accesses = { { .buffer = source, .usage = Usage::TransferSrc },
                               { .buffer = readback, .usage = Usage::TransferDst } },
                 .record = [=](Commands &c) { c.copy_buffer(source, 0, readback, 0, size); } };
    }

    Pass host_read(BufferHandle readback)
    {
        return { .name = "host read", .accesses = { { .buffer = readback, .usage = Usage::HostRead } } };
    }

    // Packs RGBA in [0, 1] as push constants: color, then two words the raster shaders ignore.
    std::array<std::byte, 24> color_push(float r, float g, float b, float a)
    {
        const std::array<float, 4> color = { r, g, b, a };
        std::array<std::byte, 24> bytes{};
        std::memcpy(bytes.data(), color.data(), sizeof(color));
        return bytes;
    }
} // namespace

TEST(gpu_layer, device_reports_its_limits)
{
    const Gpu gpu;
    ASSERT_FALSE(gpu->info().name.empty());
    ASSERT_TRUE(gpu->info().texture_slots >= 1024);
    ASSERT_TRUE(gpu->info().sampler_slots >= 16);
    ASSERT_TRUE(gpu->info().max_texture_size >= 4096);
    // The spec's minimum storage buffer range; lavapipe reports exactly this.
    ASSERT_TRUE(gpu->info().max_buffer_bytes >= (uint64_t{ 1 } << 27U));
    ASSERT_TRUE(gpu->info().memory_budget > 0);
    gpu.expect_clean();
}

TEST(gpu_layer, buffer_writes_reach_a_readback_buffer)
{
    const Gpu gpu;
    std::vector<uint32_t> values(1000);
    for (size_t i = 0; i < values.size(); i++)
    {
        values[i] = static_cast<uint32_t>(i * 7);
    }
    const uint64_t size = values.size() * sizeof(uint32_t);
    const BufferHandle storage =
        gpu->create_buffer({ .size = size, .usage = { .storage = true, .transfer_src = true } });
    const BufferHandle readback = readback_buffer(*gpu, size);
    gpu->write_buffer(storage, 0, bytes_of(values));
    const std::array passes = { read_back(storage, readback, size), host_read(readback) };
    ASSERT_TRUE(gpu->execute(passes));
    ASSERT_TRUE(read_words(*gpu, readback, values.size()) == values);
    gpu.expect_clean();
}

TEST(gpu_layer, writes_larger_than_the_staging_ring_arrive_whole)
{
    // Three 8 MiB writes overflow the 16 MiB ring, so the first is flushed before the others.
    const Gpu gpu;
    const size_t words = size_t{ 2 } << 20U;
    const uint64_t part = words * sizeof(uint32_t);
    const BufferHandle storage =
        gpu->create_buffer({ .size = part * 3, .usage = { .storage = true, .transfer_src = true } });
    const BufferHandle readback = readback_buffer(*gpu, part * 3);
    for (uint32_t k = 0; k < 3; k++)
    {
        const std::vector<uint32_t> values(words, k + 1);
        gpu->write_buffer(storage, part * k, bytes_of(values));
    }
    const std::array passes = { read_back(storage, readback, part * 3), host_read(readback) };
    ASSERT_TRUE(gpu->execute(passes));
    const auto all = read_words(*gpu, readback, words * 3);
    for (uint32_t k = 0; k < 3; k++)
    {
        ASSERT_EQ(all[k * words], k + 1);
        ASSERT_EQ(all[((k + 1) * words) - 1], k + 1);
    }
    gpu.expect_clean();
}

// Only textures pass through the ring on Metal, where buffer writes land in place.
TEST(gpu_layer, texture_writes_larger_than_the_staging_ring_arrive_whole)
{
    // Three 8 MiB levels overflow the 16 MiB ring, so the first are flushed before the last.
    const Gpu gpu;
    const uint32_t width = 2048;
    const uint32_t height = 1024;
    const size_t words = size_t{ width } * height;
    const uint64_t part = words * sizeof(uint32_t);
    std::vector<TextureHandle> textures;
    for (uint32_t k = 0; k < 3; k++)
    {
        textures.push_back(gpu->create_texture(
            { .width = width, .height = height, .usage = { .sampled = true, .transfer_src = true } }
        ));
        gpu->write_texture(textures.back(), 0, 0, bytes_of(std::vector<uint32_t>(words, k + 1)));
    }
    const BufferHandle readback = readback_buffer(*gpu, part * 3);
    Pass copy{ .name = "copy",
               .accesses = { { .buffer = readback, .usage = Usage::TransferDst } },
               .record = [&](Commands &c)
               {
                   for (uint32_t k = 0; k < 3; k++)
                   {
                       c.copy_texture_to_buffer(textures[k], 0, readback, part * k);
                   }
               } };
    for (const TextureHandle texture : textures)
    {
        copy.accesses.push_back({ .texture = texture, .usage = Usage::TransferSrc });
    }
    const std::array passes = { copy, host_read(readback) };
    ASSERT_TRUE(gpu->execute(passes));
    const auto all = read_words(*gpu, readback, words * 3);
    for (uint32_t k = 0; k < 3; k++)
    {
        ASSERT_EQ(all[k * words], k + 1);
        ASSERT_EQ(all[((k + 1) * words) - 1], k + 1);
    }
    gpu.expect_clean();
}

TEST(gpu_layer, writes_outside_a_resource_throw)
{
    const Gpu gpu;
    const BufferHandle storage = gpu->create_buffer({ .size = 16, .usage = { .storage = true } });
    const std::vector<uint32_t> five(5, 0);
    bool threw = false;
    try
    {
        gpu->write_buffer(storage, 0, bytes_of(five));
    }
    catch (const std::out_of_range &)
    {
        threw = true;
    }
    ASSERT_TRUE(threw);

    // A texture write is one whole level: 2x2 at level 1 of a 4x4 texture.
    const TextureHandle texture =
        gpu->create_texture({ .width = 4, .height = 4, .levels = 2, .usage = { .sampled = true } });
    threw = false;
    try
    {
        gpu->write_texture(texture, 1, 0, bytes_of(std::vector<uint32_t>(16, 0)));
    }
    catch (const std::invalid_argument &)
    {
        threw = true;
    }
    ASSERT_TRUE(threw);
    gpu.expect_clean();
}

TEST(gpu_layer, texture_levels_upload_and_copy_back)
{
    const Gpu gpu;
    const TextureHandle texture =
        gpu->create_texture({ .width = 4, .height = 4, .levels = 2, .usage = { .sampled = true, .transfer_src = true } }
        );
    const std::vector<uint32_t> level1 = { 0x11223344U, 0x55667788U, 0x99aabbccU, 0xddeeff00U };
    gpu->write_texture(texture, 1, 0, bytes_of(level1));
    const BufferHandle readback = readback_buffer(*gpu, 16);
    const std::array passes = {
        Pass{ .name = "copy",
              .accesses = { { .texture = texture, .usage = Usage::TransferSrc, .level = 1 },
                            { .buffer = readback, .usage = Usage::TransferDst } },
              .record = [=](Commands &c) { c.copy_texture_to_buffer(texture, 1, readback, 0); } },
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    ASSERT_TRUE(read_words(*gpu, readback, 4) == level1);
    gpu.expect_clean();
}

TEST(gpu_layer, compute_reads_push_and_specialization_constants)
{
    const Gpu gpu;
    const std::array constants = { SpecConstant{ .id = 0, .value = 7 } };
    const PipelineHandle fill = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::layer_fill,
        .constants = constants,
        .push_constant_bytes = 24,
    });
    const uint32_t count = 100;
    const BufferHandle values =
        gpu->create_buffer({ .size = count * sizeof(uint32_t), .usage = { .storage = true, .transfer_src = true } });
    const BufferHandle readback = readback_buffer(*gpu, count * sizeof(uint32_t));
    gpu->bind_storage_buffer(0, values);

    std::array<std::byte, 24> push{};
    const std::array<uint32_t, 2> words = { count, 3 };
    std::memcpy(push.data() + 16, words.data(), sizeof(words));
    const std::array passes = {
        Pass{ .name = "fill",
              .accesses = { { .buffer = values, .usage = Usage::StorageWrite } },
              .record =
                  [&](Commands &c)
              {
                  c.bind(fill);
                  c.push_constants(push);
                  c.dispatch((count + 63) / 64, 1, 1);
              } },
        read_back(values, readback, count * sizeof(uint32_t)),
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    const auto result = read_words(*gpu, readback, count);
    for (uint32_t i = 0; i < count; i++)
    {
        ASSERT_EQ(result[i], (i * 3) + 7);
    }
    gpu.expect_clean();
}

TEST(gpu_layer, raster_ndc_up_is_the_top_row)
{
    // The layer flips the viewport so +y in NDC is up, as in Metal (layer.h). The triangle
    // covers y >= 0, so the top half of the target is drawn and the bottom half keeps the clear.
    const Gpu gpu;
    gpu_test::skip_without_raster(*gpu);
    const uint32_t size = 8;
    const TextureHandle target =
        gpu->create_texture({ .width = size, .height = size, .usage = { .color_target = true, .transfer_src = true } });
    const PipelineHandle draw = gpu->create_pipeline(RasterPipelineDesc{
        .vertex = test_shaders::layer_upper_half,
        .fragment = test_shaders::layer_solid,
        .push_constant_bytes = 24,
        .depth_test = false,
        .depth_write = false,
        .color_formats = { Format::RGBA8Unorm },
        .depth_format = std::nullopt,
    });
    const BufferHandle indices = gpu->create_buffer({ .size = 12, .usage = { .index = true } });
    gpu->write_buffer(indices, 0, bytes_of(std::vector<uint32_t>{ 0, 1, 2 }));
    const BufferHandle arguments = gpu->create_buffer({ .size = 20, .usage = { .indirect = true } });
    gpu->write_buffer(arguments, 0, bytes_of(std::vector<uint32_t>{ 3, 1, 0, 0, 0 }));
    const BufferHandle readback = readback_buffer(*gpu, uint64_t{ size } * size * 4);
    const auto push = color_push(1.0f, 0.0f, 0.0f, 1.0f);

    const std::array passes = {
        Pass{ .name = "draw",
              .accesses = { { .buffer = indices, .usage = Usage::Index },
                            { .buffer = arguments, .usage = Usage::Indirect } },
              .color_targets = { { .texture = target, .clear = { 0.0f, 0.0f, 1.0f, 1.0f } } },
              .record =
                  [&](Commands &c)
              {
                  c.bind(draw);
                  c.push_constants(push);
                  c.bind_index_buffer(indices, 0);
                  c.draw_indexed_indirect(arguments, 0, 1);
              } },
        Pass{ .name = "copy",
              .accesses = { { .texture = target, .usage = Usage::TransferSrc },
                            { .buffer = readback, .usage = Usage::TransferDst } },
              .record = [=](Commands &c) { c.copy_texture_to_buffer(target, 0, readback, 0); } },
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    const auto pixels = read_words(*gpu, readback, size_t{ size } * size);
    const uint32_t red = 0xff0000ffU; // RGBA8 bytes r, g, b, a read as a little-endian word
    const uint32_t blue = 0xffff0000U;
    ASSERT_EQ(pixels[0], red);
    const size_t row = size;
    ASSERT_EQ(pixels[(row * row) - 1], blue);
    ASSERT_EQ(pixels[((row / 2) - 1) * row], red);
    ASSERT_EQ(pixels[(row / 2) * row], blue);
    gpu.expect_clean();
}

TEST(gpu_layer, timings_name_every_pass)
{
    const Gpu gpu;
    if (!gpu->info().timestamps)
    {
        SKIP("the device has no timestamps");
    }
    const BufferHandle storage = gpu->create_buffer({ .size = 64, .usage = { .storage = true, .transfer_src = true } });
    const BufferHandle readback = readback_buffer(*gpu, 64);
    const std::array passes = {
        Pass{ .name = "clear",
              .accesses = { { .buffer = storage, .usage = Usage::TransferDst } },
              .record = [=](Commands &c) { c.fill_buffer(storage, 0, 64, 5); } },
        read_back(storage, readback, 64),
    };
    ASSERT_TRUE(gpu->execute(passes));
    ASSERT_EQ(gpu->timings().size(), size_t{ 2 });
    ASSERT_TRUE(std::string_view(gpu->timings()[0].pass) == "clear");
    ASSERT_TRUE(gpu->timings()[1].ms >= 0.0);
    gpu.expect_clean();
}

TEST(gpu_layer, fill_buffer_sets_every_byte_of_its_range)
{
    const Gpu gpu;
    const BufferHandle storage = gpu->create_buffer({ .size = 32, .usage = { .storage = true, .transfer_src = true } });
    std::vector<uint8_t> bytes(32);
    for (size_t i = 0; i < bytes.size(); i++)
    {
        bytes[i] = static_cast<uint8_t>(i + 1);
    }
    gpu->write_buffer(storage, 0, bytes_of(bytes));
    const BufferHandle readback = readback_buffer(*gpu, 32);
    const std::array passes = {
        Pass{ .name = "fill",
              .accesses = { { .buffer = storage, .usage = Usage::TransferDst } },
              .record = [=](Commands &c) { c.fill_buffer(storage, 4, 16, 0xAB); } },
        read_back(storage, readback, 32),
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    const auto mapped = gpu->mapped(readback);
    for (size_t i = 0; i < bytes.size(); i++)
    {
        const uint8_t want = i >= 4 && i < 20 ? 0xAB : bytes[i];
        ASSERT_EQ(static_cast<uint8_t>(mapped[i]), want);
    }
    gpu.expect_clean();
}

TEST(gpu_layer, a_dispatch_with_a_zero_dimension_is_a_no_op)
{
    const Gpu gpu;
    const PipelineHandle fill = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::layer_fill,
        .push_constant_bytes = 24,
    });
    const uint32_t count = 64;
    const BufferHandle values =
        gpu->create_buffer({ .size = count * sizeof(uint32_t), .usage = { .storage = true, .transfer_src = true } });
    const std::vector<uint32_t> before(count, 0x12345678U);
    gpu->write_buffer(values, 0, bytes_of(before));
    const BufferHandle readback = readback_buffer(*gpu, count * sizeof(uint32_t));
    gpu->bind_storage_buffer(0, values);
    std::array<std::byte, 24> push{};
    const std::array<uint32_t, 2> words = { count, 3 };
    std::memcpy(push.data() + 16, words.data(), sizeof(words));
    const std::array passes = {
        Pass{ .name = "fill nothing",
              .accesses = { { .buffer = values, .usage = Usage::StorageWrite } },
              .record =
                  [&](Commands &c)
              {
                  c.bind(fill);
                  c.push_constants(push);
                  c.dispatch(0, 1, 1);
                  c.dispatch(1, 0, 1);
                  c.dispatch(1, 1, 0);
              } },
        read_back(values, readback, count * sizeof(uint32_t)),
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    ASSERT_TRUE(read_words(*gpu, readback, count) == before);
    gpu.expect_clean();
}

namespace
{
    // What the command rule cases record with, on one device.
    struct RuleKit
    {
        PipelineHandle fill;     // compute, 24 bytes of push constants
        PipelineHandle draw;     // raster into `target`, 24 bytes of push constants
        PipelineHandle depth;    // raster, writes depth only
        PipelineHandle no_push;  // compute without push constants
        BufferHandle storage;    // 64 bytes, also bound at storage binding 0
        BufferHandle indices;    // three indices
        BufferHandle arguments;  // one indexed draw record
        TextureHandle target;    // 8x8 RGBA8
        TextureHandle depth_map; // 8x8 D32
    };

    RuleKit rule_kit(Device &device)
    {
        RuleKit kit;
        kit.fill = device.create_pipeline(ComputePipelineDesc{
            .shader = test_shaders::layer_fill,
            .push_constant_bytes = 24,
        });
        kit.no_push = device.create_pipeline(ComputePipelineDesc{ .shader = test_shaders::layer_fill });
        if (gpu_test::runs_raster(device))
        {
            kit.draw = device.create_pipeline(RasterPipelineDesc{
                .vertex = test_shaders::layer_upper_half,
                .fragment = test_shaders::layer_solid,
                .push_constant_bytes = 24,
                .depth_test = false,
                .depth_write = false,
                .color_formats = { Format::RGBA8Unorm },
                .depth_format = std::nullopt,
            });
            kit.depth = device.create_pipeline(RasterPipelineDesc{ .vertex = test_shaders::layer_upper_half });
        }
        kit.storage =
            device.create_buffer({ .size = 64, .usage = { .storage = true, .index = true, .transfer_src = true } });
        device.bind_storage_buffer(0, kit.storage);
        kit.indices = device.create_buffer({ .size = 12, .usage = { .index = true } });
        device.write_buffer(kit.indices, 0, bytes_of(std::vector<uint32_t>{ 0, 1, 2 }));
        kit.arguments = device.create_buffer({ .size = 20, .usage = { .indirect = true } });
        device.write_buffer(kit.arguments, 0, bytes_of(std::vector<uint32_t>{ 3, 1, 0, 0, 0 }));
        kit.target =
            device.create_texture({ .width = 8, .height = 8, .usage = { .color_target = true, .transfer_src = true } });
        kit.depth_map = device.create_texture(
            { .format = Format::D32Float, .width = 8, .height = 8, .usage = { .depth_target = true } }
        );
        return kit;
    }

    Pass compute_pass(const RuleKit &kit, std::function<void(Commands &)> record)
    {
        return { .name = "compute",
                 .accesses = { { .buffer = kit.storage, .usage = Usage::StorageReadWrite } },
                 .record = std::move(record) };
    }

    Pass raster_pass(const RuleKit &kit, std::function<void(Commands &)> record)
    {
        return { .name = "raster",
                 .accesses = { { .buffer = kit.indices, .usage = Usage::Index },
                               { .buffer = kit.arguments, .usage = Usage::Indirect } },
                 .color_targets = { { .texture = kit.target } },
                 .record = std::move(record) };
    }

    struct RuleCase
    {
        const char *name;
        std::function<std::vector<Pass>(const RuleKit &)> passes;
    };

    // Whether a fresh device still runs a compute frame and reads its result back.
    void expect_a_frame_renders()
    {
        const Gpu gpu;
        const RuleKit kit = rule_kit(*gpu);
        const BufferHandle readback = readback_buffer(*gpu, 64);
        std::array<std::byte, 24> push{};
        const std::array<uint32_t, 2> words = { 16, 2 };
        std::memcpy(push.data() + 16, words.data(), sizeof(words));
        const std::array passes = {
            compute_pass(
                kit,
                [&](Commands &c)
                {
                    c.bind(kit.fill);
                    c.push_constants(push);
                    c.dispatch(1, 1, 1);
                }
            ),
            read_back(kit.storage, readback, 64),
            host_read(readback),
        };
        ASSERT_TRUE(gpu->execute(passes));
        const auto result = read_words(*gpu, readback, 16);
        for (uint32_t i = 0; i < 16; i++)
        {
            ASSERT_EQ(result[i], i * 2);
        }
        gpu.expect_clean();
    }
} // namespace

// Commands that break layer.h's pass-kind and order rules throw before reaching the API. The
// recorder ends its render scope on the way out, so validation sees nothing; the device then
// reports itself lost, and a new one works.
TEST(gpu_layer, commands_against_the_pass_rules_throw)
{
    const std::array<std::byte, 24> push{};
    const auto single = [](Pass pass) { return std::vector<Pass>{ std::move(pass) }; };
    const std::vector<RuleCase> cases = {
        { "draw_indirect in a compute pass", [&](const RuleKit &k)
          { return single(compute_pass(k, [=](Commands &c) { c.draw_indirect(k.arguments, 0, 1); })); } },
        { "draw_indexed_indirect in a compute pass", [&](const RuleKit &k)
          { return single(compute_pass(k, [=](Commands &c) { c.draw_indexed_indirect(k.arguments, 0, 1); })); } },
        { "set_scissor in a compute pass",
          [&](const RuleKit &k) { return single(compute_pass(k, [](Commands &c) { c.set_scissor(0, 0, 1, 1); })); } },
        { "dispatch in a raster pass",
          [&](const RuleKit &k)
          {
              return single(raster_pass(
                  k,
                  [=](Commands &c)
                  {
                      c.bind(k.draw);
                      c.push_constants(push);
                      c.dispatch(1, 1, 1);
                  }
              ));
          } },
        { "fill_buffer in a raster pass", [&](const RuleKit &k)
          { return single(raster_pass(k, [=](Commands &c) { c.fill_buffer(k.storage, 0, 4, 0); })); } },
        { "copy_buffer in a raster pass", [&](const RuleKit &k)
          { return single(raster_pass(k, [=](Commands &c) { c.copy_buffer(k.storage, 0, k.storage, 4, 4); })); } },
        { "copy_texture_to_buffer in a raster pass",
          [&](const RuleKit &k) {
              return single(raster_pass(k, [=](Commands &c) { c.copy_texture_to_buffer(k.target, 0, k.storage, 0); }));
          } },
        { "push_constants before a bind",
          [&](const RuleKit &k) { return single(compute_pass(k, [=](Commands &c) { c.push_constants(push); })); } },
        { "dispatch before a bind",
          [&](const RuleKit &k) { return single(compute_pass(k, [](Commands &c) { c.dispatch(1, 1, 1); })); } },
        { "a draw before a bind", [&](const RuleKit &k)
          { return single(raster_pass(k, [=](Commands &c) { c.draw_indirect(k.arguments, 0, 1); })); } },
        { "a bind in an earlier pass",
          [&](const RuleKit &k)
          {
              return std::vector<Pass>{
                  compute_pass(k, [=](Commands &c) { c.bind(k.no_push); }),
                  compute_pass(k, [](Commands &c) { c.dispatch(1, 1, 1); }),
              };
          } },
        { "dispatch with push constants owed",
          [&](const RuleKit &k)
          {
              return single(compute_pass(
                  k,
                  [=](Commands &c)
                  {
                      c.bind(k.fill);
                      c.dispatch(1, 1, 1);
                  }
              ));
          } },
        { "dispatch after a bind discarded the push constants",
          [&](const RuleKit &k)
          {
              return single(compute_pass(
                  k,
                  [=](Commands &c)
                  {
                      c.bind(k.fill);
                      c.push_constants(push);
                      c.bind(k.fill);
                      c.dispatch(1, 1, 1);
                  }
              ));
          } },
        { "a draw with push constants owed",
          [&](const RuleKit &k)
          {
              return single(raster_pass(
                  k,
                  [=](Commands &c)
                  {
                      c.bind(k.draw);
                      c.draw_indirect(k.arguments, 0, 1);
                  }
              ));
          } },
        { "an indexed draw without bind_index_buffer",
          [&](const RuleKit &k)
          {
              return single(raster_pass(
                  k,
                  [=](Commands &c)
                  {
                      c.bind(k.draw);
                      c.push_constants(push);
                      c.draw_indexed_indirect(k.arguments, 0, 1);
                  }
              ));
          } },
        { "an indexed draw after bind_index_buffer in an earlier pass",
          [&](const RuleKit &k)
          {
              return std::vector<Pass>{
                  raster_pass(k, [=](Commands &c) { c.bind_index_buffer(k.indices, 0); }),
                  raster_pass(
                      k,
                      [=](Commands &c)
                      {
                          c.bind(k.draw);
                          c.push_constants(push);
                          c.draw_indexed_indirect(k.arguments, 0, 1);
                      }
                  ),
              };
          } },
        { "copy_texture_to_buffer at an offset inside a texel",
          [&](const RuleKit &k)
          {
              return single(Pass{ .name = "copy",
                                  .accesses = { { .texture = k.target, .usage = Usage::TransferSrc },
                                                { .buffer = k.storage, .usage = Usage::TransferDst } },
                                  .record = [=](Commands &c) { c.copy_texture_to_buffer(k.target, 0, k.storage, 2); } }
              );
          } },
        { "fill_buffer at an unaligned offset", [&](const RuleKit &k)
          { return single(compute_pass(k, [=](Commands &c) { c.fill_buffer(k.storage, 2, 4, 0); })); } },
        { "fill_buffer of an unaligned size", [&](const RuleKit &k)
          { return single(compute_pass(k, [=](Commands &c) { c.fill_buffer(k.storage, 0, 6, 0); })); } },
        { "a depth-writing bind on read-only depth",
          [&](const RuleKit &k)
          {
              return single(Pass{ .name = "read-only depth",
                                  .depth_target = render::gpu::DepthTarget{ .texture = k.depth_map, .read_only = true },
                                  .record = [=](Commands &c) { c.bind(k.depth); } });
          } },
    };
    for (const RuleCase &rule : cases)
    {
        {
            const Gpu gpu;
            const RuleKit kit = rule_kit(*gpu);
            const std::vector<Pass> passes = rule.passes(kit);
            const auto has_targets = [](const Pass &pass)
            { return !pass.color_targets.empty() || pass.depth_target.has_value(); };
            if (!gpu_test::runs_raster(*gpu) && std::ranges::any_of(passes, has_targets))
            {
                continue;
            }
            bool threw = false;
            try
            {
                (void)gpu->execute(passes);
            }
            catch (const std::invalid_argument &)
            {
                threw = true;
            }
            if (!threw)
            {
                ASSERT_FAIL(std::string(rule.name) + " did not throw");
            }
            gpu.expect_clean();
            ASSERT_TRUE(!gpu->execute(single(compute_pass(kit, [](Commands &) {}))));
        }
        expect_a_frame_renders();
    }
}

TEST(gpu_layer, rgba16_textures_stay_unorm_where_the_device_filters_them)
{
    render::gpu::DeviceInfo with;
    with.filters_rgba16_unorm = true;
    const render::gpu::DeviceInfo without;
    prep::PreparedImage image;
    image.format = prep::TexelFormat::RGBA16;
    ASSERT_EQ(render::gpu::texture_format(image, with), Format::RGBA16Unorm);
    ASSERT_EQ(render::gpu::texture_format(image, without), Format::RGBA16Float);
    for (const prep::TexelFormat wide : { prep::TexelFormat::RGBA16F, prep::TexelFormat::RGBA32F })
    {
        image.format = wide;
        ASSERT_EQ(render::gpu::texture_format(image, with), Format::RGBA16Float);
        ASSERT_EQ(render::gpu::texture_format(image, without), Format::RGBA16Float);
    }
    image.format = prep::TexelFormat::RGBA8;
    const std::array<std::array<bool, 2>, 3> reads = { { { true, false }, { false, true }, { true, true } } };
    for (const std::array<bool, 2> &read : reads)
    {
        image.srgb = read[0];
        image.linear = read[1];
        const Format expected = read[1] ? Format::RGBA8Unorm : Format::RGBA8Srgb;
        ASSERT_EQ(render::gpu::texture_format(image, with), expected);
        ASSERT_EQ(render::gpu::texture_format(image, without), expected);
    }
}

// Values one 16-bit step apart just below 1, which RGBA16F would round to the same half, read
// back as themselves through a linear filter.
TEST(gpu_layer, rgba16_unorm_samples_keep_sixteen_bits)
{
    const Gpu gpu;
    if (!gpu->info().filters_rgba16_unorm)
    {
        SKIP("the device does not filter RGBA16Unorm linearly");
    }
    prep::PreparedImage image;
    image.format = prep::TexelFormat::RGBA16;
    ASSERT_EQ(render::gpu::texture_format(image, gpu->info()), Format::RGBA16Unorm);
    constexpr uint32_t width = 4;
    std::vector<uint16_t> texels;
    for (uint32_t x = 0; x < width; ++x)
    {
        const auto top = static_cast<uint16_t>(65535 - width + 1 + x);
        texels.insert(
            texels.end(), { top, static_cast<uint16_t>(top - width), static_cast<uint16_t>(top - (2 * width)), 65535 }
        );
    }
    ASSERT_EQ(prep::float_to_half(65534.0f / 65535.0f), prep::float_to_half(1.0f));

    const TextureHandle texture =
        gpu->create_texture({ .format = Format::RGBA16Unorm, .width = width, .height = 1, .usage = { .sampled = true } }
        );
    gpu->write_texture(texture, 0, 0, bytes_of(texels));
    gpu->set_texture_slot(0, texture, render::gpu::View::Default);
    gpu->set_sampler_slot(0, gpu->create_sampler({ .mip = render::gpu::Filter::Nearest }));
    const PipelineHandle sample = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::layer_sample_row,
        .push_constant_bytes = 24,
    });
    const uint64_t bytes = uint64_t{ width } * 16;
    const BufferHandle values =
        gpu->create_buffer({ .size = bytes, .usage = { .storage = true, .transfer_src = true } });
    const BufferHandle readback = readback_buffer(*gpu, bytes);
    gpu->bind_storage_buffer(0, values);
    std::array<std::byte, 24> push{};
    std::memcpy(push.data() + 16, &width, sizeof(width));
    const std::array passes = {
        Pass{ .name = "sample",
              .accesses = { { .texture = texture, .usage = Usage::Sampled },
                            { .buffer = values, .usage = Usage::StorageWrite } },
              .record =
                  [&](Commands &c)
              {
                  c.bind(sample);
                  c.push_constants(push);
                  c.dispatch(1, 1, 1);
              } },
        read_back(values, readback, bytes),
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    const std::vector<uint32_t> words = read_words(*gpu, readback, size_t{ width } * 4);
    for (size_t i = 0; i < words.size(); ++i)
    {
        const auto got = static_cast<double>(std::bit_cast<float>(words[i]));
        const double want = texels[i] / 65535.0;
        if (std::abs(got - want) > 0.25 / 65535.0)
        {
            ASSERT_FAIL(
                "value " + std::to_string(i) + " reads " + std::to_string(got) + ", want " + std::to_string(want)
            );
        }
    }
    gpu.expect_clean();
}

// The backend tells a lost device from other failures by this type alone (render::DeviceLost).
TEST(gpu_layer, check_result_reports_a_lost_device_as_device_lost_error)
{
    bool lost = false;
    try
    {
        render::gpu::vulkan::check_result(VK_ERROR_DEVICE_LOST, "vkQueueSubmit");
    }
    catch (const render::gpu::DeviceLostError &e)
    {
        lost = std::string(e.what()).find("vkQueueSubmit") != std::string::npos;
    }
    ASSERT_TRUE(lost);

    std::string message;
    try
    {
        render::gpu::vulkan::check_result(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory");
    }
    catch (const render::gpu::DeviceLostError &)
    {
        ASSERT_FAIL("an out-of-memory result was reported as a lost device");
    }
    catch (const std::runtime_error &e)
    {
        message = e.what();
    }
    if (message != "vkAllocateMemory failed (VK_ERROR_OUT_OF_DEVICE_MEMORY)")
    {
        ASSERT_FAIL("unexpected message '" + message + "'");
    }
    render::gpu::vulkan::check_result(VK_SUCCESS, "vkDeviceWaitIdle");
}

namespace
{
    // layer_fill's push constants: values[i] = i * multiplier + the bias constant, for i < count.
    std::array<std::byte, 24> fill_push(uint32_t count, uint32_t multiplier)
    {
        std::array<std::byte, 24> push{};
        const std::array<uint32_t, 2> words = { count, multiplier };
        std::memcpy(push.data() + 16, words.data(), sizeof(words));
        return push;
    }

    PipelineHandle fill_pipeline(Device &device)
    {
        return device.create_pipeline(ComputePipelineDesc{
            .shader = test_shaders::layer_fill,
            .push_constant_bytes = 24,
        });
    }

    // A pass that writes values[i] = i * multiplier for i < count into `values`, bound at
    // storage binding 0. The shader only writes, but the binding is read-write, and validation
    // layer 1.3.275 (CI's arm runners) counts such a binding as read as well.
    Pass fill_pass(PipelineHandle fill, BufferHandle values, uint32_t count, uint32_t multiplier)
    {
        return { .name = "fill",
                 .accesses = { { .buffer = values, .usage = Usage::StorageReadWrite } },
                 .record = [=](Commands &c)
                 {
                     c.bind(fill);
                     c.push_constants(fill_push(count, multiplier));
                     c.dispatch((count + 63) / 64, 1, 1);
                 } };
    }

    // Large enough that a pass running ahead of the one it depends on reads stale words.
    constexpr uint32_t CHAIN_WORDS = 1U << 20U;
    // What buffers hold before the passes run, so stale data shows.
    constexpr uint32_t STALE = 0xdeadbeefU;

    BufferHandle stale_buffer(Device &device, uint64_t words, bool storage)
    {
        const BufferHandle buffer = device.create_buffer({ .size = words * sizeof(uint32_t),
                                                           .usage = { .storage = storage, .transfer_src = true } });
        device.write_buffer(buffer, 0, bytes_of(std::vector<uint32_t>(words, STALE)));
        return buffer;
    }

    void expect_multiples(const std::vector<uint32_t> &values, uint32_t multiplier)
    {
        for (size_t i = 0; i < values.size(); i++)
        {
            if (values[i] != static_cast<uint32_t>(i) * multiplier)
            {
                ASSERT_FAIL(
                    "word " + std::to_string(i) + " is " + std::to_string(values[i]) + ", want " +
                    std::to_string(static_cast<uint32_t>(i) * multiplier)
                );
            }
        }
    }

    // Samples texture slot 0 through sampler slot 0 at the centers of `width` texels of a one-row
    // texture, and returns four floats per texel.
    std::vector<float> sample_row(Device &device, PipelineHandle sample, TextureHandle texture, uint32_t width)
    {
        const uint64_t bytes = uint64_t{ width } * 16;
        const BufferHandle values =
            device.create_buffer({ .size = bytes, .usage = { .storage = true, .transfer_src = true } });
        const BufferHandle readback = readback_buffer(device, bytes);
        device.bind_storage_buffer(0, values);
        const std::array passes = {
            Pass{ .name = "sample",
                  .accesses = { { .texture = texture, .usage = Usage::Sampled },
                                { .buffer = values, .usage = Usage::StorageWrite } },
                  .record =
                      [=](Commands &c)
                  {
                      c.bind(sample);
                      c.push_constants(fill_push(width, 0));
                      c.dispatch((width + 63) / 64, 1, 1);
                  } },
            read_back(values, readback, bytes),
            host_read(readback),
        };
        if (!device.execute(passes))
        {
            ASSERT_FAIL("the device was lost");
        }
        std::vector<float> texels(size_t{ width } * 4);
        std::memcpy(texels.data(), device.mapped(readback).data(), bytes);
        device.destroy(values);
        device.destroy(readback);
        return texels;
    }
} // namespace

// Each view of an RGBA8 texture with both views reads the same bytes, decoded as sRGB or not.
TEST(gpu_layer, both_views_of_a_texture_read_through_their_slots)
{
    const Gpu gpu;
    const std::array<uint8_t, 4> bytes = { 128, 64, 255, 128 };
    const TextureHandle texture = gpu->create_texture(
        { .format = Format::RGBA8Unorm, .width = 1, .height = 1, .usage = { .sampled = true }, .both_views = true }
    );
    gpu->write_texture(texture, 0, 0, std::as_bytes(std::span(bytes)));
    gpu->set_sampler_slot(
        0, gpu->create_sampler({ .mag = render::gpu::Filter::Nearest,
                                 .min = render::gpu::Filter::Nearest,
                                 .mip = render::gpu::Filter::Nearest })
    );
    const PipelineHandle sample = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::layer_sample_row,
        .push_constant_bytes = 24,
    });
    const auto srgb_decode = [](double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); };
    for (const render::gpu::View view : { render::gpu::View::Srgb, render::gpu::View::Linear })
    {
        gpu->set_texture_slot(0, texture, view);
        const std::vector<float> texel = sample_row(*gpu, sample, texture, 1);
        for (size_t ch = 0; ch < 4; ch++)
        {
            const double encoded = bytes[ch] / 255.0;
            // Alpha is never sRGB-encoded.
            const double want = view == render::gpu::View::Srgb && ch < 3 ? srgb_decode(encoded) : encoded;
            if (std::abs(static_cast<double>(texel[ch]) - want) > 1e-3)
            {
                ASSERT_FAIL(
                    std::string(view == render::gpu::View::Srgb ? "sRGB" : "linear") + " channel " +
                    std::to_string(ch) + " reads " + std::to_string(texel[ch]) + ", want " + std::to_string(want)
                );
            }
        }
    }
    gpu.expect_clean();
}

// A pass switches between dispatches and transfers as its commands need, and each of them runs.
TEST(gpu_layer, a_pass_mixes_dispatches_and_transfers)
{
    const Gpu gpu;
    const PipelineHandle fill = fill_pipeline(*gpu);
    const uint32_t count = 256;
    const uint64_t bytes = uint64_t{ count } * sizeof(uint32_t);
    const BufferHandle values = stale_buffer(*gpu, count, true);
    const BufferHandle source =
        gpu->create_buffer({ .size = bytes, .usage = { .storage = true, .transfer_src = true } });
    std::vector<uint32_t> copied(count);
    for (uint32_t i = 0; i < count; i++)
    {
        copied[i] = (i * 2654435761U) ^ 0x5a5a5a5aU;
    }
    gpu->write_buffer(source, 0, bytes_of(copied));
    const BufferHandle duplicate = stale_buffer(*gpu, count, false);
    const BufferHandle filled = stale_buffer(*gpu, count, false);
    gpu->bind_storage_buffer(0, values);
    const BufferHandle readback = readback_buffer(*gpu, bytes * 3);
    // `values` is read-write for the reason fill_pass gives.
    const std::array passes = {
        Pass{ .name = "mixed",
              .accesses = { { .buffer = values, .usage = Usage::StorageReadWrite },
                            { .buffer = source, .usage = Usage::TransferSrc },
                            { .buffer = duplicate, .usage = Usage::TransferDst },
                            { .buffer = filled, .usage = Usage::TransferDst } },
              .record =
                  [&](Commands &c)
              {
                  // Bound before a transfer and dispatched after it.
                  c.bind(fill);
                  c.push_constants(fill_push(count, 5));
                  c.copy_buffer(source, 0, duplicate, 0, bytes);
                  c.dispatch(count / 64, 1, 1);
                  c.fill_buffer(filled, 0, bytes, 0xc3);
              } },
        Pass{ .name = "read back",
              .accesses = { { .buffer = values, .usage = Usage::TransferSrc },
                            { .buffer = duplicate, .usage = Usage::TransferSrc },
                            { .buffer = filled, .usage = Usage::TransferSrc },
                            { .buffer = readback, .usage = Usage::TransferDst } },
              .record =
                  [&](Commands &c)
              {
                  c.copy_buffer(values, 0, readback, 0, bytes);
                  c.copy_buffer(duplicate, 0, readback, bytes, bytes);
                  c.copy_buffer(filled, 0, readback, bytes * 2, bytes);
              } },
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    const auto all = read_words(*gpu, readback, size_t{ count } * 3);
    expect_multiples(std::vector<uint32_t>(all.begin(), all.begin() + count), 5);
    ASSERT_TRUE(std::vector<uint32_t>(all.begin() + count, all.end() - count) == copied);
    for (size_t i = size_t{ count } * 2; i < all.size(); i++)
    {
        ASSERT_EQ(all[i], 0xc3c3c3c3U);
    }
    gpu.expect_clean();
}

// Each pass reads what the one before wrote, and the third overwrites what the second read, so a
// pass that runs before the one it depends on leaves stale words in the result.
TEST(gpu_layer, a_chain_of_five_passes_runs_in_order)
{
    const Gpu gpu;
    const PipelineHandle fill = fill_pipeline(*gpu);
    const uint64_t bytes = uint64_t{ CHAIN_WORDS } * sizeof(uint32_t);
    const BufferHandle first = stale_buffer(*gpu, CHAIN_WORDS, true);
    const BufferHandle second = stale_buffer(*gpu, CHAIN_WORDS, false);
    const BufferHandle third = stale_buffer(*gpu, CHAIN_WORDS, false);
    const BufferHandle readback = readback_buffer(*gpu, bytes);
    gpu->bind_storage_buffer(0, first);
    const auto copy = [](BufferHandle from, BufferHandle to)
    {
        return Pass{ .name = "copy",
                     .accesses = { { .buffer = from, .usage = Usage::TransferSrc },
                                   { .buffer = to, .usage = Usage::TransferDst } },
                     .record = [=](Commands &c) { c.copy_buffer(from, 0, to, 0, bytes); } };
    };
    const std::array passes = {
        fill_pass(fill, first, CHAIN_WORDS, 3),
        copy(first, second),
        Pass{ .name = "overwrite",
              .accesses = { { .buffer = first, .usage = Usage::TransferDst } },
              .record = [=](Commands &c) { c.fill_buffer(first, 0, bytes, 0); } },
        copy(second, third),
        copy(third, readback),
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    expect_multiples(read_words(*gpu, readback, CHAIN_WORDS), 3);
    gpu.expect_clean();
}

// A pass that declares a write but records nothing does not stand between the writer before it
// and the reader after it.
TEST(gpu_layer, an_empty_pass_declaring_a_write_keeps_the_writer_visible)
{
    const Gpu gpu;
    const PipelineHandle fill = fill_pipeline(*gpu);
    const uint64_t bytes = uint64_t{ CHAIN_WORDS } * sizeof(uint32_t);
    const BufferHandle values = stale_buffer(*gpu, CHAIN_WORDS, true);
    const BufferHandle readback = readback_buffer(*gpu, bytes);
    gpu->bind_storage_buffer(0, values);
    const std::array passes = {
        fill_pass(fill, values, CHAIN_WORDS, 7),
        Pass{ .name = "declares a write", .accesses = { { .buffer = values, .usage = Usage::StorageWrite } } },
        read_back(values, readback, bytes),
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    expect_multiples(read_words(*gpu, readback, CHAIN_WORDS), 7);
    gpu.expect_clean();
}

// Texels written before an execute reach the pass of that execute that samples them.
TEST(gpu_layer, uploads_are_sampled_in_the_same_execute)
{
    const Gpu gpu;
    const uint32_t width = 4096;
    const TextureHandle texture =
        gpu->create_texture({ .format = Format::RGBA32Float, .width = width, .height = 1, .usage = { .sampled = true } }
        );
    gpu->set_texture_slot(0, texture, render::gpu::View::Default);
    gpu->set_sampler_slot(
        0, gpu->create_sampler({ .mag = render::gpu::Filter::Nearest,
                                 .min = render::gpu::Filter::Nearest,
                                 .mip = render::gpu::Filter::Nearest })
    );
    const PipelineHandle sample = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::layer_sample_row,
        .push_constant_bytes = 24,
    });
    // Twice, so the second upload replaces texels an earlier execute sampled.
    for (const float offset : { 1.0f, 0.5f })
    {
        std::vector<float> texels(size_t{ width } * 4);
        for (size_t i = 0; i < texels.size(); i++)
        {
            texels[i] = static_cast<float>(i) + offset;
        }
        gpu->write_texture(texture, 0, 0, bytes_of(texels));
        if (sample_row(*gpu, sample, texture, width) != texels)
        {
            ASSERT_FAIL("the sampled texels differ from those written at offset " + std::to_string(offset));
        }
    }
    gpu.expect_clean();
}

// One time per pass, none negative, adding up to no more than the frame took. Metal times encoders,
// so a pass that records nothing takes exactly nothing; elsewhere it costs whatever the queue does
// between timestamps, over 0.1 ms on lavapipe under ASan. KosmicKrisp reads 0 for the timestamp
// after the last pass, which a wrapped difference turned into days.
TEST(gpu_layer, timings_follow_the_passes)
{
    const Gpu gpu;
    if (!gpu->info().timestamps)
    {
        SKIP("the device has no timestamps");
    }
    const PipelineHandle fill = fill_pipeline(*gpu);
    const uint64_t bytes = uint64_t{ CHAIN_WORDS } * sizeof(uint32_t);
    const BufferHandle values = stale_buffer(*gpu, CHAIN_WORDS, true);
    const BufferHandle readback = readback_buffer(*gpu, bytes);
    gpu->bind_storage_buffer(0, values);
    const std::array passes = {
        fill_pass(fill, values, CHAIN_WORDS, 3),
        Pass{ .name = "nothing", .accesses = { { .buffer = values, .usage = Usage::StorageRead } } },
        read_back(values, readback, bytes),
        host_read(readback),
    };
    for (int round = 0; round < 3; round++)
    {
        const auto start = std::chrono::steady_clock::now();
        ASSERT_TRUE(gpu->execute(passes));
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const auto timings = gpu->timings();
        ASSERT_EQ(timings.size(), passes.size());
        double sum = 0.0;
        for (size_t i = 0; i < timings.size(); i++)
        {
            ASSERT_TRUE(std::string_view(timings[i].pass) == passes[i].name);
            ASSERT_TRUE(timings[i].ms >= 0.0);
            sum += timings[i].ms;
        }
        if (gpu->info().api == "Metal")
        {
            ASSERT_EQ(timings[1].ms, 0.0);
        }
        if (sum > wall)
        {
            std::string times;
            for (const render::gpu::PassTiming &timing : timings)
            {
                times += " " + std::to_string(timing.ms);
            }
            ASSERT_FAIL(
                "the passes took" + times + " ms, " + std::to_string(sum) + " in all, of a " + std::to_string(wall) +
                " ms execute"
            );
        }
    }
    gpu.expect_clean();
}

// A binding that names a destroyed buffer must not reach the buffer that takes its handle next,
// nor anything else. The pipeline uses the binding in code that does not run, which Metal's
// validation still requires to be bound.
TEST(gpu_layer, a_binding_to_a_destroyed_buffer_reaches_no_later_buffer)
{
    const Gpu gpu;
    const PipelineHandle fill = fill_pipeline(*gpu);
    const uint32_t count = 64;
    const uint64_t bytes = uint64_t{ count } * sizeof(uint32_t);
    const BufferHandle old_values = gpu->create_buffer({ .size = bytes, .usage = { .storage = true } });
    gpu->bind_storage_buffer(0, old_values);
    gpu->destroy(old_values);
    const Pass fill_nothing{ .name = "fill nothing",
                             .record = [&](Commands &c)
                             {
                                 c.bind(fill);
                                 c.push_constants(fill_push(0, 1));
                                 c.dispatch(1, 1, 1);
                             } };
    ASSERT_TRUE(gpu->execute(std::span(&fill_nothing, 1)));

    const BufferHandle values = stale_buffer(*gpu, count, true);
    ASSERT_EQ(values.index, old_values.index);
    const BufferHandle readback = readback_buffer(*gpu, bytes);
    const std::array passes = { fill_nothing, read_back(values, readback, bytes), host_read(readback) };
    ASSERT_TRUE(gpu->execute(passes));
    ASSERT_TRUE(read_words(*gpu, readback, count) == std::vector<uint32_t>(count, STALE));
    gpu.expect_clean();
}

// The AO report copies R8 rows of odd width to offsets that are not a multiple of 4.
TEST(gpu_layer, odd_width_r8_levels_copy_to_any_offset)
{
    const Gpu gpu;
    const std::vector<uint8_t> texels = { 1, 2, 3, 4, 5, 6 };
    const TextureHandle texture = gpu->create_texture(
        { .format = Format::R8Uint, .width = 3, .height = 2, .usage = { .sampled = true, .transfer_src = true } }
    );
    gpu->write_texture(texture, 0, 0, bytes_of(texels));
    const BufferHandle readback = readback_buffer(*gpu, 32);
    const std::array passes = {
        Pass{ .name = "copy",
              .accesses = { { .texture = texture, .usage = Usage::TransferSrc },
                            { .buffer = readback, .usage = Usage::TransferDst } },
              .record =
                  [=](Commands &c)
              {
                  c.copy_texture_to_buffer(texture, 0, readback, 7);
                  c.copy_texture_to_buffer(texture, 0, readback, 17);
              } },
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    const auto mapped = gpu->mapped(readback);
    for (const size_t offset : { size_t{ 7 }, size_t{ 17 } })
    {
        for (size_t i = 0; i < texels.size(); i++)
        {
            ASSERT_EQ(static_cast<uint8_t>(mapped[offset + i]), texels[i]);
        }
    }
    gpu.expect_clean();
}
