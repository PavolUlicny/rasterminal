#include "tests/render/gpu_test.h"
#include "tests/test.h"

#include "rasterminal_tests_shaders.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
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
        .shader = gpu_test::shader(test_shaders::layer_fill),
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
    const uint32_t size = 8;
    const TextureHandle target =
        gpu->create_texture({ .width = size, .height = size, .usage = { .color_target = true, .transfer_src = true } });
    const PipelineHandle draw = gpu->create_pipeline(RasterPipelineDesc{
        .vertex = gpu_test::shader(test_shaders::layer_upper_half),
        .fragment = gpu_test::shader(test_shaders::layer_solid),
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
