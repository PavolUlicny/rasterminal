#include "tests/render/gpu_test.h"
#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/gpu/vulkan/device.h"
#include "src/render/image.h"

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
#include <numeric>
#include <optional>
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
    // Intel's Windows driver, the tightest of the drivers tested, allows 200 resources per stage, of
    // which the storage bindings take 48.
    ASSERT_TRUE(
        gpu->info().texture_slots >= 200 - (render::gpu::STORAGE_BUFFER_BINDINGS + render::gpu::STORAGE_IMAGE_BINDINGS)
    );
    ASSERT_TRUE(gpu->info().sampler_slots >= 16);
    ASSERT_TRUE(gpu->info().max_texture_size >= 4096);
    // The spec's minimum storage buffer range; lavapipe reports exactly this.
    ASSERT_TRUE(gpu->info().max_buffer_bytes >= (uint64_t{ 1 } << 27U));
    ASSERT_TRUE(gpu->info().memory_budget > 0);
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

// A single-level texture is its own level view on Metal, which must not let a binding name a
// level past it.
TEST(gpu_layer, binding_a_missing_level_throws)
{
    const Gpu gpu;
    for (const uint32_t levels : { 1U, 2U })
    {
        const TextureHandle texture = gpu->create_texture(
            { .format = Format::R32Uint, .width = 4, .height = 4, .levels = levels, .usage = { .storage = true } }
        );
        bool threw = false;
        try
        {
            gpu->bind_storage_image(render::gpu::FIRST_STORAGE_IMAGE_BINDING, texture, levels);
        }
        catch (const std::out_of_range &)
        {
            threw = true;
        }
        ASSERT_TRUE(threw);
        gpu->destroy(texture);
    }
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

// The new resource takes the destroyed one's index, and is too small for the write staged for that one.
TEST(gpu_layer, a_staged_write_goes_with_its_destroyed_resource)
{
    const Gpu gpu;
    const std::vector<uint32_t> old(4096, 7U);
    const std::vector<uint32_t> fresh = { 1, 2, 3, 4 };
    const BufferHandle old_buffer =
        gpu->create_buffer({ .size = old.size() * 4, .usage = { .storage = true, .transfer_src = true } });
    const TextureHandle old_texture =
        gpu->create_texture({ .width = 64, .height = 64, .usage = { .sampled = true, .transfer_src = true } });
    gpu->write_buffer(old_buffer, 0, bytes_of(old));
    gpu->write_texture(old_texture, 0, 0, bytes_of(old));
    gpu->destroy(old_buffer);
    gpu->destroy(old_texture);

    const BufferHandle buffer = gpu->create_buffer({ .size = 16, .usage = { .storage = true, .transfer_src = true } });
    const TextureHandle texture =
        gpu->create_texture({ .width = 2, .height = 2, .usage = { .sampled = true, .transfer_src = true } });
    ASSERT_EQ(buffer.index, old_buffer.index);
    ASSERT_EQ(texture.index, old_texture.index);
    gpu->write_buffer(buffer, 0, bytes_of(fresh));
    gpu->write_texture(texture, 0, 0, bytes_of(fresh));
    const BufferHandle readback = readback_buffer(*gpu, 32);
    const std::array passes = {
        Pass{ .name = "copy",
              .accesses = { { .buffer = buffer, .usage = Usage::TransferSrc },
                            { .texture = texture, .usage = Usage::TransferSrc },
                            { .buffer = readback, .usage = Usage::TransferDst } },
              .record =
                  [=](Commands &c)
              {
                  c.copy_buffer(buffer, 0, readback, 0, 16);
                  c.copy_texture_to_buffer(texture, 0, readback, 16);
              } },
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    const std::vector<uint32_t> words = read_words(*gpu, readback, 8);
    ASSERT_TRUE(std::equal(fresh.begin(), fresh.end(), words.begin()));
    ASSERT_TRUE(std::equal(fresh.begin(), fresh.end(), words.begin() + 4));
    gpu.expect_clean();
}

// A level larger than the staging buffer uploads in bands of rows, here two and a remainder, with
// submits between them.
TEST(gpu_layer, large_texture_level_uploads_whole)
{
    const Gpu gpu;
    constexpr uint32_t width = 2049;
    constexpr uint32_t height = 5000;
    const TextureHandle texture =
        gpu->create_texture({ .width = width, .height = height, .usage = { .sampled = true, .transfer_src = true } });
    std::vector<uint32_t> texels(size_t{ width } * height);
    std::iota(texels.begin(), texels.end(), 0U);
    gpu->write_texture(texture, 0, 0, bytes_of(texels));
    const BufferHandle readback = readback_buffer(*gpu, texels.size() * 4);
    const std::array passes = {
        Pass{ .name = "copy",
              .accesses = { { .texture = texture, .usage = Usage::TransferSrc },
                            { .buffer = readback, .usage = Usage::TransferDst } },
              .record = [=](Commands &c) { c.copy_texture_to_buffer(texture, 0, readback, 0); } },
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    ASSERT_TRUE(read_words(*gpu, readback, texels.size()) == texels);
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

TEST(gpu_layer, pipelines_compile_on_their_own_threads)
{
    using Clock = std::chrono::steady_clock;
    constexpr std::chrono::milliseconds delay{ 300 };
    const Gpu gpu({}, delay);
    ASSERT_EQ(gpu->pipeline_count(), size_t{ 0 });
    ASSERT_TRUE(gpu->pipelines_compiled(Clock::now()));
    std::array<PipelineHandle, 2> fills;
    for (uint32_t i = 0; i < fills.size(); ++i)
    {
        // Gone before the compile reads it.
        const std::vector<SpecConstant> constants = { SpecConstant{ .id = 0, .value = 7 + i } };
        fills.at(i) = gpu->create_pipeline(ComputePipelineDesc{
            .shader = test_shaders::layer_fill, .constants = constants, .push_constant_bytes = 24, .name = "fill" });
    }
    ASSERT_EQ(gpu->pipeline_count(), size_t{ 2 });
    ASSERT_FALSE(gpu->pipelines_compiled(Clock::now()));

    constexpr uint32_t count = 64;
    const BufferHandle values =
        gpu->create_buffer({ .size = count * sizeof(uint32_t), .usage = { .storage = true, .transfer_src = true } });
    const BufferHandle readback = readback_buffer(*gpu, count * sizeof(uint32_t));
    gpu->bind_storage_buffer(0, values);
    std::array<std::byte, 24> push{};
    const std::array<uint32_t, 2> words = { count, 0 };
    std::memcpy(push.data() + 16, words.data(), sizeof(words));
    for (uint32_t i = 0; i < fills.size(); ++i)
    {
        const std::array passes = {
            Pass{ .name = "fill",
                  .accesses = { { .buffer = values, .usage = Usage::StorageWrite } },
                  .record =
                      [&](Commands &c)
                  {
                      c.bind(fills.at(i));
                      c.push_constants(push);
                      c.dispatch(1, 1, 1);
                  } },
            read_back(values, readback, count * sizeof(uint32_t)),
            host_read(readback),
        };
        ASSERT_TRUE(gpu->execute(passes));
        ASSERT_EQ(read_words(*gpu, readback, count).back(), 7 + i);
    }
    ASSERT_TRUE(gpu->pipelines_compiled(Clock::now()));

    // The device goes while this one compiles.
    static_cast<void>(gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::layer_fill, .push_constant_bytes = 24, .name = "unused" }));
    ASSERT_FALSE(gpu->pipelines_compiled(Clock::now()));
}

// Each case gets its own device, since a throwing execute leaves the device lost.
TEST(gpu_layer, a_missing_target_level_or_layer_throws)
{
    const auto throws = [](const std::function<Pass(Device &)> &make)
    {
        const Gpu gpu;
        const std::array passes = { make(*gpu) };
        try
        {
            static_cast<void>(gpu->execute(passes));
        }
        catch (const std::invalid_argument &)
        {
            return true;
        }
        return false;
    };
    ASSERT_TRUE(throws(
        [](Device &device)
        {
            const TextureHandle color =
                device.create_texture({ .width = 8, .height = 8, .usage = { .color_target = true } });
            return Pass{ .name = "level 1 of one", .color_targets = { { .texture = color, .level = 1 } } };
        }
    ));
    ASSERT_TRUE(throws(
        [](Device &device)
        {
            const TextureHandle depth = device.create_texture(
                { .format = Format::D32Float, .width = 8, .height = 8, .usage = { .depth_target = true } }
            );
            return Pass{ .name = "layer 1 of one",
                         .depth_target = render::gpu::DepthTarget{ .texture = depth, .layer = 1 } };
        }
    ));
}

// Targets of different sizes bound the area by the smallest, so an area that fits the depth
// target but not a lower color level throws before reaching the API.
TEST(gpu_layer, an_area_beyond_the_smallest_target_throws)
{
    const Gpu gpu;
    const TextureHandle color =
        gpu->create_texture({ .width = 8, .height = 8, .levels = 2, .usage = { .color_target = true } });
    const TextureHandle depth =
        gpu->create_texture({ .format = Format::D32Float, .width = 8, .height = 8, .usage = { .depth_target = true } });
    const std::array passes = { Pass{ .name = "past level 1",
                                      .color_targets = { { .texture = color, .level = 1 } },
                                      .depth_target = render::gpu::DepthTarget{ .texture = depth },
                                      .width = 6,
                                      .height = 6 } };
    try
    {
        static_cast<void>(gpu->execute(passes));
    }
    catch (const std::invalid_argument &)
    {
        return;
    }
    ASSERT_FAIL("an area past the 4x4 level did not throw");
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
        const Gpu gpu;
        const RuleKit kit = rule_kit(*gpu);
        const std::vector<Pass> passes = rule.passes(kit);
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
    // layer_fill's push constants: values[i] = i * multiplier + the added constant, for i < count.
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

// A pass whose commands switch between compute and blit encoders on Metal finishes all of its
// work before the pass after it, not only the encoder that ended it. The large write comes first
// in one case and last in the other. The M5 orders these encoders even without the fence wait
// that guarantees it, so only a GPU that overlaps them can catch its loss.
TEST(gpu_layer, a_pass_that_switches_encoders_finishes_all_its_work_before_the_next)
{
    const Gpu gpu;
    const PipelineHandle fill = fill_pipeline(*gpu);
    const uint64_t bytes = uint64_t{ CHAIN_WORDS } * sizeof(uint32_t);
    const BufferHandle values = stale_buffer(*gpu, CHAIN_WORDS, true);
    const BufferHandle filled = stale_buffer(*gpu, CHAIN_WORDS, false);
    const BufferHandle readback = readback_buffer(*gpu, bytes * 2);
    gpu->bind_storage_buffer(0, values);
    const auto dispatch = [=](Commands &c)
    {
        c.bind(fill);
        c.push_constants(fill_push(CHAIN_WORDS, 5));
        c.dispatch((CHAIN_WORDS + 63) / 64, 1, 1);
    };
    const std::vector<render::gpu::Access> writes = { { .buffer = values, .usage = Usage::StorageReadWrite },
                                                      { .buffer = filled, .usage = Usage::TransferDst } };
    for (const bool dispatch_first : { true, false })
    {
        const std::array passes = {
            Pass{ .name = "dispatch and fill",
                  .accesses = writes,
                  .record =
                      [=](Commands &c)
                  {
                      if (dispatch_first)
                      {
                          dispatch(c);
                      }
                      c.fill_buffer(filled, 0, bytes, 0x5a);
                      if (!dispatch_first)
                      {
                          dispatch(c);
                      }
                  } },
            Pass{ .name = "read back",
                  .accesses = { { .buffer = values, .usage = Usage::TransferSrc },
                                { .buffer = filled, .usage = Usage::TransferSrc },
                                { .buffer = readback, .usage = Usage::TransferDst } },
                  .record =
                      [=](Commands &c)
                  {
                      c.copy_buffer(values, 0, readback, 0, bytes);
                      c.copy_buffer(filled, 0, readback, bytes, bytes);
                  } },
            host_read(readback),
        };
        ASSERT_TRUE(gpu->execute(passes));
        const std::vector<uint32_t> words = read_words(*gpu, readback, size_t{ CHAIN_WORDS } * 2);
        expect_multiples({ words.begin(), words.begin() + CHAIN_WORDS }, 5);
        ASSERT_TRUE(
            std::ranges::all_of(words.begin() + CHAIN_WORDS, words.end(), [](uint32_t w) { return w == 0x5a5a5a5aU; })
        );
        // The next round must not see this one's results.
        gpu->write_buffer(values, 0, bytes_of(std::vector<uint32_t>(CHAIN_WORDS, STALE)));
        gpu->write_buffer(filled, 0, bytes_of(std::vector<uint32_t>(CHAIN_WORDS, STALE)));
    }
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

// A binding may keep naming a destroyed buffer while no pass reads it (layer.h), also once a later
// buffer takes its handle. The pipeline uses the binding in code that does not run, which Metal's
// validation still requires to be bound.
TEST(gpu_layer, an_unread_binding_to_a_destroyed_buffer_is_harmless)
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

namespace
{
    // An 8x8 depth texture that depth passes write and passes after them read.
    TextureHandle depth_texture(Device &device)
    {
        return device.create_texture({ .format = Format::D32Float,
                                       .width = 8,
                                       .height = 8,
                                       .usage = { .sampled = true, .depth_target = true, .transfer_src = true } });
    }

    // Writes depth 0.5 over the top half of `depth` and `clear` over the rest.
    Pass depth_pass(PipelineHandle pipeline, TextureHandle depth, BufferHandle arguments, float clear)
    {
        return { .name = "depth",
                 .accesses = { { .buffer = arguments, .usage = Usage::Indirect } },
                 .depth_target = render::gpu::DepthTarget{ .texture = depth, .clear = clear },
                 .record = [=](Commands &c)
                 {
                     c.bind(pipeline);
                     c.draw_indirect(arguments, 0, 1);
                 } };
    }

    // One non-indexed draw of layer_upper_half's triangle.
    BufferHandle triangle_record(Device &device)
    {
        const BufferHandle arguments = device.create_buffer({ .size = 16, .usage = { .indirect = true } });
        device.write_buffer(arguments, 0, bytes_of(std::vector<uint32_t>{ 3, 1, 0, 0 }));
        return arguments;
    }

    // Depth 0.5 in the top half of an 8x8 texture and `below` in the bottom half, row by row.
    void expect_half_depth(const std::vector<uint32_t> &words, float below)
    {
        for (size_t i = 0; i < words.size(); i++)
        {
            const float want = i < words.size() / 2 ? 0.5f : below;
            const auto got = std::bit_cast<float>(words[i]);
            if (got != want)
            {
                ASSERT_FAIL(
                    "depth texel " + std::to_string(i) + " is " + std::to_string(got) + ", want " + std::to_string(want)
                );
            }
        }
    }
} // namespace

// The depth a raster pass stores reads back through a texture slot.
TEST(gpu_layer, a_depth_target_reads_back_through_the_texture_table)
{
    const Gpu gpu;
    const PipelineHandle depth_only =
        gpu->create_pipeline(RasterPipelineDesc{ .vertex = test_shaders::layer_upper_half });
    const PipelineHandle read = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::layer_read_depth,
        .push_constant_bytes = 24,
    });
    const TextureHandle depth = depth_texture(*gpu);
    const BufferHandle arguments = triangle_record(*gpu);
    gpu->set_texture_slot(0, depth, render::gpu::View::Default);
    const uint32_t texels = 64;
    const BufferHandle values = stale_buffer(*gpu, texels, true);
    const BufferHandle readback = readback_buffer(*gpu, uint64_t{ texels } * 4);
    gpu->bind_storage_buffer(0, values);
    const std::array passes = {
        depth_pass(depth_only, depth, arguments, 0.25f),
        // `values` is read-write for the reason fill_pass gives.
        Pass{ .name = "read depth",
              .accesses = { { .texture = depth, .usage = Usage::Sampled },
                            { .buffer = values, .usage = Usage::StorageReadWrite } },
              .record =
                  [=](Commands &c)
              {
                  c.bind(read);
                  c.push_constants(fill_push(8, 8));
                  c.dispatch(1, 1, 1);
              } },
        read_back(values, readback, uint64_t{ texels } * 4),
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    expect_half_depth(read_words(*gpu, readback, texels), 0.25f);
    gpu.expect_clean();
}

// A pass over read-only depth keeps the depth it loads, though its target says Clear as
// transparency's does: the depth stays as the pass before stored it, and the draw, at the depth
// already there, fails the GREATER test where a cleared depth would have let it pass.
TEST(gpu_layer, read_only_depth_loads_whatever_its_target_says)
{
    const Gpu gpu;
    const PipelineHandle depth_only =
        gpu->create_pipeline(RasterPipelineDesc{ .vertex = test_shaders::layer_upper_half });
    const PipelineHandle tested = gpu->create_pipeline(RasterPipelineDesc{
        .vertex = test_shaders::layer_upper_half,
        .fragment = test_shaders::layer_solid,
        .push_constant_bytes = 24,
        .depth_write = false,
        .color_formats = { Format::RGBA8Unorm },
    });
    const TextureHandle depth = depth_texture(*gpu);
    const TextureHandle color =
        gpu->create_texture({ .width = 8, .height = 8, .usage = { .color_target = true, .transfer_src = true } });
    const BufferHandle arguments = triangle_record(*gpu);
    const BufferHandle readback = readback_buffer(*gpu, 512);
    const auto red = color_push(1.0f, 0.0f, 0.0f, 1.0f);
    const std::array passes = {
        depth_pass(depth_only, depth, arguments, 0.25f),
        Pass{ .name = "over read-only depth",
              .accesses = { { .buffer = arguments, .usage = Usage::Indirect } },
              .color_targets = { { .texture = color, .clear = { 0.0f, 0.0f, 1.0f, 1.0f } } },
              .depth_target =
                  render::gpu::DepthTarget{
                      .texture = depth, .load = render::gpu::LoadOp::Clear, .clear = 0.0f, .read_only = true },
              .record =
                  [=](Commands &c)
              {
                  c.bind(tested);
                  c.push_constants(red);
                  c.draw_indirect(arguments, 0, 1);
              } },
        Pass{ .name = "copy",
              .accesses = { { .texture = depth, .usage = Usage::TransferSrc },
                            { .texture = color, .usage = Usage::TransferSrc },
                            { .buffer = readback, .usage = Usage::TransferDst } },
              .record =
                  [=](Commands &c)
              {
                  c.copy_texture_to_buffer(depth, 0, readback, 0);
                  c.copy_texture_to_buffer(color, 0, readback, 256);
              } },
        host_read(readback),
    };
    ASSERT_TRUE(gpu->execute(passes));
    const std::vector<uint32_t> words = read_words(*gpu, readback, 128);
    expect_half_depth(std::vector<uint32_t>(words.begin(), words.begin() + 64), 0.25f);
    const uint32_t blue = 0xffff0000U; // RGBA8 bytes r, g, b, a read as a little-endian word
    for (size_t i = 64; i < words.size(); i++)
    {
        ASSERT_EQ(words[i], blue);
    }
    gpu.expect_clean();
}

// A Vulkan device's fallbacks draw the same frame byte for byte. Without dynamic rendering, raster
// passes record inside render passes: the frame stores depth, draws over it read-only in a smaller
// area, where the store a render pass makes must keep the depth, then draws into a lower level.
// Every target is first cleared whole. layer.h leaves texels outside a pass's area undefined, but
// Vulkan keeps loads and stores inside the render area, so on both paths they keep their values.
// Without multiDrawIndirect, a call of several indirect records becomes one draw per record; the
// cell draws check each record's vertex and instance ids, indexed and not.
TEST(gpu_layer, fallbacks_draw_what_the_full_paths_draw)
{
    const auto frame = [](bool fallbacks)
    {
        const Gpu gpu(render::gpu::VulkanFallbacks{
            .render_passes = fallbacks, .pulled_triangles = fallbacks, .single_draws = fallbacks });
        if (gpu->info().api != "Vulkan")
        {
            SKIP("the fallbacks are Vulkan's");
        }
        // The api names the type. clang-cl Release builds compile without RTTI, where
        // dynamic_cast faults.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast)
        const auto *vulkan = static_cast<const render::gpu::vulkan::VulkanDevice *>(&*gpu);
        if (fallbacks)
        {
            ASSERT_TRUE(vulkan->uses_render_passes());
            ASSERT_TRUE(vulkan->draws_per_call() == 1);
            ASSERT_TRUE(gpu->info().pulled_triangles);
        }
        else if (vulkan->uses_render_passes() && vulkan->draws_per_call() == 1)
        {
            SKIP("this device, or RASTERMINAL_GPU_VULKAN_FALLBACKS, takes the fallbacks for both frames");
        }
        const PipelineHandle depth_only =
            gpu->create_pipeline(RasterPipelineDesc{ .vertex = test_shaders::layer_upper_half });
        const PipelineHandle untested = gpu->create_pipeline(RasterPipelineDesc{
            .vertex = test_shaders::layer_upper_half,
            .fragment = test_shaders::layer_solid,
            .push_constant_bytes = 24,
            .depth_test = false,
            .depth_write = false,
            .color_formats = { Format::RGBA8Unorm },
        });
        const PipelineHandle flat = gpu->create_pipeline(RasterPipelineDesc{
            .vertex = test_shaders::layer_upper_half,
            .fragment = test_shaders::layer_solid,
            .push_constant_bytes = 24,
            .depth_test = false,
            .depth_write = false,
            .color_formats = { Format::RGBA8Unorm },
            .depth_format = std::nullopt,
        });
        const TextureHandle depth = depth_texture(*gpu);
        const TextureHandle color =
            gpu->create_texture({ .width = 8, .height = 8, .usage = { .color_target = true, .transfer_src = true } });
        const TextureHandle levels = gpu->create_texture(
            { .width = 8, .height = 8, .levels = 2, .usage = { .color_target = true, .transfer_src = true } }
        );
        const BufferHandle arguments = triangle_record(*gpu);
        const BufferHandle readback = readback_buffer(*gpu, 1088);
        const auto red = color_push(1.0f, 0.0f, 0.0f, 1.0f);
        const auto green = color_push(0.0f, 1.0f, 0.0f, 1.0f);

        const PipelineHandle cell = gpu->create_pipeline(RasterPipelineDesc{
            .vertex = test_shaders::layer_cell,
            .fragment = test_shaders::layer_cell_id,
            .push_constant_bytes = 24,
            .depth_test = false,
            .depth_write = false,
            .color_formats = { Format::R32Uint },
            .depth_format = std::nullopt,
        });
        const TextureHandle cells = gpu->create_texture({ .format = Format::R32Uint,
                                                          .width = 8,
                                                          .height = 8,
                                                          .usage = { .color_target = true, .transfer_src = true } });
        const TextureHandle indexed_cells =
            gpu->create_texture({ .format = Format::R32Uint,
                                  .width = 8,
                                  .height = 8,
                                  .usage = { .color_target = true, .transfer_src = true } });
        // Vertex count, instance count, first vertex, first instance: cells (0, 0); (1, 1), (2, 1),
        // (1, 2) and (2, 2); (5, 5).
        const BufferHandle records = gpu->create_buffer({ .size = 48, .usage = { .indirect = true } });
        gpu->write_buffer(records, 0, bytes_of(std::vector<uint32_t>{ 6, 1, 0, 0, 12, 2, 6, 1, 6, 1, 30, 5 }));
        // Index count, instance count, first index, vertex offset, first instance: cells (0, 0); (3, 3)
        // and (3, 4); (7, 7).
        const BufferHandle indexed_records = gpu->create_buffer({ .size = 60, .usage = { .indirect = true } });
        gpu->write_buffer(
            indexed_records, 0, bytes_of(std::vector<uint32_t>{ 6, 1, 0, 0, 0, 6, 2, 0, 12, 3, 6, 1, 0, 28, 7 })
        );
        const BufferHandle quad = gpu->create_buffer({ .size = 24, .usage = { .index = true } });
        gpu->write_buffer(quad, 0, bytes_of(std::vector<uint32_t>{ 0, 1, 2, 0, 2, 3 }));
        const auto cell_push = [](uint32_t per_quad)
        {
            std::array<std::byte, 24> push{};
            std::memcpy(&push[16], &per_quad, sizeof(per_quad));
            return push;
        };
        const std::array<uint32_t, 4> no_cell = { 0xFFFFFFFFU, 0, 0, 0 };

        const auto draw = [=](PipelineHandle pipeline, const std::array<std::byte, 24> &push)
        {
            return [=](Commands &c)
            {
                c.bind(pipeline);
                c.push_constants(push);
                c.draw_indirect(arguments, 0, 1);
            };
        };
        const std::array passes = {
            depth_pass(depth_only, depth, arguments, 0.25f),
            Pass{ .name = "clear color",
                  .color_targets = { { .texture = color, .clear = { 0.0f, 0.0f, 1.0f, 1.0f } } } },
            Pass{ .name = "over read-only depth",
                  .accesses = { { .buffer = arguments, .usage = Usage::Indirect } },
                  .color_targets = { { .texture = color, .load = render::gpu::LoadOp::Load } },
                  .depth_target = render::gpu::DepthTarget{ .texture = depth, .read_only = true },
                  .width = 6,
                  .height = 4,
                  .record = draw(untested, red) },
            Pass{ .name = "clear level 1",
                  .color_targets = { { .texture = levels, .level = 1, .clear = { 1.0f, 1.0f, 1.0f, 1.0f } } } },
            Pass{ .name = "draw into level 1",
                  .accesses = { { .buffer = arguments, .usage = Usage::Indirect } },
                  .color_targets = { { .texture = levels, .level = 1, .load = render::gpu::LoadOp::Load } },
                  .width = 4,
                  .height = 2,
                  .record = draw(flat, green) },
            Pass{ .name = "cells",
                  .accesses = { { .buffer = records, .usage = Usage::Indirect } },
                  .color_targets = { { .texture = cells, .clear_uint = no_cell } },
                  .record =
                      [=](Commands &c)
                  {
                      c.bind(cell);
                      c.push_constants(cell_push(6));
                      c.draw_indirect(records, 0, 3);
                  } },
            Pass{ .name = "indexed cells",
                  .accesses = { { .buffer = indexed_records, .usage = Usage::Indirect },
                                { .buffer = quad, .usage = Usage::Index } },
                  .color_targets = { { .texture = indexed_cells, .clear_uint = no_cell } },
                  .record =
                      [=](Commands &c)
                  {
                      c.bind(cell);
                      c.push_constants(cell_push(4));
                      c.bind_index_buffer(quad, 0);
                      c.draw_indexed_indirect(indexed_records, 0, 3);
                  } },
            Pass{ .name = "copy",
                  .accesses = { { .texture = depth, .usage = Usage::TransferSrc },
                                { .texture = color, .usage = Usage::TransferSrc },
                                { .texture = levels, .usage = Usage::TransferSrc, .level = 1 },
                                { .texture = cells, .usage = Usage::TransferSrc },
                                { .texture = indexed_cells, .usage = Usage::TransferSrc },
                                { .buffer = readback, .usage = Usage::TransferDst } },
                  .record =
                      [=](Commands &c)
                  {
                      c.copy_texture_to_buffer(depth, 0, readback, 0);
                      c.copy_texture_to_buffer(color, 0, readback, 256);
                      c.copy_texture_to_buffer(levels, 1, readback, 512);
                      c.copy_texture_to_buffer(cells, 0, readback, 576);
                      c.copy_texture_to_buffer(indexed_cells, 0, readback, 832);
                  } },
            host_read(readback),
        };
        ASSERT_TRUE(gpu->execute(passes));
        gpu.expect_clean();
        return read_words(*gpu, readback, 272);
    };
    const std::vector<uint32_t> through_passes = frame(true);
    expect_half_depth(std::vector<uint32_t>(through_passes.begin(), through_passes.begin() + 64), 0.25f);
    // RGBA8 bytes r, g, b, a read as little-endian words. The viewport follows the pass's area,
    // so the triangle fills the top half of the 6x4 area: rows 0 and 1 of columns 0 to 5.
    const uint32_t red = 0xff0000ffU;
    const uint32_t blue = 0xffff0000U;
    ASSERT_EQ(through_passes[64], red);
    ASSERT_EQ(through_passes[64 + 8 + 5], red);
    ASSERT_EQ(through_passes[64 + 6], blue);
    ASSERT_EQ(through_passes[64 + (2 * 8)], blue);
    // Level 1 is 4x4, and the top half of its 4x2 area is the first row.
    ASSERT_EQ(through_passes[128 + 3], 0xff00ff00U);
    ASSERT_EQ(through_passes[128 + 4], 0xffffffffU);
    // Each listed cell holds its id, row * 256 + column, and every other cell the clear.
    const auto expect_cells = [&](size_t first, const std::vector<std::pair<uint32_t, uint32_t>> &drawn)
    {
        for (uint32_t row = 0; row < 8; row++)
        {
            for (uint32_t column = 0; column < 8; column++)
            {
                const bool listed = std::ranges::find(drawn, std::pair{ column, row }) != drawn.end();
                ASSERT_EQ(
                    through_passes[first + (size_t{ row } * 8) + column], listed ? (row * 256) + column : 0xFFFFFFFFU
                );
            }
        }
    };
    expect_cells(144, { { 0, 0 }, { 1, 1 }, { 2, 1 }, { 1, 2 }, { 2, 2 }, { 5, 5 } });
    expect_cells(208, { { 0, 0 }, { 3, 3 }, { 3, 4 }, { 7, 7 } });
    const std::vector<uint32_t> dynamic = frame(false);
    for (size_t i = 0; i < dynamic.size(); i++)
    {
        if (through_passes[i] != dynamic[i])
        {
            ASSERT_FAIL("word " + std::to_string(i) + " differs between the fallbacks and the full paths");
        }
    }
}

// timings_follow_the_passes for raster passes: one that draws, one that only clears, and between
// them one that records nothing.
TEST(gpu_layer, raster_passes_are_timed)
{
    const Gpu gpu;
    if (!gpu->info().timestamps)
    {
        SKIP("the device has no timestamps");
    }
    const PipelineHandle draw = gpu->create_pipeline(RasterPipelineDesc{
        .vertex = test_shaders::layer_upper_half,
        .fragment = test_shaders::layer_solid,
        .push_constant_bytes = 24,
        .depth_test = false,
        .depth_write = false,
        .color_formats = { Format::RGBA8Unorm },
        .depth_format = std::nullopt,
    });
    const uint32_t size = 256;
    const TextureHandle target =
        gpu->create_texture({ .width = size, .height = size, .usage = { .color_target = true, .transfer_src = true } });
    const BufferHandle arguments = triangle_record(*gpu);
    const uint64_t bytes = uint64_t{ size } * size * 4;
    const BufferHandle readback = readback_buffer(*gpu, bytes);
    const auto push = color_push(1.0f, 0.0f, 0.0f, 1.0f);
    const std::array passes = {
        Pass{ .name = "draw",
              .accesses = { { .buffer = arguments, .usage = Usage::Indirect } },
              .color_targets = { { .texture = target } },
              .record =
                  [=](Commands &c)
              {
                  c.bind(draw);
                  c.push_constants(push);
                  c.draw_indirect(arguments, 0, 1);
              } },
        Pass{ .name = "nothing" },
        Pass{ .name = "clear", .color_targets = { { .texture = target } } },
        Pass{ .name = "copy",
              .accesses = { { .texture = target, .usage = Usage::TransferSrc },
                            { .buffer = readback, .usage = Usage::TransferDst } },
              .record = [=](Commands &c) { c.copy_texture_to_buffer(target, 0, readback, 0); } },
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
            ASSERT_FAIL(
                "the passes took " + std::to_string(sum) + " ms in all, of a " + std::to_string(wall) + " ms execute"
            );
        }
    }
    gpu.expect_clean();
}

// Before the first upload the backend leaves the scene's buffers unbound, and every pass of a
// frame with the ground, AO and shadows on must still run: on Metal, under validation in abort
// mode, every buffer a shader uses gets a binding.
TEST(gpu_layer, a_frame_renders_before_any_upload)
{
    const gpu_test::GpuBackend owned;
    const uint32_t width = 64;
    const uint32_t height = 48;
    frame::FrameDesc f;
    f.look.ao = true;
    f.look.shadows = true;
    f.look.ground = true;
    f.ground.on = true;
    f.ground.center = { 0.0f, -1.0f, 0.0f };
    f.ground.half_extent = 20.0f;
    f.ao_radius = 0.1f;
    frame::View &v = f.view;
    v.projection = perspective_reverse_z(1.0f, static_cast<float>(width) / static_cast<float>(height), 0.01f);
    const std::optional<mat4> inverse_projection = inverse(v.projection);
    ASSERT_TRUE(inverse_projection.has_value());
    v.inverse_projection = *inverse_projection;
    v.view = mat4::identity();
    v.inverse_view = mat4::identity();
    v.render_width = width;
    v.render_height = height;
    v.output_width = width;
    v.output_height = height;
    std::vector<uint8_t> first;
    for (int round = 0; round < 2; round++)
    {
        const render::Image &image = owned->render(f);
        ASSERT_EQ(image.width, width);
        ASSERT_EQ(image.height, height);
        std::vector<uint8_t> pixels;
        for (uint32_t y = 0; y < height; y++)
        {
            pixels.insert(pixels.end(), image.row(y), image.row(y) + (size_t{ width } * 4));
        }
        if (round == 0)
        {
            first = pixels;
        }
        ASSERT_TRUE(pixels == first);
    }
}
