#include "src/render/backdrop.h"
#include "src/render/cpu/kernels.h"
#include "src/render/gpu/layer.h"
#include "tests/render/cpu/backdrop_checks.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"
#include "tests/test.h"

#include "rasterminal_tests_shaders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <vector>

// The references and comparisons need IEEE arithmetic (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

using gpu_test::Gpu;
using render::cpu::SharedFn;
using render::gpu::BufferHandle;
using render::gpu::Commands;
using render::gpu::ComputePipelineDesc;
using render::gpu::Pass;
using render::gpu::PipelineHandle;
using render::gpu::Usage;
using shared_math_cases::Input;

namespace
{
    // Vulkan leaves NaN and infinity results undefined without shaderSignedZeroInfNanPreserve, and
    // Vulkan and Metal let float32 subnormals flush to zero. So the GPU half checks finite, normal or
    // zero inputs whose results are finite, and takes zero wherever the bound lets the result fall
    // below the normal range: exp2(-126) within its bound may round to a subnormal and flush. The
    // CPU half covers the rest.
    bool checked_on_gpu(const shared_math_cases::Case &c, const Input &in, const shared_math_cases::DColor &want)
    {
        for (int ch = 0; ch < c.inputs; ++ch)
        {
            const float x = in[static_cast<size_t>(ch)];
            if (!std::isfinite(x) || (x != 0.0f && std::abs(x) < std::numeric_limits<float>::min()))
            {
                return false;
            }
        }
        for (int ch = 0; ch < c.outputs; ++ch)
        {
            if (!std::isfinite(static_cast<float>(want[static_cast<size_t>(ch)])))
            {
                return false;
            }
        }
        return true;
    }

    // fn on every input through the shared_math_check pipeline `pipeline`: element i's results in
    // entries 4 i to 4 i + 2.
    std::vector<float>
    evaluate_on_gpu(render::gpu::Device &device, PipelineHandle pipeline, SharedFn fn, const std::vector<Input> &in)
    {
        const auto count = static_cast<uint32_t>(in.size());
        std::vector<float> packed(size_t{ count } * render::cpu::SHARED_INPUTS);
        for (size_t i = 0; i < in.size(); ++i)
        {
            std::memcpy(packed.data() + (i * render::cpu::SHARED_INPUTS), in[i].data(), sizeof(Input));
        }
        const uint64_t input_bytes = packed.size() * sizeof(float);
        const uint64_t bytes = uint64_t{ count } * 4 * sizeof(float);
        const BufferHandle inputs =
            device.create_buffer({ .size = input_bytes, .usage = { .storage = true }, .name = "inputs" });
        const BufferHandle outputs = device.create_buffer(
            { .size = bytes, .usage = { .storage = true, .transfer_src = true }, .name = "outputs" }
        );
        const BufferHandle readback =
            device.create_buffer({ .size = bytes, .usage = { .readback = true }, .name = "readback" });
        device.write_buffer(inputs, 0, gpu_test::bytes_of(packed));
        device.bind_storage_buffer(0, inputs);
        device.bind_storage_buffer(1, outputs);

        const std::array<uint32_t, 2> push = { static_cast<uint32_t>(fn), count };
        const std::array passes = {
            Pass{ .name = "evaluate",
                  .accesses = { { .buffer = inputs, .usage = Usage::StorageRead },
                                { .buffer = outputs, .usage = Usage::StorageWrite } },
                  .record =
                      [&](Commands &commands)
                  {
                      commands.bind(pipeline);
                      commands.push_constants(std::as_bytes(std::span(push)));
                      commands.dispatch((count + 63) / 64, 1, 1);
                  } },
            Pass{ .name = "read back",
                  .accesses = { { .buffer = outputs, .usage = Usage::TransferSrc },
                                { .buffer = readback, .usage = Usage::TransferDst } },
                  .record = [&](Commands &commands) { commands.copy_buffer(outputs, 0, readback, 0, bytes); } },
            Pass{ .name = "host read", .accesses = { { .buffer = readback, .usage = Usage::HostRead } } },
        };
        std::vector<float> out;
        if (device.execute(passes))
        {
            out.resize(size_t{ count } * 4);
            std::memcpy(out.data(), device.mapped(readback).data(), bytes);
        }
        device.destroy(inputs);
        device.destroy(outputs);
        device.destroy(readback);
        return out;
    }

    bool within_on_gpu(const shared_math_cases::Case &c, float got, double want)
    {
        const double lowest = std::abs(want) - c.gpu_abs_bound - (c.gpu_rel_bound * std::abs(want));
        if (lowest < static_cast<double>(std::numeric_limits<float>::min()) && got == 0.0f)
        {
            return true;
        }
        return shared_math_cases::within(c.gpu_abs_bound, c.gpu_rel_bound, got, want);
    }
} // namespace

TEST(gpu_shared_math, every_function_is_within_its_bound_of_the_double_reference)
{
    const Gpu gpu;
    // Both paths where the build has them: the metallib and the MSL the device compiles take their
    // math mode from separate settings.
    std::vector<const render::gpu::Shader *> paths = { &test_shaders::shared_math_check };
    if constexpr (test_shaders::HAS_MSL_COPIES)
    {
        paths.push_back(&test_shaders::shared_math_check_msl);
    }
    for (const render::gpu::Shader *path : paths)
    {
        const std::string prefix = path == &test_shaders::shared_math_check ? "" : "MSL copy: ";
        const PipelineHandle pipeline = gpu->create_pipeline(ComputePipelineDesc{
            .shader = *path,
            .constants = {},
            .push_constant_bytes = 8,
        });
        for (const shared_math_cases::Case &c : shared_math_cases::cases())
        {
            const std::vector<Input> in = shared_math_cases::inputs(c);
            const std::vector<float> out = evaluate_on_gpu(*gpu, pipeline, c.fn, in);
            ASSERT_EQ(out.size(), in.size() * 4);
            for (size_t i = 0; i < in.size(); ++i)
            {
                const shared_math_cases::DColor want = shared_math_cases::evaluate_reference(c.fn, in[i]);
                if (!checked_on_gpu(c, in[i], want))
                {
                    continue;
                }
                for (size_t ch = 0; ch < static_cast<size_t>(c.outputs); ++ch)
                {
                    const float got = out[(i * 4) + ch];
                    if (!within_on_gpu(c, got, want[ch]))
                    {
                        ASSERT_FAIL(
                            prefix + std::string(c.name) + ": " +
                            shared_math_cases::describe(in[i], c.inputs, ch, got, want[ch])
                        );
                    }
                }
            }
        }
    }
    gpu.expect_clean();
}

TEST(gpu_shared_math, r_min_is_where_backdrop_lod_reaches_the_minimum)
{
    // The backends compare roughness codes against backdrop_r_min, so the GPU's float lod must
    // agree with it on either side of the boundary.
    const Gpu gpu;
    const PipelineHandle pipeline = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::shared_math_check,
        .constants = {},
        .push_constant_bytes = 8,
    });
    const std::array<std::array<uint32_t, 2>, 3> sizes = { { { 160, 90 }, { 1024, 576 }, { 3840, 2160 } } };
    std::vector<Input> in;
    for (const std::array<uint32_t, 2> &size : sizes)
    {
        const float scale = render::backdrop_width_scale(size[0]);
        const uint32_t top = render::backdrop_chain_top(size[0], size[1]);
        const uint32_t r_min = render::backdrop_r_min(scale, top);
        in.push_back({ static_cast<float>(r_min) / 255.0f, scale, static_cast<float>(top) });
        in.push_back({ static_cast<float>(r_min - 1) / 255.0f, scale, static_cast<float>(top) });
    }
    const std::vector<float> out = evaluate_on_gpu(*gpu, pipeline, SharedFn::BackdropLod, in);
    ASSERT_EQ(out.size(), in.size() * 4);
    for (size_t i = 0; i < in.size(); i += 2)
    {
        if (!(out[i * 4] >= render::BACKDROP_MIN_LOD && out[(i + 1) * 4] < render::BACKDROP_MIN_LOD))
        {
            ASSERT_FAIL(
                std::to_string(sizes[i / 2][0]) + " wide: " + std::to_string(out[i * 4]) + ", " +
                std::to_string(out[(i + 1) * 4])
            );
        }
    }
    gpu.expect_clean();
}

namespace
{
    // The CPU's backdrop accesses at the level every build compiles and every CPU runs.
    const render::cpu::checks::BackdropOps &cpu_backdrop()
    {
#ifdef RASTERMINAL_CPU_LEVEL_BASELINE
        return render::cpu::baseline::backdrop_ops;
#elif defined(RASTERMINAL_CPU_LEVEL_NEON)
        return render::cpu::neon::backdrop_ops;
#else
        return render::cpu::native::backdrop_ops;
#endif
    }

    // The decoded texel at `word`: radiance, then transmittance.
    std::array<float, 6> decoded(
        const render::cpu::checks::BackdropOps &ops,
        const std::vector<uint32_t> &texels,
        const render::BackdropLayout &layout,
        uint32_t k,
        uint32_t x,
        uint32_t y
    )
    {
        const float scale = std::ldexp(1.0f, static_cast<int>(k));
        const float half = (scale - 1.0f) * 0.5f;
        std::array<float, 6> out{};
        ops.sample(
            texels.data(), layout.levels.data(), layout.count - 1, (static_cast<float>(x) * scale) + half,
            (static_cast<float>(y) * scale) + half, static_cast<float>(k), out.data()
        );
        return out;
    }
} // namespace

TEST(gpu_shared_math, backdrop_chain_and_samples_match_the_cpu)
{
    // A 13 x 7 frame in a 16 x 8 buffer, so rows have padding and every level above 0 has an odd
    // or 1-texel side. Each GPU level is checked against the CPU's downsample of the GPU's level
    // below it, within one step of each packing, which fused multiply-adds may round across; the
    // GPU's samples against the CPU's of the same texels, where only float arithmetic differs.
    const Gpu gpu;
    const render::cpu::checks::BackdropOps &ops = cpu_backdrop();
    const uint32_t width = 13;
    const uint32_t height = 7;
    const uint32_t top = render::backdrop_chain_top(width, height);
    const render::BackdropLayout layout = render::backdrop_layout(width, height, 16, 8, top + 1);
    ASSERT_EQ(top, 3U);

    std::vector<uint32_t> texels(2 * layout.texels, 0);
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            const auto i = static_cast<float>((x * 7) + (y * 13));
            const std::array<float, 3> rgb = { std::exp2(std::fmod(i * 0.37f, 9.0f) - 3.0f), std::fmod(i * 0.61f, 5.0f),
                                               0.25f };
            const std::array<float, 3> t = { std::fmod(i * 0.29f, 1.0f), 1.0f - std::fmod(i * 0.17f, 1.0f), 0.5f };
            ops.pack(rgb.data(), t.data(), texels.data() + (2 * ((size_t{ y } * layout.levels[0].stride) + x)));
        }
    }
    std::vector<std::array<uint32_t, 4>> levels;
    for (uint32_t k = 0; k < layout.count; ++k)
    {
        const render::BackdropLevel &l = layout.levels[k];
        levels.push_back({ l.offset, l.width, l.height, l.stride });
    }
    std::vector<std::array<float, 4>> queries;
    for (float lod : { -1.0f, 0.0f, 0.3f, 1.0f, 1.5f, 2.75f, 3.0f, 5.0f })
    {
        // Level-0 positions from -2 to past the last texel centers, 12 across and 6 down.
        for (int row = 0; row <= 12; ++row)
        {
            for (int column = 0; column <= 27; ++column)
            {
                queries.push_back({ -2.0f + (0.625f * static_cast<float>(column)),
                                    -2.0f + (0.875f * static_cast<float>(row)), lod, 0.0f });
            }
        }
    }
    const auto count = static_cast<uint32_t>(queries.size());

    const uint64_t texel_bytes = texels.size() * sizeof(uint32_t);
    const uint64_t sample_bytes = uint64_t{ count } * 2 * 4 * sizeof(float);
    const BufferHandle chain =
        gpu->create_buffer({ .size = texel_bytes, .usage = { .storage = true, .transfer_src = true }, .name = "chain" }
        );
    const BufferHandle level_table =
        gpu->create_buffer({ .size = levels.size() * sizeof(levels[0]), .usage = { .storage = true }, .name = "levels" }
        );
    const BufferHandle query_buffer = gpu->create_buffer(
        { .size = queries.size() * sizeof(queries[0]), .usage = { .storage = true }, .name = "queries" }
    );
    const BufferHandle samples = gpu->create_buffer(
        { .size = sample_bytes, .usage = { .storage = true, .transfer_src = true }, .name = "samples" }
    );
    const BufferHandle chain_readback =
        gpu->create_buffer({ .size = texel_bytes, .usage = { .readback = true }, .name = "chain readback" });
    const BufferHandle sample_readback =
        gpu->create_buffer({ .size = sample_bytes, .usage = { .readback = true }, .name = "sample readback" });
    gpu->write_buffer(chain, 0, gpu_test::bytes_of(texels));
    gpu->write_buffer(level_table, 0, gpu_test::bytes_of(levels));
    gpu->write_buffer(query_buffer, 0, gpu_test::bytes_of(queries));
    gpu->bind_storage_buffer(0, chain);
    gpu->bind_storage_buffer(1, level_table);
    gpu->bind_storage_buffer(2, query_buffer);
    gpu->bind_storage_buffer(3, samples);

    const PipelineHandle downsample = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::backdrop_downsample,
        .constants = {},
        .push_constant_bytes = 12,
    });
    const PipelineHandle sample = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::backdrop_sample,
        .constants = {},
        .push_constant_bytes = 12,
    });
    std::vector<std::array<uint32_t, 3>> pushes;
    for (uint32_t k = 1; k <= top; ++k)
    {
        pushes.push_back({ k, 0, 0 });
    }
    const std::array<uint32_t, 3> sample_push = { 0, count, top };
    std::vector<Pass> passes;
    for (const std::array<uint32_t, 3> &push : pushes)
    {
        const render::BackdropLevel &l = layout.levels[push[0]];
        passes.push_back(Pass{ .name = "downsample",
                               .accesses = { { .buffer = chain, .usage = Usage::StorageReadWrite },
                                             { .buffer = level_table, .usage = Usage::StorageRead } },
                               .record = [&, l, push](Commands &commands)
                               {
                                   commands.bind(downsample);
                                   commands.push_constants(std::as_bytes(std::span(push)));
                                   commands.dispatch(((l.width * l.height) + 63) / 64, 1, 1);
                               } });
    }
    passes.push_back(Pass{ .name = "sample",
                           .accesses = { { .buffer = chain, .usage = Usage::StorageRead },
                                         { .buffer = level_table, .usage = Usage::StorageRead },
                                         { .buffer = query_buffer, .usage = Usage::StorageRead },
                                         { .buffer = samples, .usage = Usage::StorageWrite } },
                           .record = [&](Commands &commands)
                           {
                               commands.bind(sample);
                               commands.push_constants(std::as_bytes(std::span(sample_push)));
                               commands.dispatch((count + 63) / 64, 1, 1);
                           } });
    passes.push_back(Pass{ .name = "read back",
                           .accesses = { { .buffer = chain, .usage = Usage::TransferSrc },
                                         { .buffer = samples, .usage = Usage::TransferSrc },
                                         { .buffer = chain_readback, .usage = Usage::TransferDst },
                                         { .buffer = sample_readback, .usage = Usage::TransferDst } },
                           .record = [&](Commands &commands)
                           {
                               commands.copy_buffer(chain, 0, chain_readback, 0, texel_bytes);
                               commands.copy_buffer(samples, 0, sample_readback, 0, sample_bytes);
                           } });
    passes.push_back(Pass{ .name = "host read",
                           .accesses = { { .buffer = chain_readback, .usage = Usage::HostRead },
                                         { .buffer = sample_readback, .usage = Usage::HostRead } } });
    ASSERT_TRUE(gpu->execute(passes));
    std::vector<uint32_t> gpu_texels(texels.size());
    std::memcpy(gpu_texels.data(), gpu->mapped(chain_readback).data(), texel_bytes);
    std::vector<float> gpu_samples(size_t{ count } * 8);
    std::memcpy(gpu_samples.data(), gpu->mapped(sample_readback).data(), sample_bytes);

    for (uint32_t k = 1; k <= top; ++k)
    {
        std::vector<uint32_t> cpu_texels = gpu_texels;
        ops.downsample(cpu_texels.data(), layout.levels.data(), k);
        const render::BackdropLevel &l = layout.levels[k];
        for (uint32_t y = 0; y < l.height; ++y)
        {
            for (uint32_t x = 0; x < l.width; ++x)
            {
                const std::array<float, 6> want = decoded(ops, cpu_texels, layout, k, x, y);
                const std::array<float, 6> got = decoded(ops, gpu_texels, layout, k, x, y);
                const float largest = std::max({ want[0], want[1], want[2], got[0], got[1], got[2] });
                for (size_t ch = 0; ch < 6; ++ch)
                {
                    const float step = ch < 3 ? std::max(largest / 255.0f, 0x1.0p-24f) : (1.0f / 1023.0f) + 1e-6f;
                    if (!(std::abs(got[ch] - want[ch]) <= step))
                    {
                        ASSERT_FAIL(
                            "level " + std::to_string(k) + " texel " + std::to_string(x) + ", " + std::to_string(y) +
                            " channel " + std::to_string(ch) + ": got " + std::to_string(got[ch]) + ", want " +
                            std::to_string(want[ch])
                        );
                    }
                }
            }
        }
    }
    for (uint32_t i = 0; i < count; ++i)
    {
        std::array<float, 6> want{};
        ops.sample(
            gpu_texels.data(), layout.levels.data(), top, queries[i][0], queries[i][1], queries[i][2], want.data()
        );
        for (size_t ch = 0; ch < 6; ++ch)
        {
            const float got = gpu_samples[(size_t{ i } * 8) + ((ch / 3) * 4) + (ch % 3)];
            if (!(std::abs(got - want[ch]) <= 1e-5f * std::max(1.0f, std::abs(want[ch]))))
            {
                ASSERT_FAIL(
                    "sample at " + std::to_string(queries[i][0]) + ", " + std::to_string(queries[i][1]) + " lod " +
                    std::to_string(queries[i][2]) + " channel " + std::to_string(ch) + ": got " + std::to_string(got) +
                    ", want " + std::to_string(want[ch])
                );
            }
        }
    }
    for (const BufferHandle b : { chain, level_table, query_buffer, samples, chain_readback, sample_readback })
    {
        gpu->destroy(b);
    }
    gpu.expect_clean();
}
