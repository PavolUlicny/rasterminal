#include "src/render/cpu/kernels.h"
#include "src/render/gpu/layer.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"
#include "tests/test.h"

#include "rasterminal_tests_shaders.h"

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
    const PipelineHandle pipeline = gpu->create_pipeline(ComputePipelineDesc{
        .shader = test_shaders::shared_math_check,
        .constants = {},
        .push_constant_bytes = 8,
    });
    for (const shared_math_cases::Case &c : shared_math_cases::cases())
    {
        const std::vector<Input> in = shared_math_cases::inputs(c);
        const auto count = static_cast<uint32_t>(in.size());
        std::vector<float> packed(size_t{ count } * render::cpu::SHARED_INPUTS);
        for (size_t i = 0; i < in.size(); ++i)
        {
            std::memcpy(packed.data() + (i * render::cpu::SHARED_INPUTS), in[i].data(), sizeof(Input));
        }
        const uint64_t input_bytes = packed.size() * sizeof(float);
        const uint64_t bytes = uint64_t{ count } * 4 * sizeof(float);
        const BufferHandle inputs =
            gpu->create_buffer({ .size = input_bytes, .usage = { .storage = true }, .name = "inputs" });
        const BufferHandle outputs =
            gpu->create_buffer({ .size = bytes, .usage = { .storage = true, .transfer_src = true }, .name = "outputs" }
            );
        const BufferHandle readback =
            gpu->create_buffer({ .size = bytes, .usage = { .readback = true }, .name = "readback" });
        gpu->write_buffer(inputs, 0, gpu_test::bytes_of(packed));
        gpu->bind_storage_buffer(0, inputs);
        gpu->bind_storage_buffer(1, outputs);

        const std::array<uint32_t, 2> push = { static_cast<uint32_t>(c.fn), count };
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
        ASSERT_TRUE(gpu->execute(passes));
        std::vector<float> out(size_t{ count } * 4);
        std::memcpy(out.data(), gpu->mapped(readback).data(), bytes);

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
                        std::string(c.name) + ": " + shared_math_cases::describe(in[i], c.inputs, ch, got, want[ch])
                    );
                }
            }
        }
        gpu->destroy(inputs);
        gpu->destroy(outputs);
        gpu->destroy(readback);
    }
    gpu.expect_clean();
}

namespace
{
    // pow through shared_math_check, one result per (base, exponent) pair.
    std::vector<float>
    gpu_pow(render::gpu::Device &device, const render::gpu::Shader &shader, const std::vector<Input> &in)
    {
        const PipelineHandle pipeline = device.create_pipeline(ComputePipelineDesc{
            .shader = shader,
            .constants = {},
            .push_constant_bytes = 8,
        });
        const auto count = static_cast<uint32_t>(in.size());
        std::vector<float> packed(size_t{ count } * render::cpu::SHARED_INPUTS);
        for (size_t i = 0; i < in.size(); ++i)
        {
            std::memcpy(packed.data() + (i * render::cpu::SHARED_INPUTS), in[i].data(), sizeof(Input));
        }
        const uint64_t bytes = uint64_t{ count } * 4 * sizeof(float);
        const BufferHandle inputs = device.create_buffer(
            { .size = packed.size() * sizeof(float), .usage = { .storage = true }, .name = "inputs" }
        );
        const BufferHandle outputs = device.create_buffer(
            { .size = bytes, .usage = { .storage = true, .transfer_src = true }, .name = "outputs" }
        );
        const BufferHandle readback =
            device.create_buffer({ .size = bytes, .usage = { .readback = true }, .name = "readback" });
        device.write_buffer(inputs, 0, gpu_test::bytes_of(packed));
        device.bind_storage_buffer(0, inputs);
        device.bind_storage_buffer(1, outputs);
        const std::array<uint32_t, 2> push = { static_cast<uint32_t>(render::cpu::SharedFn::Pow), count };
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
        if (!device.execute(passes))
        {
            ASSERT_FAIL("the device was lost");
        }
        std::vector<float> out(count);
        for (size_t i = 0; i < out.size(); ++i)
        {
            std::memcpy(&out[i], device.mapped(readback).data() + (i * 4 * sizeof(float)), sizeof(float));
        }
        device.destroy(inputs);
        device.destroy(outputs);
        device.destroy(readback);
        return out;
    }
} // namespace

// Metal compiles fast math unless told otherwise, and its fast pow is off by up to 41 ULP for
// bases near 1 and exponents up to 40. Metal builds compile precise math on both paths, the
// metallib and the MSL the device compiles, so on Metal each path must give pow within the 16 ULP
// the Metal Shading Language allows precise pow. Precise pow stays under 2 ULP on an M5 but not on
// Apple's paravirtual device, and fast pow exceeds 16 ULP on about one input in 30. Vulkan
// promises pow no better than exp2(y * log2(x)), whose error grows with the exponent, so other
// devices only check that pow stays near.
TEST(gpu_shared_math, pow_is_precise_on_metal_on_every_path)
{
    const Gpu gpu;
    std::vector<Input> in(4096);
    for (size_t i = 0; i < in.size(); ++i)
    {
        const auto at = static_cast<uint32_t>(i);
        in[i][0] = 0.5f + (1.5f * static_cast<float>((at * 2654435761U) % 10007U) / 10007.0f);
        in[i][1] = -40.0f + (80.0f * static_cast<float>((at * 40503U) % 9973U) / 9973.0f);
    }
    std::vector<const render::gpu::Shader *> paths = { &test_shaders::shared_math_check };
    if constexpr (test_shaders::HAS_MSL_COPIES)
    {
        paths.push_back(&test_shaders::shared_math_check_msl);
    }
    const bool metal = gpu->info().api == "Metal";
    for (const render::gpu::Shader *path : paths)
    {
        const std::vector<float> out = gpu_pow(*gpu, *path, in);
        for (size_t i = 0; i < in.size(); ++i)
        {
            const double want = std::pow(static_cast<double>(in[i][0]), static_cast<double>(in[i][1]));
            const double ulp = std::ldexp(1.0, std::ilogb(want) - (std::numeric_limits<float>::digits - 1));
            const double error = std::abs(static_cast<double>(out[i]) - want);
            if (metal ? error > 16.0 * ulp : error > 1e-4 * want)
            {
                ASSERT_FAIL(
                    std::string(path == &test_shaders::shared_math_check ? "" : "MSL copy: ") +
                    shared_math_cases::describe(in[i], 2, 0, out[i], want)
                );
            }
        }
    }
    gpu.expect_clean();
}
