#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"
#include "tests/test.h"

#include "rasterminal_tests_shaders.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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
using shared_math_cases::Color;

namespace
{
    // Vulkan leaves NaN and infinity results undefined without shaderSignedZeroInfNanPreserve and
    // lets float32 subnormals flush to zero, so the GPU half checks finite, normal or zero inputs
    // whose results are finite, and takes zero for a subnormal result. The CPU half covers the rest.
    bool checked_on_gpu(const shared_math_cases::Case &c, const Color &in, const shared_math_cases::DColor &want)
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
        if (std::abs(want) < static_cast<double>(std::numeric_limits<float>::min()) && got == 0.0f)
        {
            return true;
        }
        return shared_math_cases::within(c.gpu_abs_bound, c.gpu_rel_bound, got, want);
    }

    std::string describe(const Color &in, size_t channel, float got, double want)
    {
        std::array<char, 200> text{};
        std::snprintf(
            text.data(), text.size(), "input (%.9g, %.9g, %.9g) channel %zu: got %.9g, want %.12g",
            static_cast<double>(in[0]), static_cast<double>(in[1]), static_cast<double>(in[2]), channel,
            static_cast<double>(got), want
        );
        return text.data();
    }
} // namespace

TEST(gpu_shared_math, every_function_is_within_its_bound_of_the_double_reference)
{
    const Gpu gpu;
    const PipelineHandle pipeline = gpu->create_pipeline(ComputePipelineDesc{
        .shader = gpu_test::shader(test_shaders::shared_math_check),
        .constants = {},
        .push_constant_bytes = 8,
    });
    for (const shared_math_cases::Case &c : shared_math_cases::cases())
    {
        const std::vector<Color> in = shared_math_cases::inputs(c);
        const auto count = static_cast<uint32_t>(in.size());
        std::vector<float> packed(size_t{ count } * 4);
        for (size_t i = 0; i < in.size(); ++i)
        {
            std::memcpy(packed.data() + (i * 4), in[i].data(), sizeof(Color));
        }
        const uint64_t bytes = packed.size() * sizeof(float);
        const BufferHandle inputs =
            gpu->create_buffer({ .size = bytes, .usage = { .storage = true }, .name = "inputs" });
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
        std::vector<float> out(packed.size());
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
                    ASSERT_FAIL(std::string(c.name) + ": " + describe(in[i], ch, got, want[ch]));
                }
            }
        }
        gpu->destroy(inputs);
        gpu->destroy(outputs);
        gpu->destroy(readback);
    }
    gpu.expect_clean();
}
