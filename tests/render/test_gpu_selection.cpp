#include "tests/test.h"
#include "src/render/gpu/vulkan/selection.h"

#include <string>
#include <vector>

using render::gpu::DeviceType;
using render::gpu::vulkan::Candidate;
using render::gpu::vulkan::choose_device;
using render::gpu::vulkan::describe;

namespace
{
    // The order of a laptop with a software driver installed: CPU device first, a discrete GPU
    // the baseline rejects, then two usable GPUs.
    std::vector<Candidate> laptop()
    {
        return {
            { "llvmpipe (LLVM 20.1.2, 256 bits)", DeviceType::Cpu, "" },
            { "Old Discrete", DeviceType::Discrete, "descriptorBindingPartiallyBound" },
            { "AMD Radeon 780M (RADV PHOENIX)", DeviceType::Integrated, "" },
            { "NVIDIA GeForce RTX 4060", DeviceType::Discrete, "" },
        };
    }
} // namespace

TEST(gpu_selection, default_takes_the_first_usable_hardware_device_in_system_order)
{
    // System order, not discrete first: the user reorders with --gpu, and the system's order is
    // what other programs show.
    const auto chosen = choose_device(laptop(), "");
    ASSERT_TRUE(chosen.has_value());
    ASSERT_EQ(*chosen, size_t{ 2 });
}

TEST(gpu_selection, default_never_takes_a_cpu_device)
{
    const std::vector<Candidate> only_cpu = { { "llvmpipe", DeviceType::Cpu, "" } };
    const auto chosen = choose_device(only_cpu, "");
    ASSERT_FALSE(chosen.has_value());
    ASSERT_FALSE(chosen.error().unmatched);
}

TEST(gpu_selection, an_index_may_name_a_cpu_device)
{
    const auto chosen = choose_device(laptop(), "0");
    ASSERT_TRUE(chosen.has_value());
    ASSERT_EQ(*chosen, size_t{ 0 });
}

// Only a selector that names nothing counts as unmatched: --backend auto falls back over an
// unusable device but not over a mistaken --gpu.
TEST(gpu_selection, an_index_out_of_range_or_unusable_is_an_error)
{
    const auto missing = choose_device(laptop(), "4");
    ASSERT_FALSE(missing.has_value());
    ASSERT_TRUE(missing.error().unmatched);
    const auto unusable = choose_device(laptop(), "1");
    ASSERT_FALSE(unusable.has_value());
    ASSERT_FALSE(unusable.error().unmatched);
    ASSERT_TRUE(unusable.error().message.find("descriptorBindingPartiallyBound") != std::string::npos);
}

TEST(gpu_selection, a_name_matches_a_substring_without_regard_to_case)
{
    const auto chosen = choose_device(laptop(), "rtx");
    ASSERT_TRUE(chosen.has_value());
    ASSERT_EQ(*chosen, size_t{ 3 });
    const auto software = choose_device(laptop(), "LLVMPIPE");
    ASSERT_TRUE(software.has_value());
    ASSERT_EQ(*software, size_t{ 0 });
}

TEST(gpu_selection, a_name_skips_unusable_matches)
{
    // "d" matches "Old Discrete" first, which lacks a feature, then the RADV device.
    const auto chosen = choose_device(laptop(), "d");
    ASSERT_TRUE(chosen.has_value());
    ASSERT_EQ(*chosen, size_t{ 2 });
    const auto unusable = choose_device(laptop(), "old");
    ASSERT_FALSE(unusable.has_value());
    ASSERT_FALSE(unusable.error().unmatched);
    const auto missing = choose_device(laptop(), "intel");
    ASSERT_FALSE(missing.has_value());
    ASSERT_TRUE(missing.error().unmatched);
}

TEST(gpu_selection, describe_names_the_index_type_and_what_is_missing)
{
    const auto devices = laptop();
    ASSERT_TRUE(describe(devices[3], 3).starts_with("3: NVIDIA GeForce RTX 4060"));
    ASSERT_TRUE(describe(devices[1], 1).find("descriptorBindingPartiallyBound") != std::string::npos);
}
