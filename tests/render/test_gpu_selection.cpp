#include "tests/test.h"
#include "src/platform/expected.h"
#include "src/render/backend.h"
#include "src/render/gpu/ao.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/selection.h"
#include "src/render/gpu/transparency.h"
#include "tests/render/gpu_test.h"

#include <cstddef>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using render::gpu::Api;
using render::gpu::Candidate;
using render::gpu::choose_across_apis;
using render::gpu::choose_device;
using render::gpu::describe;
using render::gpu::DeviceRequest;
using render::gpu::DeviceType;
using render::gpu::Listing;

namespace
{
    // The order of a laptop with a software driver installed: CPU device first, a discrete GPU
    // the baseline rejects, then two usable GPUs.
    std::vector<Candidate> laptop()
    {
        return {
            { "llvmpipe (LLVM 20.1.2, 256 bits)", Api::Vulkan, DeviceType::Cpu, "" },
            { "Old Discrete", Api::Vulkan, DeviceType::Discrete, "descriptorBindingPartiallyBound" },
            { "AMD Radeon 780M (RADV PHOENIX)", Api::Vulkan, DeviceType::Integrated, "" },
            { "NVIDIA GeForce RTX 4060", Api::Vulkan, DeviceType::Discrete, "" },
        };
    }

    // A Mac with lavapipe and a Vulkan driver for Metal installed.
    std::vector<Candidate> mac_metal()
    {
        return { { "Apple M5", Api::Metal, DeviceType::Integrated, "" } };
    }

    std::vector<Candidate> mac_vulkan()
    {
        return {
            { "llvmpipe (LLVM 20.1.2, 128 bits)", Api::Vulkan, DeviceType::Cpu, "" },
            { "Apple M5", Api::Vulkan, DeviceType::Integrated, "" },
        };
    }

    // The combined order choose_across_apis sees on that Mac.
    std::vector<Candidate> mac()
    {
        std::vector<Candidate> all = mac_metal();
        for (Candidate &candidate : mac_vulkan())
        {
            all.push_back(std::move(candidate));
        }
        return all;
    }

    // A fake listing that counts its calls.
    struct Lister
    {
        Listing result;
        int calls = 0;

        std::function<Listing()> fn()
        {
            return [this]
            {
                calls++;
                return result;
            };
        }
    };

    Lister listing(std::vector<Candidate> candidates)
    {
        return Lister{ .result = std::move(candidates) };
    }

    Lister failed(std::string reason)
    {
        return Lister{ .result = platform::Unexpected{ std::move(reason) } };
    }

    DeviceRequest selecting(std::string selector)
    {
        DeviceRequest request;
        request.selector = std::move(selector);
        return request;
    }

    // The test binary is single-threaded here, so environment mutation is safe.
    class ScopedEnv
    {
      public:
        ScopedEnv(const char *name, const char *value) : m_name(name)
        {
            const char *was = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
            if (was != nullptr)
            {
                m_saved = was;
            }
            set(value);
        }
        ~ScopedEnv() { set(m_saved ? m_saved->c_str() : nullptr); }
        ScopedEnv(const ScopedEnv &) = delete;
        ScopedEnv &operator=(const ScopedEnv &) = delete;
        ScopedEnv(ScopedEnv &&) = delete;
        ScopedEnv &operator=(ScopedEnv &&) = delete;

      private:
        // Null unsets the variable.
        void set(const char *value)
        {
#ifdef _WIN32
            _putenv_s(m_name, value != nullptr ? value : "");
#else
            if (value != nullptr)
            {
                setenv(m_name, value, 1); // NOLINT(concurrency-mt-unsafe)
            }
            else
            {
                unsetenv(m_name); // NOLINT(concurrency-mt-unsafe)
            }
#endif
        }

        const char *m_name;
        std::optional<std::string> m_saved;
    };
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
    const std::vector<Candidate> only_cpu = { { "llvmpipe", Api::Vulkan, DeviceType::Cpu, "" } };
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
    ASSERT_TRUE(missing.error().message == "no GPU device has index 4");
    const auto unusable = choose_device(laptop(), "1");
    ASSERT_FALSE(unusable.has_value());
    ASSERT_FALSE(unusable.error().unmatched);
    ASSERT_TRUE(unusable.error().message == "Old Discrete lacks descriptorBindingPartiallyBound");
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
    ASSERT_TRUE(missing.error().message == "no GPU device name contains 'intel'");
}

TEST(gpu_selection, no_device_at_all)
{
    const auto chosen = choose_device({}, "");
    ASSERT_FALSE(chosen.has_value());
    ASSERT_TRUE(chosen.error().message == "no GPU device found");
}

TEST(gpu_selection, default_takes_metal_first_and_an_index_counts_across_apis)
{
    const auto chosen = choose_device(mac(), "");
    ASSERT_TRUE(chosen.has_value());
    ASSERT_EQ(*chosen, size_t{ 0 });
    const auto vulkan_m5 = choose_device(mac(), "2");
    ASSERT_TRUE(vulkan_m5.has_value());
    ASSERT_EQ(*vulkan_m5, size_t{ 2 });
}

// An API name takes CPU devices too, as a name does: lavapipe comes before the Vulkan M5.
TEST(gpu_selection, an_api_name_takes_that_apis_first_usable_device)
{
    const auto metal = choose_device(mac(), "metal");
    ASSERT_TRUE(metal.has_value());
    ASSERT_EQ(*metal, size_t{ 0 });
    const auto vulkan = choose_device(mac(), "VULKAN");
    ASSERT_TRUE(vulkan.has_value());
    ASSERT_EQ(*vulkan, size_t{ 1 });

    const std::vector<Candidate> old = {
        { "Apple M5", Api::Metal, DeviceType::Integrated, "" },
        { "Old GPU", Api::Vulkan, DeviceType::Discrete, "descriptorBindingPartiallyBound" },
    };
    const auto unusable = choose_device(old, "vulkan");
    ASSERT_FALSE(unusable.has_value());
    ASSERT_FALSE(unusable.error().unmatched);
    const auto absent = choose_device(laptop(), "metal");
    ASSERT_FALSE(absent.has_value());
    ASSERT_TRUE(absent.error().unmatched);
    ASSERT_TRUE(absent.error().message == "no Metal device found");
}

TEST(gpu_selection, a_device_name_wins_over_an_api_name)
{
    const std::vector<Candidate> named = {
        { "Apple M5", Api::Metal, DeviceType::Integrated, "" },
        { "Metal Translation Layer", Api::Vulkan, DeviceType::Integrated, "" },
    };
    const auto chosen = choose_device(named, "metal");
    ASSERT_TRUE(chosen.has_value());
    ASSERT_EQ(*chosen, size_t{ 1 });
}

TEST(gpu_selection, describe_names_the_index_api_type_and_what_is_missing)
{
    ASSERT_TRUE(describe(mac_metal()[0], 0) == "0: Apple M5 (Metal, integrated)");
    ASSERT_TRUE(describe(laptop()[0], 1) == "1: llvmpipe (LLVM 20.1.2, 256 bits) (Vulkan, cpu)");
    ASSERT_TRUE(
        describe(laptop()[1], 3) == "3: Old Discrete (Vulkan, discrete), lacks descriptorBindingPartiallyBound"
    );
}

TEST(gpu_selection, a_choice_metal_satisfies_never_lists_vulkan)
{
    for (const char *selector : { "", "0", "m5", "APPLE" })
    {
        Lister metal = listing(mac_metal());
        Lister vulkan = listing(mac_vulkan());
        const auto choice = choose_across_apis(selecting(selector), metal.fn(), vulkan.fn());
        ASSERT_TRUE(choice.has_value());
        ASSERT_EQ(choice->index, size_t{ 0 });
        ASSERT_EQ(choice->api_index, size_t{ 0 });
        ASSERT_TRUE(choice->candidates[0].api == Api::Metal);
        ASSERT_EQ(metal.calls, 1);
        ASSERT_EQ(vulkan.calls, 0);
    }
}

TEST(gpu_selection, vulkan_is_listed_once_when_the_choice_needs_it)
{
    struct Case
    {
        const char *selector;
        size_t index;     // in the combined list
        size_t api_index; // among Vulkan's devices
    };
    // "metal" needs Vulkan's names too, since a Vulkan device's name could contain it.
    for (const Case &c : { Case{ "1", 1, 0 }, Case{ "2", 2, 1 }, Case{ "vulkan", 1, 0 }, Case{ "llvm", 1, 0 } })
    {
        Lister metal = listing(mac_metal());
        Lister vulkan = listing(mac_vulkan());
        const auto choice = choose_across_apis(selecting(c.selector), metal.fn(), vulkan.fn());
        ASSERT_TRUE(choice.has_value());
        ASSERT_EQ(choice->index, c.index);
        ASSERT_EQ(choice->api_index, c.api_index);
        ASSERT_EQ(choice->candidates.size(), size_t{ 3 });
        ASSERT_EQ(vulkan.calls, 1);
    }
    for (const char *selector : { "metal", "7", "nosuch" })
    {
        Lister metal = listing(mac_metal());
        Lister vulkan = listing(mac_vulkan());
        (void)choose_across_apis(selecting(selector), metal.fn(), vulkan.fn());
        ASSERT_EQ(vulkan.calls, 1);
    }
    const auto unmatched =
        choose_across_apis(selecting("nosuch"), listing(mac_metal()).fn(), listing(mac_vulkan()).fn());
    ASSERT_FALSE(unmatched.has_value());
    ASSERT_TRUE(unmatched.error().unmatched);
    ASSERT_TRUE(unmatched.error().message == "no GPU device name contains 'nosuch'");
    ASSERT_EQ(unmatched.error().devices.size(), size_t{ 3 });
    ASSERT_TRUE(unmatched.error().devices[0] == "0: Apple M5 (Metal, integrated)");
    ASSERT_TRUE(unmatched.error().devices[2] == "2: Apple M5 (Vulkan, integrated)");

    // No usable Metal device: the default looks at Vulkan's.
    Lister old_metal = listing({ { "Apple M5", Api::Metal, DeviceType::Integrated, "argument buffers tier 2" } });
    Lister vulkan = listing(mac_vulkan());
    const auto fallback = choose_across_apis(selecting(""), old_metal.fn(), vulkan.fn());
    ASSERT_TRUE(fallback.has_value());
    ASSERT_EQ(fallback->index, size_t{ 2 });
    ASSERT_EQ(fallback->api_index, size_t{ 1 });
    ASSERT_EQ(vulkan.calls, 1);
}

// A missing loader or layer is the answer only when the selector can mean nothing but Vulkan, or
// when nothing was listed at all; otherwise the selection error says more.
TEST(gpu_selection, a_failed_vulkan_listing_is_the_reason_when_only_vulkan_was_meant)
{
    const std::string reason = "the Khronos validation layer is not installed";
    for (const char *selector : { "1", "vulkan", "nosuch" })
    {
        const auto choice = choose_across_apis(selecting(selector), listing(mac_metal()).fn(), failed(reason).fn());
        ASSERT_FALSE(choice.has_value());
        ASSERT_TRUE(choice.error().message == reason);
        ASSERT_FALSE(choice.error().unmatched);
        ASSERT_EQ(choice.error().devices.size(), size_t{ 1 });
    }

    const auto nothing = choose_across_apis(selecting(""), listing({}).fn(), failed("no Vulkan loader found").fn());
    ASSERT_FALSE(nothing.has_value());
    ASSERT_TRUE(nothing.error().message == "no Vulkan loader found");
    ASSERT_TRUE(nothing.error().devices.empty());

    // An unusable Metal device is still the device "0" and "apple" mean.
    const std::vector<Candidate> old_metal = { { "Apple M5", Api::Metal, DeviceType::Integrated,
                                                 "argument buffers tier 2" } };
    for (const char *selector : { "", "0", "apple" })
    {
        const auto choice = choose_across_apis(selecting(selector), listing(old_metal).fn(), failed(reason).fn());
        ASSERT_FALSE(choice.has_value());
        ASSERT_TRUE(choice.error().message != reason);
    }
}

TEST(gpu_selection, a_failed_metal_listing_is_kept)
{
    const auto nothing =
        choose_across_apis(selecting(""), failed("no Metal").fn(), failed("no Vulkan loader found").fn());
    ASSERT_FALSE(nothing.has_value());
    ASSERT_TRUE(nothing.error().message == "no Metal; no Vulkan loader found");
    const auto metal = choose_across_apis(selecting("metal"), failed("no Metal").fn(), listing(mac_vulkan()).fn());
    ASSERT_FALSE(metal.has_value());
    ASSERT_TRUE(metal.error().message == "no Metal");
    const auto vulkan = choose_across_apis(selecting(""), failed("no Metal").fn(), listing(mac_vulkan()).fn());
    ASSERT_TRUE(vulkan.has_value());
    ASSERT_EQ(vulkan->index, size_t{ 1 });
}

TEST(gpu_selection, hide_metal_lists_no_metal_device)
{
    Lister metal = listing(mac_metal());
    Lister vulkan = listing(mac_vulkan());
    DeviceRequest request = selecting("0");
    request.hide_metal = true;
    const auto choice = choose_across_apis(request, metal.fn(), vulkan.fn());
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(metal.calls, 0);
    ASSERT_EQ(choice->candidates.size(), size_t{ 2 });
    ASSERT_TRUE(choice->candidates[0].name.starts_with("llvmpipe"));
}

TEST(gpu_selection, device_hooks)
{
    const ScopedEnv hide("RASTERMINAL_GPU_HIDE_METAL", "1");
    const ScopedEnv residency("RASTERMINAL_GPU_METAL_RESIDENCY", "fallback");
    const ScopedEnv fallbacks("RASTERMINAL_GPU_VULKAN_FALLBACKS", "1");
    DeviceRequest request;
    ASSERT_FALSE(render::gpu::apply_device_hooks(request).has_value());
    ASSERT_TRUE(request.hide_metal);
    ASSERT_TRUE(request.metal_residency_fallback);
    ASSERT_TRUE(request.vulkan_fallbacks.render_passes);
    ASSERT_TRUE(request.vulkan_fallbacks.pulled_triangles);
    ASSERT_TRUE(request.vulkan_fallbacks.single_draws);
    const ScopedEnv hide_off("RASTERMINAL_GPU_HIDE_METAL", "");
    const ScopedEnv residency_off("RASTERMINAL_GPU_METAL_RESIDENCY", nullptr);
    const ScopedEnv fallbacks_off("RASTERMINAL_GPU_VULKAN_FALLBACKS", nullptr);
    ASSERT_FALSE(render::gpu::apply_device_hooks(request).has_value());
    ASSERT_FALSE(request.hide_metal);
    ASSERT_FALSE(request.metal_residency_fallback);
    ASSERT_FALSE(request.vulkan_fallbacks.render_passes);
    ASSERT_FALSE(request.vulkan_fallbacks.pulled_triangles);
    ASSERT_FALSE(request.vulkan_fallbacks.single_draws);
}

// Every overload rejects them before making a device, so the transparency, AA, AO and deformed
// suites see them too.
TEST(gpu_selection, device_hooks_rejected_by_every_backend_overload)
{
    const std::pair<const char *, const char *> bad[] = {
        { "RASTERMINAL_GPU_HIDE_METAL", "2" },
        { "RASTERMINAL_GPU_METAL_RESIDENCY", "yes" },
        { "RASTERMINAL_GPU_VULKAN_FALLBACKS", "yes" },
    };
    for (const auto &[name, value] : bad)
    {
        const ScopedEnv hook(name, value);
        const std::string want = std::string(name) + "=" + value + " is not ";
        const render::GpuOptions options;
        const auto plain = render::create_gpu_backend(options);
        const auto transparent = render::gpu::create_gpu_backend(options, render::gpu::TransparencyOptions{});
        const auto ao =
            render::gpu::create_gpu_backend(options, render::gpu::TransparencyOptions{}, render::gpu::AoOptions{});
        for (const auto *made : { &plain, &transparent, &ao })
        {
            ASSERT_FALSE(made->has_value());
            if (!made->error().message.starts_with(want))
            {
                ASSERT_FAIL("'" + made->error().message + "' does not name " + name + "=" + value);
            }
        }
    }
}
