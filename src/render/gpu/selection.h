#pragma once

// Which device --gpu picks among the devices of every graphics API: kept apart from the API calls
// so the rules are tested without a GPU.

#include "src/platform/expected.h"
#include "src/render/gpu/layer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace render::gpu
{
    enum class Api : uint8_t
    {
        Metal,
        Vulkan,
    };

    // "Metal" or "Vulkan".
    [[nodiscard]] const char *api_name(Api api);

    struct Candidate
    {
        std::string name;
        Api api = Api::Vulkan;
        DeviceType type = DeviceType::Other;
        std::string missing; // the first baseline requirement the device lacks; empty when usable
    };

    struct SelectionError
    {
        std::string message;
        // The selector names no device: an index past the last, a name no device contains, or an
        // API with no device. A device it names that lacks the baseline is not this.
        bool unmatched = false;
    };

    // An empty selector takes the first usable device that is not a CPU device, in list order. A
    // selector of digits is an index into that order. Anything else matches device names without
    // regard to case and takes the first usable match. A selector that no name contains but that
    // is a whole API name ("metal", "vulkan", without regard to case) takes the first usable
    // device of that API. A named device may be a CPU device. The error says why nothing was
    // taken.
    [[nodiscard]] platform::Expected<size_t, SelectionError>
    choose_device(std::span<const Candidate> candidates, std::string_view selector);

    // "0: Apple M5 (Metal, integrated)", with the missing requirement when there is one.
    [[nodiscard]] std::string describe(const Candidate &candidate, size_t index);

    // One API's devices in the system's order, or why it has none to offer.
    using Listing = platform::Expected<std::vector<Candidate>, std::string>;

    struct Choice
    {
        std::vector<Candidate> candidates; // Metal's, then Vulkan's when they were listed
        size_t index = 0;                  // into `candidates`
        size_t api_index = 0;              // among the chosen device's API's candidates
    };

    // The device `request` selects, with Metal's devices first. Metal is listed unless
    // request.hide_metal. Vulkan is listed once, and only when no Metal device satisfies the
    // selector. A failed listing counts as no devices. Its reason is the error when no device was
    // listed at all, and when the selector can only mean that API: for Vulkan, an index at or
    // past the Metal count, "vulkan", or a name no Metal device contains.
    [[nodiscard]] platform::Expected<Choice, DeviceError> choose_across_apis(
        const DeviceRequest &request,
        const std::function<Listing()> &list_metal,
        const std::function<Listing()> &list_vulkan
    );

    // Reads RASTERMINAL_GPU_HIDE_METAL, RASTERMINAL_GPU_METAL_RESIDENCY and
    // RASTERMINAL_GPU_VULKAN_RENDER_PASSES (CONTRIBUTING.md) into `request`. The error names the
    // variable and the value it cannot take.
    [[nodiscard]] std::optional<std::string> apply_device_hooks(DeviceRequest &request);
} // namespace render::gpu
