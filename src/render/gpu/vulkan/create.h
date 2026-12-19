#pragma once

// The Vulkan layer's entry points for device selection (src/render/gpu/selection.h).

#include "src/platform/expected.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/selection.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace render::gpu::vulkan
{
    // Every Vulkan device in the system's order, each checked against the baseline that
    // vulkan/physical.cpp lists (Vulkan 1.2, a graphics and compute queue, the required extensions
    // and features), or why none could be listed. `validation` picks the shared instance, as
    // DeviceRequest::validation does.
    [[nodiscard]] platform::Expected<std::vector<Candidate>, std::string> list_vulkan_candidates(bool validation);

    // Creates the device that list_vulkan_candidates gave as `listed`, at `index` in its list. It
    // enumerates again on the same shared instance, which returns the devices in the same order,
    // and fails if `index` no longer names `listed`.
    [[nodiscard]] platform::Expected<std::unique_ptr<Device>, DeviceError>
    create_vulkan_device(size_t index, const Candidate &listed, const DeviceRequest &request);
} // namespace render::gpu::vulkan
