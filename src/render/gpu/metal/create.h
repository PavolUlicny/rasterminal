#pragma once

// The Metal layer's entry points for device selection (src/render/gpu/selection.h).

#include "src/platform/expected.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/selection.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace render::gpu::metal
{
    // Every Metal device in the system's order, each checked against the baseline, or why none
    // could be listed.
    [[nodiscard]] platform::Expected<std::vector<Candidate>, std::string> list_metal_candidates();

    // Creates the device that list_metal_candidates gave as `listed`, at `index` in its list.
    [[nodiscard]] platform::Expected<std::unique_ptr<Device>, DeviceError>
    create_metal_device(size_t index, const Candidate &listed, const DeviceRequest &request);
} // namespace render::gpu::metal
