#pragma once

#include "src/render/gpu/selection.h"
#include "src/render/gpu/vulkan/vk.h"

#include <cstdint>
#include <string>
#include <vector>

namespace render::gpu::vulkan
{
    // A physical device as the backend sees it: what selection needs, and what device creation
    // enables.
    struct Physical
    {
        VkPhysicalDevice handle = VK_NULL_HANDLE;
        Candidate candidate;
        std::string driver;
        VkDriverId driver_id = VK_DRIVER_ID_MAX_ENUM; // left so below Vulkan 1.2
        uint32_t api_version = 0;                     // the device's version capped at the instance's
        uint32_t queue_family = UINT32_MAX;
        bool core13 = false; // dynamic rendering and synchronization2 are core
        // Raster passes use dynamic rendering, else render passes and framebuffers, whose
        // attachments need separate depth layouts. Also false where the driver's is broken.
        bool dynamic_rendering = false;
        bool separate_depth_layouts = false;
        // Fragment shaders read primitive ids (the Geometry capability), and indexed draws take
        // any 32-bit index; without both, triangle draws pull their indices.
        bool geometry_shader = false;
        bool full_draw_index = false;
        bool multi_draw_indirect = false; // indirect draws take more than one record per call
        bool memory_budget = false;
        bool portability_subset = false;
        uint32_t timestamp_bits = 0; // valid bits of the queue's timestamps; 0 when passes cannot be timed
        VkPhysicalDeviceLimits limits{};
        uint64_t max_allocation = 0; // maxMemoryAllocationSize; left 0 below Vulkan 1.2, which the baseline rejects
    };

    // Every device in the system's order, each checked against the baseline.
    [[nodiscard]] std::vector<Physical> enumerate_devices(VkInstance instance, uint32_t instance_api);
} // namespace render::gpu::vulkan
