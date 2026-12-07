#pragma once

// Barrier derivation (PLAN 5.11.1): every access a pass declares becomes a sync point, and each
// resource (each mip level of a texture) carries the state that decides whether the next access
// needs a barrier. Nothing else in the layer issues barriers.

#include "src/render/gpu/layer.h"
#include "src/render/gpu/vulkan/vk.h"

namespace render::gpu::vulkan
{
    struct SyncPoint
    {
        VkPipelineStageFlags2 stages = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 access = VK_ACCESS_2_NONE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED; // images only
        bool write = false;
    };

    [[nodiscard]] SyncPoint sync_point(Usage usage);

    struct ResourceState
    {
        VkPipelineStageFlags2 write_stages = VK_PIPELINE_STAGE_2_NONE; // the last write, or layout change
        VkAccessFlags2 write_access = VK_ACCESS_2_NONE;
        VkPipelineStageFlags2 read_stages = VK_PIPELINE_STAGE_2_NONE; // reads since that write
        // What the last write was already made visible to.
        VkPipelineStageFlags2 visible_stages = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 visible_access = VK_ACCESS_2_NONE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };

    struct Barrier
    {
        bool needed = false;
        VkPipelineStageFlags2 src_stages = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 src_access = VK_ACCESS_2_NONE;
        VkPipelineStageFlags2 dst_stages = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 dst_access = VK_ACCESS_2_NONE;
        VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };

    // The barrier the access needs, and the state after it. Buffers pass image = false and their
    // layouts are ignored. A write orders after every earlier read and write; a read orders after
    // the last write unless an earlier barrier already made it visible to these stages.
    [[nodiscard]] Barrier advance(ResourceState &state, const SyncPoint &point, bool image);
} // namespace render::gpu::vulkan
