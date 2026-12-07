#include "src/render/gpu/vulkan/barriers.h"

#include "src/render/gpu/layer.h"

namespace render::gpu::vulkan
{
    namespace
    {
        constexpr VkPipelineStageFlags2 SHADERS = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        constexpr VkPipelineStageFlags2 DEPTH_TESTS =
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    } // namespace

    SyncPoint sync_point(Usage usage)
    {
        switch (usage)
        {
        case Usage::Sampled:
            return { SHADERS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false };
        case Usage::StorageRead:
            return { SHADERS, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, false };
        case Usage::StorageWrite:
            return { SHADERS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, true };
        case Usage::StorageReadWrite:
            return { SHADERS, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     VK_IMAGE_LAYOUT_GENERAL, true };
        case Usage::ColorTarget:
            return { VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true };
        case Usage::DepthTarget:
            return { DEPTH_TESTS,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, true };
        case Usage::DepthReadOnly:
            return { DEPTH_TESTS, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, false };
        case Usage::TransferSrc:
            return { VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false };
        case Usage::TransferDst:
            return { VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true };
        case Usage::Indirect:
            return { VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED, false };
        case Usage::Index:
            return { VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT, VK_ACCESS_2_INDEX_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                     false };
        case Usage::HostRead:
            return { VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT, VK_IMAGE_LAYOUT_UNDEFINED, false };
        }
        return {};
    }

    Barrier advance(ResourceState &state, const SyncPoint &point, bool image)
    {
        Barrier barrier;
        barrier.dst_stages = point.stages;
        barrier.dst_access = point.access;
        barrier.old_layout = state.layout;
        barrier.new_layout = image ? point.layout : VK_IMAGE_LAYOUT_UNDEFINED;
        const bool layout_change = image && state.layout != point.layout;

        if (point.write || layout_change)
        {
            barrier.needed = layout_change || state.write_stages != VK_PIPELINE_STAGE_2_NONE ||
                             state.read_stages != VK_PIPELINE_STAGE_2_NONE;
            barrier.src_stages = state.write_stages | state.read_stages;
            barrier.src_access = state.write_access;
            // A layout transition is a write the next accesses must order after, made visible to
            // this access's stages by this barrier.
            state.write_stages = point.stages;
            state.write_access = point.write ? point.access & ~(VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                                                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                                                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT)
                                             : VK_ACCESS_2_NONE;
            state.read_stages = point.write ? VK_PIPELINE_STAGE_2_NONE : point.stages;
            state.visible_stages = point.write ? VK_PIPELINE_STAGE_2_NONE : point.stages;
            state.visible_access = point.write ? VK_ACCESS_2_NONE : point.access;
            if (image)
            {
                state.layout = point.layout;
            }
            return barrier;
        }

        const bool unseen = (point.stages & ~state.visible_stages) != 0 || (point.access & ~state.visible_access) != 0;
        if (state.write_stages != VK_PIPELINE_STAGE_2_NONE && unseen)
        {
            barrier.needed = true;
            barrier.src_stages = state.write_stages;
            barrier.src_access = state.write_access;
            state.visible_stages |= point.stages;
            state.visible_access |= point.access;
        }
        state.read_stages |= point.stages;
        return barrier;
    }
} // namespace render::gpu::vulkan
