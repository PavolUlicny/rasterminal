#include "src/render/gpu/vulkan/device.h"

#include "src/render/gpu/layer.h"
#include "src/render/gpu/vulkan/barriers.h"
#include "src/render/gpu/vulkan/vk.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace render::gpu::vulkan
{
    namespace
    {
        bool integer_format(Format format)
        {
            return format == Format::R8Uint || format == Format::R32Uint || format == Format::RG32Uint;
        }

        VkAttachmentLoadOp load_op(LoadOp load)
        {
            switch (load)
            {
            case LoadOp::Load:
                return VK_ATTACHMENT_LOAD_OP_LOAD;
            case LoadOp::Clear:
                return VK_ATTACHMENT_LOAD_OP_CLEAR;
            case LoadOp::DontCare:
                break;
            }
            return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        }

        // Pass code knows what every argument record holds; these are the sizes Vulkan reads.
        constexpr uint32_t INDEXED_RECORD_BYTES = 20;
        constexpr uint32_t RECORD_BYTES = 16;
    } // namespace

    // What a pass's record function calls. Arguments name resources by handle, which the device
    // resolves here; validation catches an access the pass did not declare. A command against
    // layer.h's rules throws before it reaches Vulkan.
    class Recorder final : public Commands
    {
      public:
        Recorder(VulkanDevice &device, bool raster, bool depth_read_only)
            : m_device(&device), m_raster(raster), m_depth_read_only(depth_read_only)
        {
        }

        void bind(PipelineHandle pipeline) override
        {
            if (pipeline.index == 0 || pipeline.index >= m_device->m_pipelines.size())
            {
                throw std::invalid_argument("bind: not a pipeline");
            }
            const auto &bound = m_device->m_pipelines[pipeline.index];
            if ((bound.bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) != m_raster)
            {
                throw std::invalid_argument(
                    "bind: a raster pipeline needs a pass with targets, and a compute one a pass without"
                );
            }
            if (bound.writes_depth && m_depth_read_only)
            {
                throw std::invalid_argument("bind: a pipeline that writes depth in a pass with read-only depth");
            }
            m_device->m_vk.vkCmdBindPipeline(m_device->m_cmd, bound.bind_point, bound.pipeline);
            m_bound = true;
            m_push_owed = bound.push_constant_bytes != 0;
        }

        void push_constants(std::span<const std::byte> bytes) override
        {
            require_bind("push_constants");
            if (bytes.size() > MAX_PUSH_CONSTANT_BYTES || bytes.size() % 4 != 0)
            {
                throw std::invalid_argument("push_constants: at most 128 bytes, in whole words");
            }
            m_device->m_vk.vkCmdPushConstants(
                m_device->m_cmd, m_device->m_layout, VK_SHADER_STAGE_ALL, 0, static_cast<uint32_t>(bytes.size()),
                bytes.data()
            );
            m_push_owed = false;
        }

        void dispatch(uint32_t x, uint32_t y, uint32_t z) override
        {
            require_compute("dispatch");
            require_ready("dispatch");
            if (x == 0 || y == 0 || z == 0)
            {
                return;
            }
            m_device->m_vk.vkCmdDispatch(m_device->m_cmd, x, y, z);
        }

        void bind_index_buffer(BufferHandle buffer, uint64_t offset) override
        {
            m_device->m_vk.vkCmdBindIndexBuffer(
                m_device->m_cmd, m_device->buffer(buffer).buffer, offset, VK_INDEX_TYPE_UINT32
            );
            m_indexed = true;
        }

        void draw_indexed_indirect(BufferHandle arguments, uint64_t offset, uint32_t count) override
        {
            require_raster("draw_indexed_indirect");
            require_ready("draw_indexed_indirect");
            if (!m_indexed)
            {
                throw std::invalid_argument("draw_indexed_indirect: no bind_index_buffer earlier in the pass");
            }
            VkBuffer buffer = m_device->buffer(arguments).buffer;
            for (uint32_t done = 0; done < count;)
            {
                const uint32_t draws = std::min(count - done, m_device->m_draws_per_call);
                m_device->m_vk.vkCmdDrawIndexedIndirect(
                    m_device->m_cmd, buffer, offset + (uint64_t{ done } * INDEXED_RECORD_BYTES), draws,
                    INDEXED_RECORD_BYTES
                );
                done += draws;
            }
        }

        void draw_indirect(BufferHandle arguments, uint64_t offset, uint32_t count) override
        {
            require_raster("draw_indirect");
            require_ready("draw_indirect");
            VkBuffer buffer = m_device->buffer(arguments).buffer;
            for (uint32_t done = 0; done < count;)
            {
                const uint32_t draws = std::min(count - done, m_device->m_draws_per_call);
                m_device->m_vk.vkCmdDrawIndirect(
                    m_device->m_cmd, buffer, offset + (uint64_t{ done } * RECORD_BYTES), draws, RECORD_BYTES
                );
                done += draws;
            }
        }

        void set_scissor(uint32_t x, uint32_t y, uint32_t width, uint32_t height) override
        {
            require_raster("set_scissor");
            const VkRect2D rect{ { static_cast<int32_t>(x), static_cast<int32_t>(y) }, { width, height } };
            m_device->m_vk.vkCmdSetScissor(m_device->m_cmd, 0, 1, &rect);
        }

        void fill_buffer(BufferHandle buffer, uint64_t offset, uint64_t size, uint8_t value) override
        {
            require_compute("fill_buffer");
            if (offset % 4 != 0 || size % 4 != 0)
            {
                throw std::invalid_argument("fill_buffer: offset and size must be multiples of 4");
            }
            // Vulkan fills whole words, so every byte of the word is the value.
            const uint32_t word = uint32_t{ value } * 0x01010101U;
            m_device->m_vk.vkCmdFillBuffer(m_device->m_cmd, m_device->buffer(buffer).buffer, offset, size, word);
        }

        void copy_buffer(
            BufferHandle source, uint64_t source_offset, BufferHandle target, uint64_t target_offset, uint64_t size
        ) override
        {
            require_compute("copy_buffer");
            const VkBufferCopy region{ source_offset, target_offset, size };
            m_device->m_vk.vkCmdCopyBuffer(
                m_device->m_cmd, m_device->buffer(source).buffer, m_device->buffer(target).buffer, 1, &region
            );
        }

        void
        copy_texture_to_buffer(TextureHandle texture, uint32_t level, BufferHandle buffer, uint64_t offset) override
        {
            require_compute("copy_texture_to_buffer");
            const VulkanDevice::Texture &t = m_device->texture(texture);
            if (offset % format_info(t.desc.format).bytes != 0)
            {
                throw std::invalid_argument("copy_texture_to_buffer: the offset is not a multiple of the texel size");
            }
            const VkBufferImageCopy region{
                .bufferOffset = offset,
                .imageSubresource = { t.aspect, level, 0, 1 },
                .imageExtent = { level_size(t.desc.width, level), level_size(t.desc.height, level), 1 },
            };
            m_device->m_vk.vkCmdCopyImageToBuffer(
                m_device->m_cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_device->buffer(buffer).buffer, 1,
                &region
            );
        }

      private:
        void require_raster(const char *command) const
        {
            if (!m_raster)
            {
                throw std::invalid_argument(std::string(command) + ": only in a pass with targets");
            }
        }

        void require_compute(const char *command) const
        {
            if (m_raster)
            {
                throw std::invalid_argument(std::string(command) + ": only in a pass without targets");
            }
        }

        void require_bind(const char *command) const
        {
            if (!m_bound)
            {
                throw std::invalid_argument(std::string(command) + ": no bind earlier in the pass");
            }
        }

        // A draw or dispatch: after a bind, with the push constants its pipeline declares.
        void require_ready(const char *command) const
        {
            require_bind(command);
            if (m_push_owed)
            {
                throw std::invalid_argument(
                    std::string(command) + ": the bound pipeline's push constants were not set since its bind"
                );
            }
        }

        VulkanDevice *m_device;
        bool m_raster;
        bool m_depth_read_only;
        bool m_bound = false;
        bool m_push_owed = false;
        bool m_indexed = false;
    };

    void VulkanDevice::barrier(std::span<const Access> accesses)
    {
        VkMemoryBarrier2 memory{ .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        bool buffers = false;
        m_image_barriers.clear();
        for (const Access &access : accesses)
        {
            SyncPoint point = sync_point(access.usage);
            if (m_render_passes && access.usage == Usage::DepthReadOnly)
            {
                // A render pass stores even a read-only depth target, which is a write.
                point.access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                point.write = true;
            }
            if (access.buffer.index != 0)
            {
                if (access.usage == Usage::HostRead)
                {
                    m_host_reads.push_back(access.buffer);
                }
                // Buffers share one global barrier: drivers gain nothing from buffer ranges.
                const Barrier b = advance(buffer(access.buffer).state, point, false);
                if (b.needed)
                {
                    buffers = true;
                    memory.srcStageMask |= b.src_stages;
                    memory.srcAccessMask |= b.src_access;
                    memory.dstStageMask |= b.dst_stages;
                    memory.dstAccessMask |= b.dst_access;
                }
                continue;
            }
            Texture &t = texture(access.texture);
            const uint32_t end = std::min(access.level + std::max(access.level_count, 1U), t.desc.levels);
            for (uint32_t level = access.level; level < end; level++)
            {
                const Barrier b = advance(t.levels[level], point, true);
                if (!b.needed)
                {
                    continue;
                }
                m_image_barriers.push_back({
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = b.src_stages,
                    .srcAccessMask = b.src_access,
                    .dstStageMask = b.dst_stages,
                    .dstAccessMask = b.dst_access,
                    .oldLayout = b.old_layout,
                    .newLayout = b.new_layout,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = t.image,
                    .subresourceRange = { t.aspect, level, 1, 0, t.layers },
                });
            }
        }
        if (!buffers && m_image_barriers.empty())
        {
            return;
        }
        const VkDependencyInfo dependency{
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = buffers ? 1U : 0U,
            .pMemoryBarriers = &memory,
            .imageMemoryBarrierCount = static_cast<uint32_t>(m_image_barriers.size()),
            .pImageMemoryBarriers = m_image_barriers.data(),
        };
        m_pipeline_barrier(m_cmd, &dependency);
    }

    // Copies the staged bytes into place. Every target is first ordered after its earlier use;
    // sampled textures then rest in the layout their slots read.
    void VulkanDevice::record_uploads()
    {
        if (m_uploads.empty())
        {
            return;
        }
        check_result(vmaFlushAllocation(m_allocator, m_staging_allocation, 0, m_staging_used), "vmaFlushAllocation");

        std::vector<Access> targets;
        targets.reserve(m_uploads.size());
        for (const Upload &upload : m_uploads)
        {
            targets.push_back(
                upload.buffer.index != 0
                    ? Access{ .buffer = upload.buffer, .usage = Usage::TransferDst }
                    : Access{ .texture = upload.texture, .usage = Usage::TransferDst, .level = upload.level }
            );
        }
        // Writes between two executes never overlap (layer.h), so the copies need no order among
        // themselves: one barrier per resource orders them all after its earlier use.
        const auto key = [](const Access &a)
        { return std::array<uint32_t, 3>{ a.buffer.index, a.texture.index, a.level }; };
        std::ranges::sort(targets, {}, key);
        const auto [first, last] = std::ranges::unique(targets, {}, key);
        targets.erase(first, last);
        barrier(targets);

        for (const Upload &upload : m_uploads)
        {
            if (upload.buffer.index != 0)
            {
                const VkBufferCopy region{ upload.offset, upload.buffer_offset, upload.size };
                m_vk.vkCmdCopyBuffer(m_cmd, m_staging, buffer(upload.buffer).buffer, 1, &region);
                continue;
            }
            const Texture &t = texture(upload.texture);
            const VkBufferImageCopy region{
                .bufferOffset = upload.offset,
                .imageSubresource = { t.aspect, upload.level, upload.layer, 1 },
                .imageOffset = { 0, static_cast<int32_t>(upload.first_row), 0 },
                .imageExtent = { level_size(t.desc.width, upload.level), upload.rows, 1 },
            };
            m_vk.vkCmdCopyBufferToImage(m_cmd, m_staging, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        }

        std::erase_if(
            targets, [this](const Access &a) { return a.texture.index == 0 || !texture(a.texture).desc.usage.sampled; }
        );
        for (Access &a : targets)
        {
            a.usage = Usage::Sampled;
        }
        barrier(targets);
    }

    void VulkanDevice::record_pass(const Pass &pass)
    {
        const bool raster = !pass.color_targets.empty() || pass.depth_target.has_value();
        std::vector<Access> accesses = pass.accesses;
        std::ranges::transform(
            pass.color_targets, std::back_inserter(accesses), [](const ColorTarget &target)
            { return Access{ .texture = target.texture, .usage = Usage::ColorTarget, .level = target.level }; }
        );
        if (pass.depth_target)
        {
            accesses.push_back({
                .texture = pass.depth_target->texture,
                .usage = pass.depth_target->read_only ? Usage::DepthReadOnly : Usage::DepthTarget,
            });
        }
        barrier(accesses);

        Recorder recorder(*this, raster, pass.depth_target && pass.depth_target->read_only);
        if (!raster)
        {
            if (pass.record)
            {
                pass.record(recorder);
            }
            return;
        }

        std::vector<VkRenderingAttachmentInfo> colors;
        colors.reserve(pass.color_targets.size());
        RenderPassKey key;
        // The smallest target bounds the area, as on Metal.
        VkExtent2D targets{ UINT32_MAX, UINT32_MAX };
        const auto fit = [&targets](uint32_t width, uint32_t height)
        { targets = { std::min(targets.width, width), std::min(targets.height, height) }; };
        for (const ColorTarget &target : pass.color_targets)
        {
            Texture &t = texture(target.texture);
            if (target.level >= t.desc.levels)
            {
                throw std::invalid_argument(std::string("pass ") + pass.name + ": no such target level");
            }
            VkClearValue clear{};
            if (integer_format(t.desc.format))
            {
                std::ranges::copy(target.clear_uint, clear.color.uint32);
            }
            else
            {
                std::ranges::copy(target.clear, clear.color.float32);
            }
            colors.push_back({
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = single_view(t, target.level, 0),
                .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .loadOp = load_op(target.load),
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .clearValue = clear,
            });
            key.colors.push_back(t.format);
            key.color_loads.push_back(colors.back().loadOp);
            fit(level_size(t.desc.width, target.level), level_size(t.desc.height, target.level));
        }
        VkRenderingAttachmentInfo depth{ .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        if (pass.depth_target)
        {
            const DepthTarget &target = *pass.depth_target;
            Texture &t = texture(target.texture);
            if (target.layer >= t.layers)
            {
                throw std::invalid_argument(std::string("pass ") + pass.name + ": no such depth layer");
            }
            depth.imageView = single_view(t, 0, target.layer);
            depth.imageLayout =
                target.read_only ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            // A read-only target keeps its contents. Dynamic rendering leaves it unstored, so it
            // does not count as a write; render passes store it (render_pass).
            depth.loadOp = target.read_only ? VK_ATTACHMENT_LOAD_OP_LOAD : load_op(target.load);
            depth.storeOp = target.read_only ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
            depth.clearValue.depthStencil.depth = target.clear;
            key.depth = t.format;
            key.depth_load = depth.loadOp;
            key.depth_read_only = target.read_only;
            fit(t.desc.width, t.desc.height);
        }
        VkExtent2D extent = targets;
        if (pass.width != 0 || pass.height != 0)
        {
            if (pass.width == 0 || pass.height == 0 || pass.width > targets.width || pass.height > targets.height)
            {
                throw std::invalid_argument(std::string("pass ") + pass.name + ": area outside its targets");
            }
            extent = { pass.width, pass.height };
        }

        if (m_render_passes)
        {
            std::vector<VkImageView> views;
            std::vector<VkClearValue> clears;
            for (const VkRenderingAttachmentInfo &attachment : colors)
            {
                views.push_back(attachment.imageView);
                clears.push_back(attachment.clearValue);
            }
            if (pass.depth_target)
            {
                views.push_back(depth.imageView);
                clears.push_back(depth.clearValue);
            }
            // A framebuffer serves every render pass compatible with the one it was made for.
            VkFramebuffer frame =
                framebuffer(render_pass(RenderPassKey::compatible(key.colors, key.depth)), views, targets);
            const VkRenderPassBeginInfo begin{
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = render_pass(key),
                .framebuffer = frame,
                .renderArea = { { 0, 0 }, extent },
                .clearValueCount = static_cast<uint32_t>(clears.size()),
                .pClearValues = clears.data(),
            };
            m_vk.vkCmdBeginRenderPass(m_cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
        }
        else
        {
            const VkRenderingInfo rendering{
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = { { 0, 0 }, extent },
                .layerCount = 1,
                .colorAttachmentCount = static_cast<uint32_t>(colors.size()),
                .pColorAttachments = colors.data(),
                .pDepthAttachment = pass.depth_target ? &depth : nullptr,
            };
            m_begin_rendering(m_cmd, &rendering);
        }
        const auto end = [this]
        {
            if (m_render_passes)
            {
                m_vk.vkCmdEndRenderPass(m_cmd);
            }
            else
            {
                m_end_rendering(m_cmd);
            }
        };
        // A negative height puts NDC +y at the top, as Metal does, so both backends share shaders
        // and winding.
        const VkViewport viewport{
            .x = 0.0f,
            .y = static_cast<float>(extent.height),
            .width = static_cast<float>(extent.width),
            .height = -static_cast<float>(extent.height),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        m_vk.vkCmdSetViewport(m_cmd, 0, 1, &viewport);
        const VkRect2D scissor{ { 0, 0 }, extent };
        m_vk.vkCmdSetScissor(m_cmd, 0, 1, &scissor);
        if (pass.record)
        {
            try
            {
                pass.record(recorder);
            }
            catch (...)
            {
                // Ending the command buffer inside a render scope is invalid; execute drops it.
                end();
                throw;
            }
        }
        end();
    }

    // Each attachment stays in the layout the barriers gave it, so the pass makes no layout
    // transitions and needs no subpass dependencies: the barriers before it order everything.
    VkRenderPass VulkanDevice::render_pass(const RenderPassKey &key)
    {
        const auto cached =
            std::ranges::find(m_render_pass_cache, key, &decltype(m_render_pass_cache)::value_type::first);
        if (cached != m_render_pass_cache.end())
        {
            return cached->second;
        }
        std::vector<VkAttachmentDescription> attachments;
        std::vector<VkAttachmentReference> color_refs;
        for (size_t i = 0; i < key.colors.size(); i++)
        {
            attachments.push_back({
                .format = key.colors[i],
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = key.color_loads[i],
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            });
            color_refs.push_back({ static_cast<uint32_t>(i), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL });
        }
        const VkImageLayout depth_layout =
            key.depth_read_only ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        const VkAttachmentReference depth_ref{ static_cast<uint32_t>(attachments.size()), depth_layout };
        const bool has_depth = key.depth != VK_FORMAT_UNDEFINED;
        if (has_depth)
        {
            // The devices that need render passes lack VK_EXT_load_store_op_none, so even a
            // read-only target is stored; barrier counts that as a write.
            attachments.push_back({
                .format = key.depth,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = key.depth_load,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = depth_layout,
                .finalLayout = depth_layout,
            });
        }
        const VkSubpassDescription subpass{
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = static_cast<uint32_t>(color_refs.size()),
            .pColorAttachments = color_refs.data(),
            .pDepthStencilAttachment = has_depth ? &depth_ref : nullptr,
        };
        const VkRenderPassCreateInfo create_info{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = static_cast<uint32_t>(attachments.size()),
            .pAttachments = attachments.data(),
            .subpassCount = 1,
            .pSubpasses = &subpass,
        };
        std::pair<RenderPassKey, VkRenderPass> made{ key, VK_NULL_HANDLE };
        m_render_pass_cache.reserve(m_render_pass_cache.size() + 1);
        check_result(m_vk.vkCreateRenderPass(m_device, &create_info, nullptr, &made.second), "vkCreateRenderPass");
        m_render_pass_cache.push_back(std::move(made));
        return m_render_pass_cache.back().second;
    }

    VkFramebuffer
    VulkanDevice::framebuffer(VkRenderPass pass, std::span<const VkImageView> attachments, VkExtent2D size)
    {
        const auto cached = std::ranges::find_if(
            m_framebuffers,
            [&](const Framebuffer &f)
            {
                return f.pass == pass && f.size.width == size.width && f.size.height == size.height &&
                       std::ranges::equal(f.views, attachments);
            }
        );
        if (cached != m_framebuffers.end())
        {
            return cached->framebuffer;
        }
        Framebuffer made{ .pass = pass, .views = { attachments.begin(), attachments.end() }, .size = size };
        m_framebuffers.reserve(m_framebuffers.size() + 1);
        const VkFramebufferCreateInfo create_info{
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = pass,
            .attachmentCount = static_cast<uint32_t>(attachments.size()),
            .pAttachments = attachments.data(),
            .width = size.width,
            .height = size.height,
            .layers = 1,
        };
        check_result(
            m_vk.vkCreateFramebuffer(m_device, &create_info, nullptr, &made.framebuffer), "vkCreateFramebuffer"
        );
        m_framebuffers.push_back(std::move(made));
        return m_framebuffers.back().framebuffer;
    }

    bool VulkanDevice::execute(std::span<const Pass> passes)
    {
        if (m_lost)
        {
            return false;
        }
        m_timings.clear();
        m_host_reads.clear();
        const bool timed = m_info.timestamps && !passes.empty();
        // One timestamp after the uploads and one after each pass. A pass's time runs from the
        // previous pass's end, so the passes partition the frame and their times add up to it.
        const size_t queries = passes.size() + 1;
        if (timed && m_query_capacity < queries)
        {
            if (m_queries != VK_NULL_HANDLE)
            {
                m_vk.vkDestroyQueryPool(m_device, m_queries, nullptr);
                m_queries = VK_NULL_HANDLE;
                m_query_capacity = 0;
            }
            const auto capacity = static_cast<uint32_t>(queries);
            const VkQueryPoolCreateInfo create_info{
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = capacity,
            };
            check_result(m_vk.vkCreateQueryPool(m_device, &create_info, nullptr, &m_queries), "vkCreateQueryPool");
            m_query_capacity = capacity;
        }

        const VkCommandBufferBeginInfo begin{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        check_result(m_vk.vkBeginCommandBuffer(m_cmd, &begin), "vkBeginCommandBuffer");
        try
        {
            if (timed)
            {
                m_vk.vkCmdResetQueryPool(m_cmd, m_queries, 0, static_cast<uint32_t>(queries));
            }
            record_uploads();
            if (timed)
            {
                m_write_timestamp(m_cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_queries, 0);
            }
            const std::array<VkDescriptorSet, 2> sets = { m_storage_set, m_bindless_set };
            for (const VkPipelineBindPoint point : { VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_BIND_POINT_GRAPHICS })
            {
                m_vk.vkCmdBindDescriptorSets(m_cmd, point, m_layout, 0, 2, sets.data(), 0, nullptr);
            }
            for (size_t i = 0; i < passes.size(); i++)
            {
                record_pass(passes[i]);
                if (timed)
                {
                    m_write_timestamp(
                        m_cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_queries, static_cast<uint32_t>(i + 1)
                    );
                }
            }
        }
        catch (...)
        {
            // The resource states now describe commands that never run, so later barriers would
            // be wrong. The device reports itself lost and the caller makes a new one.
            m_vk.vkEndCommandBuffer(m_cmd);
            m_vk.vkResetCommandBuffer(m_cmd, 0);
            m_lost = true;
            throw;
        }
        if (!submit_and_wait(timed ? passes.size() : 0))
        {
            return false;
        }
        for (size_t i = 0; i < m_timings.size(); i++)
        {
            m_timings[i].pass = passes[i].name;
        }
        return true;
    }

    bool VulkanDevice::submit_and_wait(size_t timed_passes)
    {
        const VkSubmitInfo submit{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &m_cmd,
        };
        const char *call = "vkEndCommandBuffer";
        VkResult result = m_vk.vkEndCommandBuffer(m_cmd);
        if (result == VK_SUCCESS)
        {
            call = "vkQueueSubmit";
            result = m_vk.vkQueueSubmit(m_queue, 1, &submit, m_fence);
        }
        if (result == VK_SUCCESS)
        {
            call = "vkWaitForFences";
            result = m_vk.vkWaitForFences(m_device, 1, &m_fence, VK_TRUE, UINT64_MAX);
        }
        m_uploads.clear();
        m_staging_used = 0;
        if (result != VK_SUCCESS)
        {
            // As in execute, the resource states describe commands that did not run to their end.
            m_lost = true;
            if (result == VK_ERROR_DEVICE_LOST)
            {
                return false;
            }
        }
        check_result(result, call);
        check_result(m_vk.vkResetFences(m_device, 1, &m_fence), "vkResetFences");

        for (const BufferHandle read : m_host_reads)
        {
            check_result(
                vmaInvalidateAllocation(m_allocator, buffer(read).allocation, 0, VK_WHOLE_SIZE),
                "vmaInvalidateAllocation"
            );
        }
        if (timed_passes == 0)
        {
            return true;
        }
        std::vector<uint64_t> ticks(timed_passes + 1);
        result = m_vk.vkGetQueryPoolResults(
            m_device, m_queries, 0, static_cast<uint32_t>(ticks.size()), ticks.size() * sizeof(uint64_t), ticks.data(),
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
        );
        if (result == VK_ERROR_DEVICE_LOST)
        {
            m_lost = true;
            return false;
        }
        check_result(result, "vkGetQueryPoolResults");
        m_timings.resize(timed_passes);
        for (size_t i = 0; i < timed_passes; i++)
        {
            // KosmicKrisp reads 0 for the timestamp after the last pass; such a pass takes 0 ms
            // rather than a wrapped difference.
            if (ticks[i] == 0 || ticks[i + 1] == 0)
            {
                continue;
            }
            // The counter wraps at its valid bits, so the masked difference stays right across one wrap.
            const uint64_t elapsed = (ticks[i + 1] - ticks[i]) & m_timestamp_mask;
            m_timings[i].ms = static_cast<double>(elapsed) * static_cast<double>(m_timestamp_period) * 1e-6;
        }
        return true;
    }
} // namespace render::gpu::vulkan
