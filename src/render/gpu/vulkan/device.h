#pragma once

#include "src/platform/stack_thread.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/selection.h"
#include "src/render/gpu/vulkan/barriers.h"
#include "src/render/gpu/vulkan/instance.h"
#include "src/render/gpu/vulkan/physical.h"
#include "src/render/gpu/vulkan/vk.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace render::gpu::vulkan
{
    struct FormatInfo
    {
        VkFormat format;
        uint32_t bytes; // per texel
    };

    [[nodiscard]] FormatInfo format_info(Format format);

    // Throws std::runtime_error naming the call unless `result` is VK_SUCCESS, DeviceLostError
    // for VK_ERROR_DEVICE_LOST.
    void check_result(VkResult result, const char *call);

    [[nodiscard]] inline uint32_t level_size(uint32_t size, uint32_t level)
    {
        return std::max(size >> level, 1U);
    }

    class VulkanDevice final : public Device
    {
      public:
        // The device at `index` among enumerate_devices's, which must still be `listed`.
        [[nodiscard]] static platform::Expected<std::unique_ptr<Device>, DeviceError>
        create(size_t index, const Candidate &listed, const DeviceRequest &request);
        ~VulkanDevice() override;

        VulkanDevice(const VulkanDevice &) = delete;
        VulkanDevice &operator=(const VulkanDevice &) = delete;
        VulkanDevice(VulkanDevice &&) = delete;
        VulkanDevice &operator=(VulkanDevice &&) = delete;

        [[nodiscard]] const DeviceInfo &info() const override { return m_info; }

        [[nodiscard]] BufferHandle create_buffer(const BufferDesc &desc) override;
        [[nodiscard]] TextureHandle create_texture(const TextureDesc &desc) override;
        [[nodiscard]] SamplerHandle create_sampler(const SamplerDesc &desc) override;
        [[nodiscard]] PipelineHandle create_pipeline(const ComputePipelineDesc &desc) override;
        [[nodiscard]] PipelineHandle create_pipeline(const RasterPipelineDesc &desc) override;
        [[nodiscard]] bool pipelines_compiled(std::chrono::steady_clock::time_point deadline) override;
        void finish_pipelines() override;
        [[nodiscard]] size_t pipeline_count() const override { return m_pipelines.size() - 1; }
        void destroy(BufferHandle handle) override;
        void destroy(TextureHandle handle) override;

        void write_buffer(BufferHandle handle, uint64_t offset, std::span<const std::byte> bytes) override;
        void
        write_texture(TextureHandle handle, uint32_t level, uint32_t layer, std::span<const std::byte> texels) override;

        void bind_storage_buffer(uint32_t binding, BufferHandle handle) override;
        void bind_storage_image(uint32_t binding, TextureHandle handle, uint32_t level) override;
        void set_texture_slot(uint32_t slot, TextureHandle handle, View view) override;
        void set_sampler_slot(uint32_t slot, SamplerHandle handle) override;

        [[nodiscard]] bool execute(std::span<const Pass> passes) override;
        [[nodiscard]] std::span<const std::byte> mapped(BufferHandle readback) const override;
        [[nodiscard]] std::span<const PassTiming> timings() const override { return m_timings; }

        // Raster passes record inside render passes and framebuffers instead of dynamic rendering.
        // cppcheck-suppress unusedFunction -- tests read it.
        [[nodiscard]] bool uses_render_passes() const { return m_render_passes; }
        // cppcheck-suppress unusedFunction -- tests read it.
        [[nodiscard]] uint32_t draws_per_call() const { return m_draws_per_call; }

      private:
        friend class Recorder;

        struct Buffer
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            uint64_t size = 0;
            bool readback = false;
            const std::byte *mapped = nullptr;
            ResourceState state;
        };

        struct Texture
        {
            VkImage image = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            TextureDesc desc;
            VkFormat format = VK_FORMAT_UNDEFINED;
            VkImageAspectFlags aspect = 0;
            uint32_t layers = 1;
            VkImageView view = VK_NULL_HANDLE; // every level and layer, 2D, cube or 2D array
            VkImageView srgb_view = VK_NULL_HANDLE;
            VkImageView linear_view = VK_NULL_HANDLE;
            // One 2D view per level and layer, for storage images and targets; made on first use.
            std::vector<VkImageView> single_views;
            std::vector<ResourceState> levels;
        };

        struct Pipeline
        {
            std::unique_ptr<platform::StackJob<VkPipeline>> job; // until `resolve` takes its result
            VkPipeline pipeline = VK_NULL_HANDLE;
            const char *name = "";
            VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            uint32_t push_constant_bytes = 0;
            bool writes_depth = false;
        };

        // What a render pass is made from.
        struct RenderPassKey
        {
            std::vector<VkFormat> colors;
            std::vector<VkAttachmentLoadOp> color_loads;
            VkFormat depth = VK_FORMAT_UNDEFINED;
            VkAttachmentLoadOp depth_load = VK_ATTACHMENT_LOAD_OP_LOAD;
            bool depth_read_only = false;
            bool operator==(const RenderPassKey &) const = default;

            // The pass pipelines and framebuffers are made for: compatibility ignores load ops,
            // store ops and layouts, so it stands for every pass with these formats.
            static RenderPassKey compatible(std::vector<VkFormat> colors, VkFormat depth)
            {
                const size_t count = colors.size();
                return { .colors = std::move(colors),
                         .color_loads = std::vector(count, VK_ATTACHMENT_LOAD_OP_LOAD),
                         .depth = depth };
            }
        };

        struct Framebuffer
        {
            VkRenderPass pass = VK_NULL_HANDLE;
            std::vector<VkImageView> views;
            VkExtent2D size{};
            VkFramebuffer framebuffer = VK_NULL_HANDLE;
        };

        // An upload waiting for the next submission: bytes in the staging ring at `offset`.
        struct Upload
        {
            uint64_t offset = 0;
            uint64_t size = 0;
            BufferHandle buffer;
            uint64_t buffer_offset = 0;
            TextureHandle texture;
            uint32_t level = 0;
            uint32_t layer = 0;
            uint32_t first_row = 0;
            uint32_t rows = 0;
        };

        VulkanDevice() = default;
        [[nodiscard]] std::string setup(const Physical &physical, const VulkanFallbacks &forced);
        void setup_descriptors();

        [[nodiscard]] Buffer &buffer(BufferHandle handle);
        [[nodiscard]] const Buffer &buffer(BufferHandle handle) const;
        [[nodiscard]] Texture &texture(TextureHandle handle);
        // Starts `compile` on a thread of its own and adds the pipeline it makes.
        PipelineHandle add_pipeline(Pipeline made, std::function<VkPipeline()> compile);
        // The driver's part of a raster pipeline, on its job's thread. `pass` is set with m_render_passes.
        [[nodiscard]] VkPipeline compile(const RasterPipelineDesc &desc, VkRenderPass pass) const;
        // The compiled pipeline, waiting for it. Throws the driver's refusal.
        VkPipeline resolve(Pipeline &pipeline);
        VkImageView single_view(Texture &texture, uint32_t level, uint32_t layer);
        // Free the GPU objects and empty the record, leaving the index to the caller.
        void release(Buffer &buffer) noexcept;
        void release(Texture &texture) noexcept;
        uint64_t stage(std::span<const std::byte> bytes);
        void ensure_staging(uint64_t size);
        void record_uploads();
        void barrier(std::span<const Access> accesses);
        void record_pass(const Pass &pass);
        VkRenderPass render_pass(const RenderPassKey &key);
        VkFramebuffer framebuffer(VkRenderPass pass, std::span<const VkImageView> attachments, VkExtent2D size);
        [[nodiscard]] bool submit_and_wait(size_t passes);
        void name_object(VkObjectType type, uint64_t handle, const char *name);

        std::unique_ptr<Instance> m_instance;
        VkPhysicalDevice m_physical = VK_NULL_HANDLE;
        VkDevice m_device = VK_NULL_HANDLE;
        VolkDeviceTable m_vk{};
        VkQueue m_queue = VK_NULL_HANDLE;
        uint32_t m_queue_family = 0;
        VmaAllocator m_allocator = VK_NULL_HANDLE;
        VkCommandPool m_pool = VK_NULL_HANDLE;
        VkCommandBuffer m_cmd = VK_NULL_HANDLE;
        VkFence m_fence = VK_NULL_HANDLE;
        VkPhysicalDeviceLimits m_limits{};
        // Core in Vulkan 1.3, else from the KHR extensions: chosen once at setup.
        PFN_vkCmdPipelineBarrier2 m_pipeline_barrier = nullptr;
        PFN_vkCmdBeginRendering m_begin_rendering = nullptr;
        PFN_vkCmdEndRendering m_end_rendering = nullptr;
        PFN_vkCmdWriteTimestamp2 m_write_timestamp = nullptr;
        DeviceInfo m_info;
        bool m_lost = false;
        bool m_render_passes = false;
        uint32_t m_draws_per_call = 1; // indirect records one draw call takes
        std::vector<std::pair<RenderPassKey, VkRenderPass>> m_render_pass_cache;
        // A framebuffer names its views, so releasing a texture destroys those that use its views.
        std::vector<Framebuffer> m_framebuffers;

        VkDescriptorSetLayout m_storage_layout = VK_NULL_HANDLE;
        VkDescriptorSetLayout m_bindless_layout = VK_NULL_HANDLE;
        VkDescriptorPool m_descriptor_pool = VK_NULL_HANDLE;
        VkDescriptorSet m_storage_set = VK_NULL_HANDLE;
        VkDescriptorSet m_bindless_set = VK_NULL_HANDLE;
        VkPipelineLayout m_layout = VK_NULL_HANDLE;

        // Index 0 of each table is never a live resource (layer.h).
        std::vector<Buffer> m_buffers;
        std::vector<Texture> m_textures;
        std::vector<VkSampler> m_samplers;
        std::vector<Pipeline> m_pipelines;
        std::chrono::milliseconds m_compile_delay{ 0 };
        std::vector<uint32_t> m_free_buffers;
        std::vector<uint32_t> m_free_textures;

        VkBuffer m_staging = VK_NULL_HANDLE;
        VmaAllocation m_staging_allocation = VK_NULL_HANDLE;
        std::byte *m_staging_data = nullptr;
        uint64_t m_staging_size = 0;
        uint64_t m_max_allocation = 0;
        uint64_t m_staging_used = 0;
        std::vector<Upload> m_uploads;

        VkQueryPool m_queries = VK_NULL_HANDLE;
        uint32_t m_query_capacity = 0;
        float m_timestamp_period = 0.0f;
        uint64_t m_timestamp_mask = 0;
        std::vector<PassTiming> m_timings;
        std::vector<BufferHandle> m_host_reads;
        // Scratch for one barrier batch, kept to reuse its capacity.
        std::vector<VkImageMemoryBarrier2> m_image_barriers;
    };
} // namespace render::gpu::vulkan
