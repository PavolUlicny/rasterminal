#include "src/render/gpu/vulkan/device.h"

#include "src/platform/expected.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/selection.h"
#include "src/render/gpu/vulkan/create.h"
#include "src/render/gpu/vulkan/instance.h"
#include "src/render/gpu/vulkan/physical.h"
#include "src/render/gpu/vulkan/vk.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace render::gpu::vulkan
{
    namespace
    {
        constexpr uint64_t MIN_STAGING_BYTES = uint64_t{ 16 } << 20U;
        // Image copies need offsets that are multiples of the texel size; 16 covers RGBA32F.
        constexpr uint64_t STAGING_ALIGNMENT = 16;

        // The flag when `on`, else no flags.
        template <class Bit> VkFlags when(bool on, Bit bit)
        {
            return on ? static_cast<VkFlags>(bit) : 0U;
        }

        VkImageViewType view_type(TextureKind kind)
        {
            switch (kind)
            {
            case TextureKind::Cube:
                return VK_IMAGE_VIEW_TYPE_CUBE;
            case TextureKind::Array:
                return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            case TextureKind::Flat:
                break;
            }
            return VK_IMAGE_VIEW_TYPE_2D;
        }

        uint64_t align_up(uint64_t value, uint64_t alignment)
        {
            return (value + alignment - 1) / alignment * alignment;
        }

        // The budget of the largest device-local heap, or on an integrated GPU of the largest heap,
        // since all of them are system memory: AMD's Windows driver flags only two heaps of 256 MiB
        // as device-local there, takes allocations beyond their size and draws from them as fast. VMA
        // reports VK_EXT_memory_budget's figure when the extension is enabled, else 80% of the heap.
        uint64_t memory_budget(VmaAllocator allocator, VkPhysicalDevice physical, DeviceType type)
        {
            VkPhysicalDeviceMemoryProperties memory{};
            vkGetPhysicalDeviceMemoryProperties(physical, &memory);
            std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
            vmaGetHeapBudgets(allocator, budgets.data());
            uint64_t best = 0;
            uint64_t best_size = 0;
            for (uint32_t i = 0; i < memory.memoryHeapCount; i++)
            {
                const VkMemoryHeap &heap = memory.memoryHeaps[i];
                const bool counts =
                    type == DeviceType::Integrated || (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
                if (!counts || heap.size <= best_size)
                {
                    continue;
                }
                best_size = heap.size;
                best = budgets[i].budget;
            }
            return best;
        }
    } // namespace

    FormatInfo format_info(Format format)
    {
        switch (format)
        {
        case Format::RGBA8Unorm:
            return { VK_FORMAT_R8G8B8A8_UNORM, 4 };
        case Format::RGBA8Srgb:
            return { VK_FORMAT_R8G8B8A8_SRGB, 4 };
        case Format::RGBA16Unorm:
            return { VK_FORMAT_R16G16B16A16_UNORM, 8 };
        case Format::RGBA16Float:
            return { VK_FORMAT_R16G16B16A16_SFLOAT, 8 };
        case Format::RGBA32Float:
            return { VK_FORMAT_R32G32B32A32_SFLOAT, 16 };
        case Format::RGB9E5Float:
            return { VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 4 };
        case Format::RG16Float:
            return { VK_FORMAT_R16G16_SFLOAT, 4 };
        case Format::R16Float:
            return { VK_FORMAT_R16_SFLOAT, 2 };
        case Format::R32Float:
            return { VK_FORMAT_R32_SFLOAT, 4 };
        case Format::R8Uint:
            return { VK_FORMAT_R8_UINT, 1 };
        case Format::R32Uint:
            return { VK_FORMAT_R32_UINT, 4 };
        case Format::RG32Uint:
            return { VK_FORMAT_R32G32_UINT, 8 };
        case Format::D32Float:
            return { VK_FORMAT_D32_SFLOAT, 4 };
        }
        return { VK_FORMAT_UNDEFINED, 0 };
    }

    void check_result(VkResult result, const char *call)
    {
        if (result == VK_ERROR_DEVICE_LOST)
        {
            throw DeviceLostError(std::string(call) + ": the GPU device was lost");
        }
        if (result != VK_SUCCESS)
        {
            throw std::runtime_error(std::string(call) + " failed (" + result_name(result) + ")");
        }
    }

    platform::Expected<std::unique_ptr<Device>, DeviceError>
    VulkanDevice::create(size_t index, const Candidate &listed, const DeviceRequest &request)
    {
        auto instance = Instance::create(request.validation, request.on_message);
        if (!instance)
        {
            return platform::Unexpected{ DeviceError{ .message = std::move(instance.error()), .devices = {} } };
        }
        const std::vector<Physical> devices = enumerate_devices((*instance)->handle(), (*instance)->api_version());
        if (index >= devices.size() || devices[index].candidate.name != listed.name)
        {
            return platform::Unexpected{ DeviceError{
                .message = listed.name + ": the Vulkan devices changed while one was chosen", .devices = {} } };
        }

        std::unique_ptr<VulkanDevice> device(new VulkanDevice());
        device->m_instance = std::move(*instance);
        std::string failure;
        try
        {
            failure = device->setup(devices[index], request.vulkan_fallbacks);
        }
        catch (const std::runtime_error &error)
        {
            failure = error.what();
        }
        if (!failure.empty())
        {
            return platform::Unexpected{ DeviceError{ .message = listed.name + ": " + failure, .devices = {} } };
        }
        device->m_compile_delay = request.compile_delay;
        if (request.memory_budget != 0)
        {
            device->m_info.memory_budget = std::min(device->m_info.memory_budget, request.memory_budget);
        }
        return std::unique_ptr<Device>(std::move(device));
    }

    // A forced fallback leaves the features it stands in for disabled, so validation flags a use of
    // one.
    std::string VulkanDevice::setup(const Physical &physical, const VulkanFallbacks &forced)
    {
        m_physical = physical.handle;
        if (forced.render_passes && !physical.separate_depth_layouts)
        {
            return "RASTERMINAL_GPU_VULKAN_FALLBACKS needs separateDepthStencilLayouts for render passes";
        }
        m_render_passes = forced.render_passes || !physical.dynamic_rendering;
        const bool primitive_ids = !forced.pulled_triangles && physical.geometry_shader && physical.full_draw_index;
        // The spec sets maxDrawIndirectCount to at least 65535 with multiDrawIndirect; a driver
        // reporting less than 2 draws one record per call.
        const bool multi_draw =
            !forced.single_draws && physical.multi_draw_indirect && physical.limits.maxDrawIndirectCount > 1;
        m_draws_per_call = multi_draw ? physical.limits.maxDrawIndirectCount : 1;
        m_queue_family = physical.queue_family;
        m_limits = physical.limits;
        m_timestamp_period = physical.limits.timestampPeriod;
        m_timestamp_mask =
            physical.timestamp_bits >= 64 ? ~uint64_t{ 0 } : (uint64_t{ 1 } << physical.timestamp_bits) - 1;

        VkPhysicalDeviceVulkan13Features v13{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .synchronization2 = VK_TRUE,
            .dynamicRendering = m_render_passes ? VK_FALSE : VK_TRUE,
        };
        VkPhysicalDeviceDynamicRenderingFeaturesKHR dynamic{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR,
            .dynamicRendering = VK_TRUE,
        };
        VkPhysicalDeviceSynchronization2FeaturesKHR sync2{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR,
            .pNext = m_render_passes ? nullptr : &dynamic,
            .synchronization2 = VK_TRUE,
        };
        VkPhysicalDeviceVulkan12Features v12{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .pNext = physical.core13 ? static_cast<void *>(&v13) : static_cast<void *>(&sync2),
            .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
            .descriptorBindingPartiallyBound = VK_TRUE,
            .runtimeDescriptorArray = VK_TRUE,
            // Render-pass attachments take the depth-only layouts the barriers use.
            .separateDepthStencilLayouts = m_render_passes ? VK_TRUE : VK_FALSE,
        };
        // slangc reads SV_VertexID and SV_InstanceID through the draw parameters.
        VkPhysicalDeviceVulkan11Features v11{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .pNext = &v12,
            .shaderDrawParameters = VK_TRUE,
        };
        VkPhysicalDeviceFeatures2 features{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11 };
        features.features.geometryShader = primitive_ids ? VK_TRUE : VK_FALSE;
        features.features.multiDrawIndirect = multi_draw ? VK_TRUE : VK_FALSE;
        features.features.drawIndirectFirstInstance = VK_TRUE;
        features.features.fragmentStoresAndAtomics = VK_TRUE;
        features.features.samplerAnisotropy = VK_TRUE;
        features.features.fullDrawIndexUint32 = primitive_ids ? VK_TRUE : VK_FALSE;
        features.features.shaderStorageImageExtendedFormats = VK_TRUE;

        std::vector<const char *> extensions;
        if (!physical.core13)
        {
            extensions.push_back(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
            if (!m_render_passes)
            {
                extensions.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
            }
        }
        if (physical.memory_budget)
        {
            extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        }
        // The specification requires enabling it whenever a device advertises it.
        if (physical.portability_subset)
        {
            extensions.push_back("VK_KHR_portability_subset");
        }

        const float priority = 1.0f;
        const VkDeviceQueueCreateInfo queue{
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = m_queue_family,
            .queueCount = 1,
            .pQueuePriorities = &priority,
        };
        const VkDeviceCreateInfo create_info{
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = &features,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queue,
            .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
            .ppEnabledExtensionNames = extensions.data(),
        };
        // NVIDIA 580 on Linux sometimes fails creation with a lost device (kernel Xid 32), most
        // often when one process creates devices back to back, and a retry succeeds. The same
        // driver bug can also lose a device soon after creation succeeds, or hang inside this call.
        VkResult created = VK_ERROR_DEVICE_LOST;
        for (int attempt = 0; attempt < 3 && created == VK_ERROR_DEVICE_LOST; attempt++)
        {
            created = vkCreateDevice(m_physical, &create_info, nullptr, &m_device);
        }
        if (created != VK_SUCCESS)
        {
            m_device = VK_NULL_HANDLE;
            return "vkCreateDevice failed (" + result_name(created) + ")";
        }
        volkLoadDeviceTable(&m_vk, m_device);
        m_pipeline_barrier = physical.core13 ? m_vk.vkCmdPipelineBarrier2 : m_vk.vkCmdPipelineBarrier2KHR;
        if (!m_render_passes)
        {
            m_begin_rendering = physical.core13 ? m_vk.vkCmdBeginRendering : m_vk.vkCmdBeginRenderingKHR;
            m_end_rendering = physical.core13 ? m_vk.vkCmdEndRendering : m_vk.vkCmdEndRenderingKHR;
        }
        m_write_timestamp = physical.core13 ? m_vk.vkCmdWriteTimestamp2 : m_vk.vkCmdWriteTimestamp2KHR;
        m_vk.vkGetDeviceQueue(m_device, m_queue_family, 0, &m_queue);

        VmaVulkanFunctions functions{};
        functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
        functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
        const VmaAllocatorCreateInfo allocator{
            .flags = when(physical.memory_budget, VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT),
            .physicalDevice = m_physical,
            .device = m_device,
            .pVulkanFunctions = &functions,
            .instance = m_instance->handle(),
            .vulkanApiVersion = physical.api_version,
        };
        check_result(vmaCreateAllocator(&allocator, &m_allocator), "vmaCreateAllocator");

        const VkCommandPoolCreateInfo pool{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = m_queue_family,
        };
        check_result(m_vk.vkCreateCommandPool(m_device, &pool, nullptr, &m_pool), "vkCreateCommandPool");
        const VkCommandBufferAllocateInfo command{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = m_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        check_result(m_vk.vkAllocateCommandBuffers(m_device, &command, &m_cmd), "vkAllocateCommandBuffers");
        const VkFenceCreateInfo fence{ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        check_result(m_vk.vkCreateFence(m_device, &fence, nullptr, &m_fence), "vkCreateFence");

        m_info.name = physical.candidate.name;
        m_info.api = api_name(Api::Vulkan);
        m_info.type = physical.candidate.type;
        m_info.driver = physical.driver;
        m_info.timestamps = physical.timestamp_bits != 0;
        m_info.memory_budget = memory_budget(m_allocator, m_physical, m_info.type);
        m_info.max_texture_size = m_limits.maxImageDimension2D;
        m_max_allocation = physical.max_allocation;
        m_info.max_buffer_bytes = std::min<uint64_t>(m_limits.maxStorageBufferRange, m_max_allocation);
        VkFormatProperties rgba16{};
        vkGetPhysicalDeviceFormatProperties(m_physical, VK_FORMAT_R16G16B16A16_UNORM, &rgba16);
        constexpr VkFormatFeatureFlags filtered =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        m_info.filters_rgba16_unorm = (rgba16.optimalTilingFeatures & filtered) == filtered;
        m_info.pulled_triangles = !primitive_ids;
        setup_descriptors();

        m_buffers.emplace_back();
        m_textures.emplace_back();
        m_samplers.push_back(VK_NULL_HANDLE);
        m_pipelines.emplace_back();
        ensure_staging(MIN_STAGING_BYTES);
        return {};
    }

    void VulkanDevice::setup_descriptors()
    {
        const uint32_t reserved = STORAGE_BUFFER_BINDINGS + STORAGE_IMAGE_BINDINGS;
        const uint32_t resources =
            m_limits.maxPerStageResources > reserved ? m_limits.maxPerStageResources - reserved : 0;
        m_info.texture_slots = std::min({ m_limits.maxPerStageDescriptorSampledImages,
                                          m_limits.maxDescriptorSetSampledImages, resources, MAX_TEXTURE_SLOTS });
        m_info.sampler_slots =
            std::min({ m_limits.maxPerStageDescriptorSamplers, m_limits.maxDescriptorSetSamplers, MAX_SAMPLER_SLOTS });

        std::vector<VkDescriptorSetLayoutBinding> storage;
        storage.reserve(STORAGE_BUFFER_BINDINGS + STORAGE_IMAGE_BINDINGS);
        const auto declare = [&storage](uint32_t first, uint32_t count, VkDescriptorType type)
        {
            for (uint32_t b = first; b < first + count; b++)
            {
                storage.push_back(
                    { .binding = b, .descriptorType = type, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL }
                );
            }
        };
        declare(0, STORAGE_BUFFER_BINDINGS, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        declare(FIRST_STORAGE_IMAGE_BINDING, STORAGE_IMAGE_BINDINGS, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        // Passes use some bindings only; the rest may stay unwritten.
        const std::vector<VkDescriptorBindingFlags> storage_flags(
            storage.size(), VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT
        );
        const VkDescriptorSetLayoutBindingFlagsCreateInfo storage_binding_flags{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            .bindingCount = static_cast<uint32_t>(storage_flags.size()),
            .pBindingFlags = storage_flags.data(),
        };
        const VkDescriptorSetLayoutCreateInfo storage_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = &storage_binding_flags,
            .bindingCount = static_cast<uint32_t>(storage.size()),
            .pBindings = storage.data(),
        };
        check_result(
            m_vk.vkCreateDescriptorSetLayout(m_device, &storage_info, nullptr, &m_storage_layout),
            "vkCreateDescriptorSetLayout"
        );

        const std::array<VkDescriptorSetLayoutBinding, 2> bindless = { {
            { .binding = 0,
              .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
              .descriptorCount = m_info.texture_slots,
              .stageFlags = VK_SHADER_STAGE_ALL },
            { .binding = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
              .descriptorCount = m_info.sampler_slots,
              .stageFlags = VK_SHADER_STAGE_ALL },
        } };
        // Slots are written only between frames, with no command buffer in flight, so the table
        // needs no update-after-bind; unwritten slots are never read.
        const std::array<VkDescriptorBindingFlags, 2> bindless_flags = { VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
                                                                         VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT };
        const VkDescriptorSetLayoutBindingFlagsCreateInfo bindless_binding_flags{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            .bindingCount = static_cast<uint32_t>(bindless_flags.size()),
            .pBindingFlags = bindless_flags.data(),
        };
        const VkDescriptorSetLayoutCreateInfo bindless_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = &bindless_binding_flags,
            .bindingCount = static_cast<uint32_t>(bindless.size()),
            .pBindings = bindless.data(),
        };
        check_result(
            m_vk.vkCreateDescriptorSetLayout(m_device, &bindless_info, nullptr, &m_bindless_layout),
            "vkCreateDescriptorSetLayout"
        );

        const std::array<VkDescriptorPoolSize, 4> sizes = { {
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, STORAGE_BUFFER_BINDINGS },
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, STORAGE_IMAGE_BINDINGS },
            { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, m_info.texture_slots },
            { VK_DESCRIPTOR_TYPE_SAMPLER, m_info.sampler_slots },
        } };
        const VkDescriptorPoolCreateInfo pool{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 2,
            .poolSizeCount = static_cast<uint32_t>(sizes.size()),
            .pPoolSizes = sizes.data(),
        };
        check_result(
            m_vk.vkCreateDescriptorPool(m_device, &pool, nullptr, &m_descriptor_pool), "vkCreateDescriptorPool"
        );
        const std::array<VkDescriptorSetLayout, 2> layouts = { m_storage_layout, m_bindless_layout };
        std::array<VkDescriptorSet, 2> sets{};
        const VkDescriptorSetAllocateInfo allocate{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = m_descriptor_pool,
            .descriptorSetCount = static_cast<uint32_t>(layouts.size()),
            .pSetLayouts = layouts.data(),
        };
        check_result(m_vk.vkAllocateDescriptorSets(m_device, &allocate, sets.data()), "vkAllocateDescriptorSets");
        m_storage_set = sets[0];
        m_bindless_set = sets[1];

        const VkPushConstantRange push{
            .stageFlags = VK_SHADER_STAGE_ALL,
            .offset = 0,
            .size = MAX_PUSH_CONSTANT_BYTES,
        };
        const VkPipelineLayoutCreateInfo layout{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = static_cast<uint32_t>(layouts.size()),
            .pSetLayouts = layouts.data(),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &push,
        };
        check_result(m_vk.vkCreatePipelineLayout(m_device, &layout, nullptr, &m_layout), "vkCreatePipelineLayout");
    }

    VulkanDevice::~VulkanDevice()
    {
        if (m_device == VK_NULL_HANDLE)
        {
            return;
        }
        m_vk.vkDeviceWaitIdle(m_device);
        for (Buffer &b : m_buffers)
        {
            release(b);
        }
        for (Texture &t : m_textures)
        {
            release(t);
        }
        for (VkSampler sampler : m_samplers)
        {
            if (sampler != VK_NULL_HANDLE)
            {
                m_vk.vkDestroySampler(m_device, sampler, nullptr);
            }
        }
        for (Pipeline &pipeline : m_pipelines)
        {
            if (pipeline.job)
            {
                try
                {
                    pipeline.pipeline = pipeline.job->result().get();
                }
                catch (const std::exception &)
                {
                    continue; // refused, and never bound
                }
            }
            if (pipeline.pipeline != VK_NULL_HANDLE)
            {
                m_vk.vkDestroyPipeline(m_device, pipeline.pipeline, nullptr);
            }
        }
        for (const Framebuffer &f : m_framebuffers)
        {
            m_vk.vkDestroyFramebuffer(m_device, f.framebuffer, nullptr);
        }
        for (const auto &[key, pass] : m_render_pass_cache)
        {
            m_vk.vkDestroyRenderPass(m_device, pass, nullptr);
        }
        if (m_staging != VK_NULL_HANDLE)
        {
            vmaDestroyBuffer(m_allocator, m_staging, m_staging_allocation);
        }
        if (m_queries != VK_NULL_HANDLE)
        {
            m_vk.vkDestroyQueryPool(m_device, m_queries, nullptr);
        }
        if (m_layout != VK_NULL_HANDLE)
        {
            m_vk.vkDestroyPipelineLayout(m_device, m_layout, nullptr);
        }
        if (m_descriptor_pool != VK_NULL_HANDLE)
        {
            m_vk.vkDestroyDescriptorPool(m_device, m_descriptor_pool, nullptr);
        }
        if (m_bindless_layout != VK_NULL_HANDLE)
        {
            m_vk.vkDestroyDescriptorSetLayout(m_device, m_bindless_layout, nullptr);
        }
        if (m_storage_layout != VK_NULL_HANDLE)
        {
            m_vk.vkDestroyDescriptorSetLayout(m_device, m_storage_layout, nullptr);
        }
        if (m_fence != VK_NULL_HANDLE)
        {
            m_vk.vkDestroyFence(m_device, m_fence, nullptr);
        }
        if (m_pool != VK_NULL_HANDLE)
        {
            m_vk.vkDestroyCommandPool(m_device, m_pool, nullptr);
        }
        if (m_allocator != VK_NULL_HANDLE)
        {
            vmaDestroyAllocator(m_allocator);
        }
        m_vk.vkDestroyDevice(m_device, nullptr);
    }

    void VulkanDevice::name_object(VkObjectType type, uint64_t handle, const char *name)
    {
        if (vkSetDebugUtilsObjectNameEXT == nullptr || name == nullptr || *name == '\0')
        {
            return;
        }
        const VkDebugUtilsObjectNameInfoEXT name_info{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
            .objectType = type,
            .objectHandle = handle,
            .pObjectName = name,
        };
        vkSetDebugUtilsObjectNameEXT(m_device, &name_info);
    }

    VulkanDevice::Buffer &VulkanDevice::buffer(BufferHandle handle)
    {
        if (handle.index == 0 || handle.index >= m_buffers.size() || m_buffers[handle.index].buffer == VK_NULL_HANDLE)
        {
            throw std::invalid_argument("not a live buffer");
        }
        return m_buffers[handle.index];
    }

    const VulkanDevice::Buffer &VulkanDevice::buffer(BufferHandle handle) const
    {
        if (handle.index == 0 || handle.index >= m_buffers.size() || m_buffers[handle.index].buffer == VK_NULL_HANDLE)
        {
            throw std::invalid_argument("not a live buffer");
        }
        return m_buffers[handle.index];
    }

    VulkanDevice::Texture &VulkanDevice::texture(TextureHandle handle)
    {
        if (handle.index == 0 || handle.index >= m_textures.size() || m_textures[handle.index].image == VK_NULL_HANDLE)
        {
            throw std::invalid_argument("not a live texture");
        }
        return m_textures[handle.index];
    }

    BufferHandle VulkanDevice::create_buffer(const BufferDesc &desc)
    {
        Buffer made;
        made.size = std::max<uint64_t>(desc.size, 4);
        made.readback = desc.usage.readback;
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        usage |= when(desc.usage.storage, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        usage |= when(desc.usage.index, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        usage |= when(desc.usage.indirect, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        usage |= when(desc.usage.transfer_src, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        const VkBufferCreateInfo create_info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = made.size,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        VmaAllocationCreateInfo allocation{ .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE };
        if (made.readback)
        {
            // Host-cached, so the presenter's reads of the frame are not uncached reads.
            allocation.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
            allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        }
        VmaAllocationInfo allocated{};
        check_result(
            vmaCreateBuffer(m_allocator, &create_info, &allocation, &made.buffer, &made.allocation, &allocated),
            "vmaCreateBuffer"
        );
        made.mapped = static_cast<const std::byte *>(allocated.pMappedData);
        name_object(VK_OBJECT_TYPE_BUFFER, std::bit_cast<uint64_t>(made.buffer), desc.name);

        uint32_t index = 0;
        if (!m_free_buffers.empty())
        {
            index = m_free_buffers.back();
            m_free_buffers.pop_back();
            m_buffers[index] = made;
        }
        else
        {
            index = static_cast<uint32_t>(m_buffers.size());
            m_buffers.push_back(made);
        }
        return BufferHandle{ index };
    }

    TextureHandle VulkanDevice::create_texture(const TextureDesc &desc)
    {
        Texture made;
        made.desc = desc;
        made.desc.levels = std::max(desc.levels, 1U);
        made.format = format_info(desc.format).format;
        made.aspect = desc.format == Format::D32Float ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        made.layers = desc.kind == TextureKind::Cube    ? 6
                      : desc.kind == TextureKind::Array ? std::max(desc.layers, 1U)
                                                        : 1;

        VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        usage |= when(desc.usage.sampled, VK_IMAGE_USAGE_SAMPLED_BIT);
        usage |= when(desc.usage.storage, VK_IMAGE_USAGE_STORAGE_BIT);
        usage |= when(desc.usage.color_target, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        usage |= when(desc.usage.depth_target, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
        usage |= when(desc.usage.transfer_src, VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        const bool both = desc.both_views && (desc.format == Format::RGBA8Unorm || desc.format == Format::RGBA8Srgb);
        const std::array<VkFormat, 2> view_formats = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB };
        // Listing both formats lets drivers keep the image compressed.
        const VkImageFormatListCreateInfo format_list{
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            .viewFormatCount = static_cast<uint32_t>(view_formats.size()),
            .pViewFormats = view_formats.data(),
        };
        VkImageCreateFlags flags = when(desc.kind == TextureKind::Cube, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
        flags |= when(both, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        const VkImageCreateInfo create_info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = both ? &format_list : nullptr,
            .flags = flags,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = made.format,
            .extent = { std::max(desc.width, 1U), std::max(desc.height, 1U), 1 },
            .mipLevels = made.desc.levels,
            .arrayLayers = made.layers,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        const VmaAllocationCreateInfo allocation{ .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE };
        check_result(
            vmaCreateImage(m_allocator, &create_info, &allocation, &made.image, &made.allocation, nullptr),
            "vmaCreateImage"
        );
        name_object(VK_OBJECT_TYPE_IMAGE, std::bit_cast<uint64_t>(made.image), desc.name);

        const auto make_view = [&](VkFormat format, bool sampled_only)
        {
            const VkImageViewUsageCreateInfo sampled_usage{
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            const VkImageViewCreateInfo view{
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .pNext = sampled_only ? &sampled_usage : nullptr,
                .image = made.image,
                .viewType = view_type(desc.kind),
                .format = format,
                .subresourceRange = { made.aspect, 0, made.desc.levels, 0, made.layers },
            };
            VkImageView handle = VK_NULL_HANDLE;
            check_result(m_vk.vkCreateImageView(m_device, &view, nullptr, &handle), "vkCreateImageView");
            return handle;
        };
        uint32_t index = 0;
        try
        {
            // An sRGB view cannot carry the storage or target usage the image may have.
            made.view = make_view(made.format, made.format == VK_FORMAT_R8G8B8A8_SRGB);
            if (both)
            {
                made.srgb_view = make_view(VK_FORMAT_R8G8B8A8_SRGB, true);
                made.linear_view = make_view(VK_FORMAT_R8G8B8A8_UNORM, true);
            }
            made.single_views.assign(static_cast<size_t>(made.desc.levels) * made.layers, VK_NULL_HANDLE);
            made.levels.assign(made.desc.levels, ResourceState{});

            if (!m_free_textures.empty())
            {
                index = m_free_textures.back();
                m_free_textures.pop_back();
                m_textures[index] = std::move(made);
            }
            else
            {
                index = static_cast<uint32_t>(m_textures.size());
                m_textures.push_back(std::move(made));
            }
        }
        catch (...)
        {
            for (VkImageView view : { made.view, made.srgb_view, made.linear_view })
            {
                if (view != VK_NULL_HANDLE)
                {
                    m_vk.vkDestroyImageView(m_device, view, nullptr);
                }
            }
            vmaDestroyImage(m_allocator, made.image, made.allocation);
            throw;
        }
        return TextureHandle{ index };
    }

    VkImageView VulkanDevice::single_view(Texture &tex, uint32_t level, uint32_t layer)
    {
        if (level >= tex.desc.levels || layer >= tex.layers)
        {
            throw std::out_of_range("texture level or layer");
        }
        VkImageView &slot = tex.single_views.at((static_cast<size_t>(level) * tex.layers) + layer);
        if (slot == VK_NULL_HANDLE)
        {
            const VkImageViewCreateInfo view{
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = tex.image,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = tex.format,
                .subresourceRange = { tex.aspect, level, 1, layer, 1 },
            };
            check_result(m_vk.vkCreateImageView(m_device, &view, nullptr, &slot), "vkCreateImageView");
        }
        return slot;
    }

    SamplerHandle VulkanDevice::create_sampler(const SamplerDesc &desc)
    {
        const auto filter = [](Filter f) { return f == Filter::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR; };
        const auto wrap = [](Wrap w)
        {
            switch (w)
            {
            case Wrap::MirroredRepeat:
                return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
            case Wrap::ClampToEdge:
                return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            case Wrap::ClampToBorder:
                return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            case Wrap::Repeat:
                break;
            }
            return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        };
        const float anisotropy = std::clamp(desc.anisotropy, 1.0f, m_limits.maxSamplerAnisotropy);
        const VkSamplerCreateInfo create_info{
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = filter(desc.mag),
            .minFilter = filter(desc.min),
            .mipmapMode = desc.mip == Filter::Nearest ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR,
            .addressModeU = wrap(desc.wrap_u),
            .addressModeV = wrap(desc.wrap_v),
            .addressModeW = wrap(desc.wrap_v),
            .anisotropyEnable = anisotropy > 1.0f ? VK_TRUE : VK_FALSE,
            .maxAnisotropy = anisotropy,
            .maxLod = VK_LOD_CLAMP_NONE,
            .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        };
        VkSampler sampler = VK_NULL_HANDLE;
        check_result(m_vk.vkCreateSampler(m_device, &create_info, nullptr, &sampler), "vkCreateSampler");
        m_samplers.push_back(sampler);
        return SamplerHandle{ static_cast<uint32_t>(m_samplers.size() - 1) };
    }

    void VulkanDevice::destroy(BufferHandle handle)
    {
        if (handle.index == 0 || handle.index >= m_buffers.size() || m_buffers[handle.index].buffer == VK_NULL_HANDLE)
        {
            return;
        }
        // The copies wait for the next execute, by when another buffer may have the index.
        std::erase_if(m_uploads, [handle](const Upload &u) { return u.buffer.index == handle.index; });
        release(m_buffers[handle.index]);
        m_free_buffers.push_back(handle.index);
    }

    void VulkanDevice::destroy(TextureHandle handle)
    {
        if (handle.index == 0 || handle.index >= m_textures.size() || m_textures[handle.index].image == VK_NULL_HANDLE)
        {
            return;
        }
        std::erase_if(m_uploads, [handle](const Upload &u) { return u.texture.index == handle.index; });
        release(m_textures[handle.index]);
        m_free_textures.push_back(handle.index);
    }

    void VulkanDevice::release(Buffer &b) noexcept
    {
        if (b.buffer == VK_NULL_HANDLE)
        {
            return;
        }
        vmaDestroyBuffer(m_allocator, b.buffer, b.allocation);
        b = Buffer{};
    }

    void VulkanDevice::release(Texture &t) noexcept
    {
        if (t.image == VK_NULL_HANDLE)
        {
            return;
        }
        const auto uses_texture = [&t](const Framebuffer &f)
        {
            return std::ranges::any_of(
                f.views, [&t](VkImageView v) { return std::ranges::find(t.single_views, v) != t.single_views.end(); }
            );
        };
        std::erase_if(
            m_framebuffers,
            [&](const Framebuffer &f)
            {
                if (!uses_texture(f))
                {
                    return false;
                }
                m_vk.vkDestroyFramebuffer(m_device, f.framebuffer, nullptr);
                return true;
            }
        );
        for (VkImageView view : t.single_views)
        {
            if (view != VK_NULL_HANDLE)
            {
                m_vk.vkDestroyImageView(m_device, view, nullptr);
            }
        }
        for (VkImageView view : { t.view, t.srgb_view, t.linear_view })
        {
            if (view != VK_NULL_HANDLE)
            {
                m_vk.vkDestroyImageView(m_device, view, nullptr);
            }
        }
        vmaDestroyImage(m_allocator, t.image, t.allocation);
        t = Texture{};
    }

    void VulkanDevice::ensure_staging(uint64_t size)
    {
        if (size <= m_staging_size)
        {
            return;
        }
        if (size > m_max_allocation)
        {
            throw std::runtime_error(
                "an upload of " + std::to_string(size) + " bytes is larger than the GPU's largest allocation of " +
                std::to_string(m_max_allocation) + " bytes"
            );
        }
        if (m_staging != VK_NULL_HANDLE)
        {
            vmaDestroyBuffer(m_allocator, m_staging, m_staging_allocation);
            m_staging = VK_NULL_HANDLE;
            m_staging_size = 0;
        }
        const uint64_t capacity = std::min(std::bit_ceil(std::max(size, MIN_STAGING_BYTES)), m_max_allocation);
        const VkBufferCreateInfo create_info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = capacity,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        const VmaAllocationCreateInfo allocation{
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        };
        VmaAllocationInfo allocated{};
        check_result(
            vmaCreateBuffer(m_allocator, &create_info, &allocation, &m_staging, &m_staging_allocation, &allocated),
            "vmaCreateBuffer"
        );
        m_staging_data = static_cast<std::byte *>(allocated.pMappedData);
        m_staging_size = capacity;
    }

    // Copies bytes into the staging ring and returns their offset. A full ring is flushed first:
    // the uploads waiting in it are submitted and finished.
    uint64_t VulkanDevice::stage(std::span<const std::byte> bytes)
    {
        uint64_t offset = align_up(m_staging_used, STAGING_ALIGNMENT);
        if (offset + bytes.size() > m_staging_size)
        {
            if (!m_uploads.empty() && !execute({}))
            {
                throw DeviceLostError("the GPU device was lost during an upload");
            }
            ensure_staging(bytes.size());
            offset = 0;
        }
        std::memcpy(m_staging_data + offset, bytes.data(), bytes.size());
        m_staging_used = offset + bytes.size();
        return offset;
    }

    void VulkanDevice::write_buffer(BufferHandle handle, uint64_t offset, std::span<const std::byte> bytes)
    {
        const Buffer &target = buffer(handle);
        if (bytes.empty())
        {
            return;
        }
        if (target.readback || offset > target.size || bytes.size() > target.size - offset)
        {
            throw std::out_of_range("write_buffer outside the buffer");
        }
        const uint64_t staged = stage(bytes);
        m_uploads.push_back({ .offset = staged, .size = bytes.size(), .buffer = handle, .buffer_offset = offset });
    }

    void
    VulkanDevice::write_texture(TextureHandle handle, uint32_t level, uint32_t layer, std::span<const std::byte> texels)
    {
        const Texture &target = texture(handle);
        if (level >= target.desc.levels || layer >= target.layers)
        {
            throw std::out_of_range("write_texture outside the texture");
        }
        const uint32_t height = level_size(target.desc.height, level);
        const uint64_t row = uint64_t{ level_size(target.desc.width, level) } * format_info(target.desc.format).bytes;
        if (texels.size() != row * height)
        {
            throw std::invalid_argument("write_texture needs one whole level of one layer");
        }
        // In bands, so that the staging buffer, which never shrinks, does not grow to a large level.
        const auto band = static_cast<uint32_t>(std::clamp<uint64_t>(MIN_STAGING_BYTES / row, 1, height));
        for (uint32_t y = 0; y < height; y += band)
        {
            const uint32_t rows = std::min(band, height - y);
            const std::span<const std::byte> bytes = texels.subspan(y * row, rows * row);
            const uint64_t staged = stage(bytes);
            m_uploads.push_back({ .offset = staged,
                                  .size = bytes.size(),
                                  .texture = handle,
                                  .level = level,
                                  .layer = layer,
                                  .first_row = y,
                                  .rows = rows });
        }
    }

    void VulkanDevice::bind_storage_buffer(uint32_t binding, BufferHandle handle)
    {
        if (binding >= STORAGE_BUFFER_BINDINGS)
        {
            throw std::out_of_range("storage buffer binding");
        }
        const Buffer &b = buffer(handle);
        const VkDescriptorBufferInfo descriptor{ .buffer = b.buffer, .offset = 0, .range = VK_WHOLE_SIZE };
        const VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = m_storage_set,
            .dstBinding = binding,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &descriptor,
        };
        m_vk.vkUpdateDescriptorSets(m_device, 1, &write, 0, nullptr);
    }

    void VulkanDevice::bind_storage_image(uint32_t binding, TextureHandle handle, uint32_t level)
    {
        if (binding < FIRST_STORAGE_IMAGE_BINDING || binding >= FIRST_STORAGE_IMAGE_BINDING + STORAGE_IMAGE_BINDINGS)
        {
            throw std::out_of_range("storage image binding");
        }
        Texture &t = texture(handle);
        const VkDescriptorImageInfo descriptor{
            .imageView = single_view(t, level, 0),
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        };
        const VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = m_storage_set,
            .dstBinding = binding,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &descriptor,
        };
        m_vk.vkUpdateDescriptorSets(m_device, 1, &write, 0, nullptr);
    }

    void VulkanDevice::set_texture_slot(uint32_t slot, TextureHandle handle, View view)
    {
        if (slot >= m_info.texture_slots)
        {
            throw std::out_of_range("texture slot");
        }
        const Texture &t = texture(handle);
        VkImageView chosen = t.view;
        if (view == View::Srgb && t.srgb_view != VK_NULL_HANDLE)
        {
            chosen = t.srgb_view;
        }
        else if (view == View::Linear && t.linear_view != VK_NULL_HANDLE)
        {
            chosen = t.linear_view;
        }
        const VkDescriptorImageInfo descriptor{
            .imageView = chosen,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        const VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = m_bindless_set,
            .dstBinding = 0,
            .dstArrayElement = slot,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &descriptor,
        };
        m_vk.vkUpdateDescriptorSets(m_device, 1, &write, 0, nullptr);
    }

    void VulkanDevice::set_sampler_slot(uint32_t slot, SamplerHandle handle)
    {
        if (slot >= m_info.sampler_slots || handle.index == 0 || handle.index >= m_samplers.size())
        {
            throw std::out_of_range("sampler slot");
        }
        const VkDescriptorImageInfo descriptor{ .sampler = m_samplers[handle.index] };
        const VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = m_bindless_set,
            .dstBinding = 1,
            .dstArrayElement = slot,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
            .pImageInfo = &descriptor,
        };
        m_vk.vkUpdateDescriptorSets(m_device, 1, &write, 0, nullptr);
    }

    std::span<const std::byte> VulkanDevice::mapped(BufferHandle readback) const
    {
        const Buffer &b = buffer(readback);
        if (!b.readback || b.mapped == nullptr)
        {
            throw std::invalid_argument("not a readback buffer");
        }
        return { b.mapped, static_cast<size_t>(b.size) };
    }

    platform::Expected<std::vector<Candidate>, std::string> list_vulkan_candidates(bool validation)
    {
        auto instance = Instance::create(validation, nullptr);
        if (!instance)
        {
            return platform::Unexpected{ std::move(instance.error()) };
        }
        std::vector<Candidate> candidates;
        for (const Physical &physical : enumerate_devices((*instance)->handle(), (*instance)->api_version()))
        {
            candidates.push_back(physical.candidate);
            candidates.back().api = Api::Vulkan;
        }
        return candidates;
    }

    platform::Expected<std::unique_ptr<Device>, DeviceError>
    create_vulkan_device(size_t index, const Candidate &listed, const DeviceRequest &request)
    {
        return VulkanDevice::create(index, listed, request);
    }
} // namespace render::gpu::vulkan
