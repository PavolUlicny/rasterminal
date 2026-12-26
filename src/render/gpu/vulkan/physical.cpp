#include "src/render/gpu/vulkan/physical.h"

#include "src/render/gpu/layer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace render::gpu::vulkan
{
    namespace
    {
        DeviceType device_type(VkPhysicalDeviceType type)
        {
            switch (type)
            {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                return DeviceType::Discrete;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                return DeviceType::Integrated;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
                return DeviceType::Virtual;
            case VK_PHYSICAL_DEVICE_TYPE_CPU:
                return DeviceType::Cpu;
            default:
                return DeviceType::Other;
            }
        }

        std::vector<VkExtensionProperties> device_extensions(VkPhysicalDevice device)
        {
            uint32_t count = 0;
            if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr) != VK_SUCCESS)
            {
                return {};
            }
            std::vector<VkExtensionProperties> list(count);
            if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, list.data()) != VK_SUCCESS)
            {
                return {};
            }
            list.resize(count);
            return list;
        }

        bool has(const std::vector<VkExtensionProperties> &list, const char *name)
        {
            return std::ranges::any_of(
                list, [name](const VkExtensionProperties &e) { return std::strcmp(e.extensionName, name) == 0; }
            );
        }

        // The first baseline requirement the device lacks, or an empty string, and whether it has
        // dynamic rendering. Order follows how useful the name is to a user: version, queue,
        // extensions, features, then limits and formats.
        std::string check_baseline(Physical &p, const std::vector<VkExtensionProperties> &extensions)
        {
            if (p.api_version < VK_API_VERSION_1_2)
            {
                return "Vulkan 1.2";
            }
            if (p.queue_family == UINT32_MAX)
            {
                return "a queue for graphics and compute";
            }
            if (!p.core13 && !has(extensions, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME))
            {
                return VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME;
            }
            const bool dynamic_extension = p.core13 || has(extensions, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);

            VkPhysicalDeviceVulkan13Features v13{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
            VkPhysicalDeviceDynamicRenderingFeaturesKHR dynamic{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR
            };
            VkPhysicalDeviceSynchronization2FeaturesKHR sync2{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR
            };
            VkPhysicalDeviceVulkan12Features v12{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
            VkPhysicalDeviceVulkan11Features v11{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                                  .pNext = &v12 };
            if (p.core13)
            {
                v12.pNext = &v13;
            }
            else
            {
                sync2.pNext = dynamic_extension ? &dynamic : nullptr;
                v12.pNext = &sync2;
            }
            VkPhysicalDeviceFeatures2 features{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11 };
            vkGetPhysicalDeviceFeatures2(p.handle, &features);
            const VkPhysicalDeviceFeatures &core = features.features;

            const std::pair<VkBool32, const char *> required[] = {
                { core.drawIndirectFirstInstance, "drawIndirectFirstInstance" },
                { core.fragmentStoresAndAtomics, "fragmentStoresAndAtomics" },
                { core.samplerAnisotropy, "samplerAnisotropy" },
                { core.shaderStorageImageExtendedFormats, "shaderStorageImageExtendedFormats" },
                { v11.shaderDrawParameters, "shaderDrawParameters" },
                { v12.runtimeDescriptorArray, "runtimeDescriptorArray" },
                { v12.shaderSampledImageArrayNonUniformIndexing, "shaderSampledImageArrayNonUniformIndexing" },
                { v12.descriptorBindingPartiallyBound, "descriptorBindingPartiallyBound" },
                { p.core13 ? v13.synchronization2 : sync2.synchronization2, "synchronization2" },
            };
            for (const auto &[supported, name] : required)
            {
                if (supported != VK_TRUE)
                {
                    return name;
                }
            }
            // Intel's Windows driver crashes in dynamic rendering when a pass without color targets
            // precedes one without a depth target. Seen on 31.0.101.2114.
            p.dynamic_rendering = (p.core13 ? v13.dynamicRendering : dynamic.dynamicRendering) == VK_TRUE &&
                                  p.driver_id != VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS;
            p.separate_depth_layouts = v12.separateDepthStencilLayouts == VK_TRUE;
            p.geometry_shader = core.geometryShader == VK_TRUE;
            p.full_draw_index = core.fullDrawIndexUint32 == VK_TRUE;
            p.multi_draw_indirect = core.multiDrawIndirect == VK_TRUE;
            if (!p.dynamic_rendering && !p.separate_depth_layouts)
            {
                return "dynamicRendering";
            }

            // MoltenVK reports 31 storage buffers for every Mac, the fewest of the drivers tested.
            const VkPhysicalDeviceLimits &limits = p.limits;
            if (std::min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers) <
                STORAGE_BUFFER_BINDINGS)
            {
                return std::to_string(STORAGE_BUFFER_BINDINGS) + " storage buffers per shader stage";
            }
            if (std::min(limits.maxPerStageDescriptorStorageImages, limits.maxDescriptorSetStorageImages) <
                STORAGE_IMAGE_BINDINGS)
            {
                return std::to_string(STORAGE_IMAGE_BINDINGS) + " storage images per shader stage";
            }

            VkFormatProperties depth{};
            vkGetPhysicalDeviceFormatProperties(p.handle, VK_FORMAT_D32_SFLOAT, &depth);
            if ((depth.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0 ||
                (depth.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0)
            {
                return "D32_SFLOAT depth targets";
            }
            return {};
        }
    } // namespace

    std::vector<Physical> enumerate_devices(VkInstance instance, uint32_t instance_api)
    {
        uint32_t count = 0;
        if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS)
        {
            return {};
        }
        std::vector<VkPhysicalDevice> handles(count);
        if (vkEnumeratePhysicalDevices(instance, &count, handles.data()) != VK_SUCCESS)
        {
            return {};
        }
        handles.resize(count);

        std::vector<Physical> devices;
        devices.reserve(handles.size());
        for (VkPhysicalDevice handle : handles)
        {
            Physical p;
            p.handle = handle;

            VkPhysicalDeviceMaintenance3Properties maintenance3{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES
            };
            // NOLINTNEXTLINE(bugprone-invalid-enum-default-initialization): the driver fills every field
            VkPhysicalDeviceDriverProperties driver{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
                                                     .pNext = &maintenance3 };
            VkPhysicalDeviceProperties2 properties{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                                    .pNext = &driver };
            vkGetPhysicalDeviceProperties(handle, &properties.properties);
            const bool has_driver_properties = properties.properties.apiVersion >= VK_API_VERSION_1_2;
            if (has_driver_properties)
            {
                vkGetPhysicalDeviceProperties2(handle, &properties);
            }
            const VkPhysicalDeviceProperties &props = properties.properties;
            p.candidate.name = props.deviceName;
            p.candidate.type = device_type(props.deviceType);
            p.api_version = std::min(props.apiVersion, instance_api);
            p.core13 = p.api_version >= VK_API_VERSION_1_3;
            p.limits = props.limits;
            if (has_driver_properties)
            {
                p.driver = std::string(driver.driverName) + " " + driver.driverInfo;
                p.driver_id = driver.driverID;
                p.max_allocation = maintenance3.maxMemoryAllocationSize;
            }

            uint32_t families = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(handle, &families, nullptr);
            std::vector<VkQueueFamilyProperties> queues(families);
            vkGetPhysicalDeviceQueueFamilyProperties(handle, &families, queues.data());
            for (uint32_t i = 0; i < families; i++)
            {
                constexpr VkQueueFlags wanted = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
                if ((queues[i].queueFlags & wanted) == wanted)
                {
                    p.queue_family = i;
                    const bool timed =
                        props.limits.timestampComputeAndGraphics == VK_TRUE && props.limits.timestampPeriod > 0.0f;
                    p.timestamp_bits = timed ? queues[i].timestampValidBits : 0;
                    break;
                }
            }

            const std::vector<VkExtensionProperties> extensions = device_extensions(handle);
            p.memory_budget = has(extensions, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
            p.portability_subset = has(extensions, "VK_KHR_portability_subset");
            p.candidate.missing = check_baseline(p, extensions);
            devices.push_back(std::move(p));
        }
        return devices;
    }
} // namespace render::gpu::vulkan
