#pragma once

#include "src/platform/expected.h"
#include "src/render/gpu/vulkan/vk.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace render::gpu::vulkan
{
    using MessageSink = std::function<void(std::string_view)>;

    // The process's Vulkan instance for one validation setting, shared by every device, and, when
    // VK_EXT_debug_utils is available, this device's messenger that passes validation warnings and
    // errors to the sink (stderr without one). The messenger also catches a validation layer
    // enabled from the environment, as the gate does. Messengers see every message of the shared
    // instance, so devices alive at the same time hear each other's.
    class Instance
    {
      public:
        ~Instance();
        Instance(const Instance &) = delete;
        Instance &operator=(const Instance &) = delete;
        Instance(Instance &&) = delete;
        Instance &operator=(Instance &&) = delete;

        // `validation` enables the Khronos validation layer with synchronization validation and
        // fails when the layer is not installed.
        [[nodiscard]] static platform::Expected<std::unique_ptr<Instance>, std::string>
        create(bool validation, MessageSink sink);

        [[nodiscard]] VkInstance handle() const noexcept { return m_instance; }
        [[nodiscard]] uint32_t api_version() const noexcept { return m_api_version; }
        // Validation messages received so far.
        [[nodiscard]] uint64_t messages() const noexcept { return m_messages.load(std::memory_order_relaxed); }

      private:
        Instance() = default;
        static VKAPI_ATTR VkBool32 VKAPI_CALL on_message(
            VkDebugUtilsMessageSeverityFlagBitsEXT severity,
            VkDebugUtilsMessageTypeFlagsEXT types,
            const VkDebugUtilsMessengerCallbackDataEXT *data,
            void *user
        );

        VkInstance m_instance = VK_NULL_HANDLE;
        VkDebugUtilsMessengerEXT m_messenger = VK_NULL_HANDLE;
        uint32_t m_api_version = 0;
        // Drivers may report from their own threads.
        std::atomic<uint64_t> m_messages{ 0 };
        MessageSink m_sink;
    };
} // namespace render::gpu::vulkan
