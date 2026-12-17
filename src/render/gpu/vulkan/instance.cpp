#include "src/render/gpu/vulkan/instance.h"

#include "src/platform/expected.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <dlfcn.h>
#endif

namespace render::gpu::vulkan
{
    namespace
    {
        constexpr const char *VALIDATION_LAYER = "VK_LAYER_KHRONOS_validation";

#ifdef __APPLE__
        // volk searches dyld's paths, and /usr/local/lib only while DYLD_FALLBACK_LIBRARY_PATH is
        // unset. Homebrew installs the loader in /opt/homebrew/lib on Apple silicon and in
        // /usr/local/lib on Intel, MacPorts in /opt/local/lib.
        VkResult load_package_loader()
        {
            for (const char *path : { "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib",
                                      "/opt/local/lib/libvulkan.1.dylib" })
            {
                void *module = dlopen(path, RTLD_NOW | RTLD_LOCAL);
                if (module == nullptr)
                {
                    continue;
                }
                void *symbol = dlsym(module, "vkGetInstanceProcAddr");
                PFN_vkGetInstanceProcAddr get_proc = nullptr;
                static_assert(sizeof symbol == sizeof get_proc);
                std::memcpy(&get_proc, &symbol, sizeof get_proc);
                if (get_proc != nullptr)
                {
                    volkInitializeCustom(get_proc);
                    return VK_SUCCESS;
                }
                dlclose(module);
            }
            return VK_ERROR_INITIALIZATION_FAILED;
        }
#endif

        VkResult open_loader()
        {
            VkResult result = volkInitialize();
            // volk reports success for a library that lacks the entry point.
            if (result == VK_SUCCESS && vkGetInstanceProcAddr == nullptr)
            {
                result = VK_ERROR_INITIALIZATION_FAILED;
            }
#ifdef __APPLE__
            if (result != VK_SUCCESS)
            {
                return load_package_loader();
            }
#endif
            return result;
        }

        // The loader library opens once per process, and its handle stays open.
        VkResult load_loader()
        {
            static std::once_flag once;
            static VkResult result = VK_ERROR_INITIALIZATION_FAILED;
            std::call_once(once, [] { result = open_loader(); });
            return result;
        }

        std::vector<VkExtensionProperties> instance_extensions(const char *layer)
        {
            uint32_t count = 0;
            if (vkEnumerateInstanceExtensionProperties(layer, &count, nullptr) != VK_SUCCESS)
            {
                return {};
            }
            std::vector<VkExtensionProperties> list(count);
            if (vkEnumerateInstanceExtensionProperties(layer, &count, list.data()) != VK_SUCCESS)
            {
                return {};
            }
            list.resize(count);
            return list;
        }

        bool has_extension(const std::vector<VkExtensionProperties> &list, const char *name)
        {
            return std::ranges::any_of(
                list, [name](const VkExtensionProperties &e) { return std::strcmp(e.extensionName, name) == 0; }
            );
        }

        bool has_validation_layer()
        {
            uint32_t count = 0;
            if (vkEnumerateInstanceLayerProperties(&count, nullptr) != VK_SUCCESS)
            {
                return false;
            }
            std::vector<VkLayerProperties> layers(count);
            if (vkEnumerateInstanceLayerProperties(&count, layers.data()) != VK_SUCCESS)
            {
                return false;
            }
            layers.resize(count);
            return std::ranges::any_of(
                layers, [](const VkLayerProperties &l) { return std::strcmp(l.layerName, VALIDATION_LAYER) == 0; }
            );
        }
    } // namespace

    Instance::~Instance()
    {
        if (m_messenger != VK_NULL_HANDLE)
        {
            vkDestroyDebugUtilsMessengerEXT(m_instance, m_messenger, nullptr);
        }
    }

    VKAPI_ATTR VkBool32 VKAPI_CALL Instance::on_message(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT /*types*/,
        const VkDebugUtilsMessengerCallbackDataEXT *data,
        void *user
    )
    {
        auto *self = static_cast<Instance *>(user);
        self->m_messages.fetch_add(1, std::memory_order_relaxed);
        std::string text =
            (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0 ? "vulkan error: " : "vulkan warning: ";
        text += data->pMessage != nullptr ? data->pMessage : "(no message)";
        if (self->m_sink)
        {
            self->m_sink(text);
        }
        else
        {
            std::fprintf(stderr, "%s\n", text.c_str());
        }
        return VK_FALSE;
    }

    namespace
    {
        struct SharedInstance
        {
            VkInstance handle = VK_NULL_HANDLE;
            uint32_t api_version = 0;
            bool debug_utils = false;
        };

        platform::Expected<SharedInstance, std::string> create_shared(bool validation)
        {
            if (load_loader() != VK_SUCCESS)
            {
                return platform::Unexpected<std::string>{ "no Vulkan loader found" };
            }
            uint32_t loader_version = VK_API_VERSION_1_0;
            if (vkEnumerateInstanceVersion != nullptr && vkEnumerateInstanceVersion(&loader_version) != VK_SUCCESS)
            {
                loader_version = VK_API_VERSION_1_0;
            }
            if (loader_version < VK_API_VERSION_1_2)
            {
                return platform::Unexpected<std::string>{ "the Vulkan loader is older than 1.2" };
            }
            if (validation && !has_validation_layer())
            {
                return platform::Unexpected<std::string>{ "the Khronos validation layer is not installed" };
            }

            const std::vector<VkExtensionProperties> available = instance_extensions(nullptr);
            std::vector<const char *> extensions;
            const bool debug_utils = has_extension(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            if (debug_utils)
            {
                extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            }
            VkInstanceCreateFlags flags = 0;
            if (has_extension(available, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME))
            {
                extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
                flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            }
            std::vector<const char *> layers;
            const VkBool32 enabled = VK_TRUE;
            const VkLayerSettingEXT sync_setting{
                .pLayerName = VALIDATION_LAYER,
                .pSettingName = "validate_sync",
                .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
                .valueCount = 1,
                .pValues = &enabled,
            };
            VkLayerSettingsCreateInfoEXT settings{
                .sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT,
                .settingCount = 1,
                .pSettings = &sync_setting,
            };
            const void *next = nullptr;
            if (validation)
            {
                layers.push_back(VALIDATION_LAYER);
                if (has_extension(instance_extensions(VALIDATION_LAYER), VK_EXT_LAYER_SETTINGS_EXTENSION_NAME))
                {
                    extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
                    next = &settings;
                }
            }

            const VkApplicationInfo app{
                .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                .pApplicationName = "rasterminal",
                .applicationVersion = 0,
                .pEngineName = "rasterminal",
                .engineVersion = 0,
                .apiVersion = std::min(loader_version, VK_API_VERSION_1_3),
            };
            const VkInstanceCreateInfo info{
                .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                .pNext = next,
                .flags = flags,
                .pApplicationInfo = &app,
                .enabledLayerCount = static_cast<uint32_t>(layers.size()),
                .ppEnabledLayerNames = layers.data(),
                .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
                .ppEnabledExtensionNames = extensions.data(),
            };

            SharedInstance shared;
            shared.api_version = app.apiVersion;
            shared.debug_utils = debug_utils;
            const VkResult created = vkCreateInstance(&info, nullptr, &shared.handle);
            if (created != VK_SUCCESS)
            {
                // The loader returns this when it finds no driver, or none that takes the instance.
                if (created == VK_ERROR_INCOMPATIBLE_DRIVER)
                {
                    return platform::Unexpected<std::string>{
                        "no usable Vulkan driver found (vkCreateInstance: VK_ERROR_INCOMPATIBLE_DRIVER)"
                    };
                }
                return platform::Unexpected<std::string>{ "vkCreateInstance failed (" + result_name(created) + ")" };
            }
            return shared;
        }

        // One instance per validation setting for the whole process, created on first use and
        // never destroyed: NVIDIA's driver (580) refuses vkCreateInstance after a couple dozen
        // creations in one process, destroyed or not, and destroying at exit runs into the
        // validation layer's own teardown. Devices come and go on top of it.
        platform::Expected<SharedInstance, std::string> shared_instance(bool validation)
        {
            static std::mutex mutex;
            static std::array<std::optional<SharedInstance>, 2> instances;
            const std::scoped_lock lock(mutex);
            std::optional<SharedInstance> &slot = instances.at(validation ? 1 : 0);
            if (!slot)
            {
                auto created = create_shared(validation);
                if (!created)
                {
                    return created;
                }
                slot = *created;
            }
            return *slot;
        }
    } // namespace

    platform::Expected<std::unique_ptr<Instance>, std::string> Instance::create(bool validation, MessageSink sink)
    {
        const auto shared = shared_instance(validation);
        if (!shared)
        {
            return platform::Unexpected<std::string>{ shared.error() };
        }
        std::unique_ptr<Instance> instance(new Instance());
        instance->m_sink = std::move(sink);
        instance->m_instance = shared->handle;
        instance->m_api_version = shared->api_version;
        // volk keeps one set of instance-level pointers, and the other validation setting's
        // instance may have loaded them last.
        volkLoadInstanceOnly(shared->handle);

        if (shared->debug_utils)
        {
            const VkDebugUtilsMessengerCreateInfoEXT messenger{
                .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
                .messageSeverity =
                    VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
                .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
                .pfnUserCallback = &Instance::on_message,
                .pUserData = instance.get(),
            };
            if (vkCreateDebugUtilsMessengerEXT(instance->m_instance, &messenger, nullptr, &instance->m_messenger) !=
                VK_SUCCESS)
            {
                instance->m_messenger = VK_NULL_HANDLE;
            }
        }
        return instance;
    }
} // namespace render::gpu::vulkan
