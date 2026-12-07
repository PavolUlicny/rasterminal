// VMA's implementation, compiled once. It loads Vulkan functions through the pointers the
// device passes in VmaVulkanFunctions, never through prototypes.
// NOLINTBEGIN(cppcoreguidelines-macro-usage): VMA is configured by macros
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
// NOLINTEND(cppcoreguidelines-macro-usage)
#define VMA_IMPLEMENTATION
#include "src/render/gpu/vulkan/vk.h"
