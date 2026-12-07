#pragma once

// The one way into the Vulkan API. volk loads every function at run time (VK_NO_PROTOTYPES comes
// from the build), and VMA takes its function pointers from volk.

#include <volk.h> // IWYU pragma: export

#include <vk_mem_alloc.h> // IWYU pragma: export
