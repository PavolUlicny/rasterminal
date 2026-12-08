#pragma once

#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // What the CPU backend's converted textures, environments and render targets may take, from
    // the machine's physical memory in bytes (0 when the OS does not report it) and the size of a
    // pointer, which bounds the address space.
    [[nodiscard]] uint64_t memory_budget(uint64_t physical_memory, size_t pointer_bytes = sizeof(void *)) noexcept;
} // namespace render::cpu
