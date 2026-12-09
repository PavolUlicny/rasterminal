#pragma once

#include <cstdint>

namespace platform
{
    // The machine's physical memory in bytes, or 0 when the OS does not report it.
    [[nodiscard]] uint64_t physical_memory() noexcept;

    // Sets the C library's allocator policy for this program. Call it first in main, before any
    // other thread exists.
    void set_allocator_policy() noexcept;
} // namespace platform
